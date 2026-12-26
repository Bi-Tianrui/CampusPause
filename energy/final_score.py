"""One internal person-holdout assessment. The default action verifies code only.

No training, adaptation, threshold search, per-person exports, or use in app startup.
The only network sources are the directory and held-out daily surveys in the
pinned upstream release. A completed scoring attempt cannot be overwritten.
"""

import argparse
import hashlib
import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from campuspause.runtime import load_network
from . import source
from .diary import QUESTIONS, clean, pairs
from .v6.rehearsal import score

ROOT = Path(__file__).resolve().parents[1]
# This split gets exactly one reservation per project workspace. No user-selected run folder.
PRIVATE = ROOT.parent / (".campuspause-evaluation-" + source.SPLIT_SHA256[:16])
FILES = (
    "energy/source.py",
    "energy/diary.py",
    "energy/metrics.py",
    "energy/v6/scores.py",
    "energy/v6/rehearsal.py",
    "energy/final_score.py",
    "campuspause/runtime.py",
    "models/energy/light.json",
    "models/energy/full.json",
    "models/energy/manifest.json",
    "requirements.txt",
)
LOCK = ROOT / "results" / "v6" / "final_protocol.json"


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def digest(obj):
    return sha(source.canonical(obj))


def protocol():
    for mode in ("light", "full"):
        load_network(mode)
    return {
        "version": 1,
        "revision": source.REV,
        "split_sha256": source.SPLIT_SHA256,
        "development": 132,
        "held_out": 33,
        "threshold": 0.40,
        "primary": "Brier, mean of per-person means. Lower is better.",
        "secondary": "Within-person AUC, macro accuracy, calibration, day counts and new low days.",
        "controls": "Training rate and 28-day fraction through D-1 shrunk by three training-rate days.",
        "comparison": "light vs constant, light vs rule28, full vs rule28, full vs light. Whole-person paired bootstrap, 2000 draws, seed 42. No tuning.",
        "history": "Only D-29 through D-1. Yesterday complete F6 and same person with valid Q4 on D. No imputation of missing labels.",
        "endpoint": "Day D evening Q4 <= 2. New low if D-1 Q4 >= 3. Same-day responses starting in [17,23). One identical duplicate, conflicts excluded.",
        "files": {name: sha((ROOT / name).read_bytes()) for name in FILES},
    }


def _record(pid, expected, folder):
    """Verify both the Git blob and any associated LFS payload. Never print paths."""
    suffix = f"{source.REPO}/{source.REV}/{source.FOLDER}/{pid}.csv"
    cached = folder / (pid + ".blob")
    payload = folder / (pid + ".payload")
    if cached.is_symlink() or payload.is_symlink():
        raise ValueError("Unexpected link")
    blob = (
        cached.read_bytes()
        if cached.exists()
        else source._request("https://raw.githubusercontent.com/" + suffix)
    )
    if hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() != expected:
        raise ValueError("Unexpected survey file")
    if not cached.exists():
        source._save(cached, blob)
    raw = source.unpack(
        blob,
        lambda: payload.read_bytes()
        if payload.is_file()
        else source._request("https://media.githubusercontent.com/media/" + suffix),
    )
    if blob.startswith(b"version ") and not payload.exists():
        source._save(payload, raw)
    if not raw.decode("utf-8-sig").startswith("PID,ResponseID,StartDate,EndDate,"):
        raise ValueError("Unexpected survey header")
    return raw


def stage(root):
    listing = json.loads(source._request(source.DIRECTORY_URL))
    split = source.reduced_manifest(listing)
    if digest(split) != source.SPLIT_SHA256:
        raise ValueError("Split digest differs from frozen version")
    held = split["sealed_ids"]
    if len(held) != 33 or set(held) & set(split["dev_git_blobs"]):
        raise ValueError("Unexpected group overlap")
    expected = {obj["name"][:3]: obj["sha"] for obj in listing}
    folder = root / "raw"
    if folder.is_symlink():
        raise ValueError("Unexpected staging path")
    folder.mkdir(mode=0o700, exist_ok=True)

    def get(pid):
        return _record(pid, expected[pid], folder)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(held, pool.map(get, held), strict=True))


def _finite(obj):
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def assess(records):
    """One in-memory pass. Return only aggregate evidence on identical rows."""
    frames = []
    for i, (pid, raw) in enumerate(sorted(records.items())):
        d = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if (
            not d.PID.str.lower().eq(pid).all()
            or [c.split(":")[0].lower() for c in d.columns[4:]] != QUESTIONS
        ):
            raise ValueError("Question order or participant does not match the file")
        d.columns = ["pid", "response", "start", "end", *QUESTIONS]
        d["pid"] = f"H{i:03d}"
        frames.append(d.drop(columns="response").replace("", float("nan")))
    daily, audit = clean(pd.concat(frames, ignore_index=True))
    possible = pairs(daily)
    targets = possible.loc[possible.F6]
    metrics, deltas = score(daily, targets)
    return _finite(
        dict(
            inputs=len(records),
            cleaning=audit,
            valid_people=int(daily.pid.nunique()),
            all_pairs=len(possible),
            complete_pairs=len(targets),
            models=metrics,
            deltas=deltas,
        )
    )


def verify(result):
    if result["protocol_sha256"] != digest(protocol()) or result["sha256"] != digest(
        {k: v for k, v in result.items() if k != "sha256"}
    ):
        raise ValueError("Assessment or inputs changed")
    if set(result["models"]) != {"light", "full", "constant", "rule28"}:
        raise ValueError("Incomplete comparison")
    ref = result["models"]["light"]
    if not (
        result["inputs"] == 33
        and 2 <= ref["auc_students"] <= ref["people"] <= result["valid_people"] <= 33
        and result["all_pairs"] >= result["complete_pairs"] > 0
    ):
        raise ValueError("Incorrect person or pair support")
    if set(result["deltas"]) != {
        "light_vs_constant",
        "light_vs_rule28",
        "full_vs_rule28",
        "full_vs_light",
    }:
        raise ValueError("Incorrect paired comparisons")
    for row in result["deltas"].values():
        if row["n_brier"] != ref["people"] or row["n_auc"] != ref["auc_students"]:
            raise ValueError("Different paired participants")
    for row in result["models"].values():
        if (
            any(row[k] != ref[k] for k in ("people", "pairs", "low", "new_days", "auc_students"))
            or row["pairs"] != result["complete_pairs"]
            or row["low"] != row["tp"] + row["fn"]
            or row["pairs"] != row["low"] + row["fp"] + row["tn"]
            or not 0 <= row["hits"] <= min(row["tp"], row["new_days"])
        ):
            raise ValueError("Unmatched evaluation rows")
    return True


def _write(path, obj):
    with path.open("x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_once(confirmation):
    root = PRIVATE
    config = protocol()
    if (
        not confirmation
        or confirmation != digest(config)
        or source.canonical(config) != LOCK.read_bytes()
    ):
        raise ValueError("Review and confirm the frozen protocol before acquisition")
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if root.is_symlink() or root.resolve().is_relative_to(ROOT):
        raise ValueError("Use a private directory outside the project")
    marker = root / "scoring.started"
    if marker.exists() or (root / "metrics.json").exists():
        raise FileExistsError("Previous scoring reservation exists. Never replace its results.")
    # Reserve before any acquisition, including concurrent attempts. A transport
    # failure may resume verified downloads. The scoring marker is permanent.
    busy = root / "acquiring"
    _write(busy, {"protocol_sha256": confirmation})
    try:
        if marker.exists() or (root / "metrics.json").exists():
            raise FileExistsError("Scoring already reserved")
        records = stage(root)
        if len(records) != 33 or protocol() != config:
            raise ValueError("Source or protocol drift during acquisition")
        _write(marker, {"protocol_sha256": confirmation})
    finally:
        busy.unlink()
    result = assess(records)
    result["protocol_sha256"] = confirmation
    result["sha256"] = digest(result)
    verify(result)
    _write(root / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-protocol", help="Enables the one-time assessment, including downloads"
    )
    parser.add_argument("--verify", type=Path, help="Check a completed aggregate receipt offline")
    args = parser.parse_args()
    config = protocol()
    if source.canonical(config) != LOCK.read_bytes():
        raise ValueError("Frozen code, model or configuration differs")
    if args.verify:
        if args.confirm_protocol:
            parser.error("Verification is read-only")
        verify(json.loads(args.verify.read_bytes()))
        print("Verified aggregate receipt and evaluation inputs.")
    elif args.confirm_protocol:
        os.umask(0o077)
        try:
            result = run_once(args.confirm_protocol)
        except Exception as exc:
            raise SystemExit("Stopped without overwriting results: " + type(exc).__name__) from None
        print("Scored once, aggregate receipt SHA-256:", result["sha256"])
    else:
        print("Offline protocol SHA-256:", digest(config))


if __name__ == "__main__":
    main()
