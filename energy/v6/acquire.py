"""Fetch only allowlisted Sleep_Summary blobs at the pinned survey revision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..source import REPO, REV, SPLIT_SHA256, canonical, partition, unpack, _request

SLEEP = "Cleaned_Raw_Data/Fitbit/Sleep_Summary"
DIRECTORY = f"https://api.github.com/repos/{REPO}/contents/{SLEEP}?ref={REV}"


def whitelist(home):
    path = home / "data/manifest/split.json"
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SPLIT_SHA256:
        raise ValueError("Development split failed the frozen digest")
    doc = json.loads(payload)
    dev = doc["dev_git_blobs"]
    if (doc["revision"] != REV or doc["repo"] != REPO or len(dev) != 132
            or sorted(dev) != partition(list(dev) + doc["sealed_ids"])[0]):
        raise ValueError("Split, cohort or release mismatch")
    return dev


def select_sleep(entries, dev):
    result = {}
    for entry in entries:
        name = entry["name"]
        if (entry["type"] != "file" or not re.fullmatch("[a-z0-9]{3}[.]csv", name)
                or entry["path"] != f"{SLEEP}/{name}"
                or not re.fullmatch("[0-9a-f]{40}", entry["sha"])):
            raise ValueError("Unexpected sleep directory entry")
        key = name[:3]
        if key in dev:
            if key in result:
                raise ValueError("Duplicate sleep file")
            result[key] = entry["sha"]
    return result


def fetch_one(key, allowed, folder, *, get=_request, offline=False):
    if not re.fullmatch("[a-z0-9]{3}", key) or key not in allowed:
        raise PermissionError("Cannot access records outside development subset")
    path = folder / (key + ".csv")
    pointer = path.with_suffix(".lfs")
    if path.is_symlink() or pointer.is_symlink():
        raise PermissionError("Refusing symlinks")
    if offline and not path.is_file():
        raise FileNotFoundError("Missing sleep file")
    cached = path.is_file()
    base = f"{REPO}/{REV}/{SLEEP}/{key}.csv"
    blob = ((pointer if pointer.is_file() else path).read_bytes() if cached
            else get("https://raw.githubusercontent.com/" + base))
    if hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() != allowed[key]:
        raise ValueError("Sleep object and directory mismatch")
    raw = unpack(blob, lambda: path.read_bytes() if cached
                 else get("https://media.githubusercontent.com/media/" + base))
    fields = set(raw.decode("utf-8-sig").splitlines()[0].split(","))
    if not {"local_start_date_time", "local_end_date_time", "is_main_sleep",
            "minutes_asleep", "efficiency"} <= {f.strip('"') for f in fields}:
        raise ValueError("Unexpected sleep summary schema")
    if not cached:
        if raw is not blob:
            atomic(pointer, blob)
        atomic(path, raw)
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                git_sha=allowed[key], lfs=blob.startswith(b"version "))


def atomic(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    if temp.is_symlink() or path.is_symlink():
        raise PermissionError("Refusing symlinks")
    temp.write_bytes(payload)
    temp.replace(path)


def index(home, *, offline):
    folder = home / "v6/sleep_dev"
    dev = whitelist(home)
    if folder.is_symlink():
        raise PermissionError("Unexpected sleep directory link")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = folder / "directory.json"
    if cache.exists() or offline:
        selected = json.loads(cache.read_bytes())
    else:
        selected = select_sleep(json.loads(_request(DIRECTORY)), dev)
    if (len(selected) != 127 or not selected.keys() <= dev.keys()
            or not all(re.fullmatch("[a-f0-9]{40}", s) for s in selected.values())):
        raise ValueError("Unexpected number or scope of development sleep files")
    if not cache.exists():
        atomic(cache, canonical(selected))
    if any(f.stem not in selected for f in folder.iterdir() if f.suffix in (".csv", ".lfs")):
        raise ValueError("Unexpected sleep filenames")
    return folder, selected


def verify(home):
    folder, allowed = index(home, offline=True)
    rows = {k: fetch_one(k, allowed, folder, offline=True) for k in sorted(allowed)}
    if canonical(rows) != (folder / "receipts.json").read_bytes():
        raise ValueError("Mismatched sleep audit receipt")
    return rows


def fetch(home):
    folder, allowed = index(home, offline=False)
    rows, issues = {}, []
    print(f"Allowed sleep files {len(allowed)} / 132", flush=True)
    with ThreadPoolExecutor(max_workers=5) as worker:
        jobs = {worker.submit(fetch_one, k, allowed, folder): k for k in sorted(allowed)}
        for pos, future in enumerate(as_completed(jobs), 1):
            try:
                rows[jobs[future]] = future.result()
            except Exception as exc:
                issues.append(type(exc).__name__)
            if pos % 20 == 0 or pos == len(jobs):
                print(pos, "checked,", len(issues), "issues", flush=True)
    if issues:
        raise ValueError(f"{len(issues)} file errors {sorted(set(issues))}. Rerun to resume.")
    dest = folder / "receipts.json"
    if dest.exists() and dest.read_bytes() != canonical(rows):
        raise ValueError("Changed receipts")
    atomic(dest, canonical(rows))
    verified = verify(home)
    print("Verified", len(verified), "LFS", sum(r["lfs"] for r in verified.values()))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", required=True, type=Path)
    cli.add_argument("--operation", required=True, choices=["probe", "fetch", "verify"])
    args = cli.parse_args()
    if args.operation == "fetch":
        fetch(args.home)
    elif args.operation == "verify":
        print("Verified", len(verify(args.home)))
    else:
        folder, allowed = index(args.home, offline=False)
        name = sorted(allowed)[0]
        print("Verified sample", fetch_one(name, allowed, folder)["bytes"])
        print("Columns", (folder/(name+".csv")).read_text(encoding="utf-8-sig").splitlines()[0])
