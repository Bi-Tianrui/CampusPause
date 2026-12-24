"""Public, synthetic integration tasks. This module never reads the study cohort."""

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

from campuspause.agent import Assistant, workspace
from campuspause.clock import minutes
from campuspause.runtime import MODELS, ROOT

SPEC = ROOT / "checks/scenarios.json"
DIGEST = "f660447ce53702e63d1bff75b11ac6352c2e7dd263ced3c6209f690c0a7d45c5"
NAMES = dict(
    energy="forecast_energy", weather="get_weather", plan="plan_activity", feedback="record_feedback"
)


def scenario_list():
    data = SPEC.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Task set changed. Assign a new evaluation version.")
    return json.loads(data)


def judge(step, turn, previous=None):
    tests = {}
    tests["kind"] = turn["kind"] == step["expect"]
    tests["tool_sequence"] = [r["tool"] for r in turn["trace"]] == [NAMES[k] for k in step["tools"]]
    failed = [r for r in turn["trace"] if not r["ok"]]
    tests["tool_errors"] = [r["tool"] for r in failed] == (
        [NAMES[step["failure"]]] if "failure" in step else []
    )
    p, e, w = turn["plan"] or {}, turn["energy"] or {}, turn["weather"] or {}
    previous = previous or {}
    first = p.get("first") or {}
    if p:
        for name, obj in [("energy", e), ("weather", w)]:
            tests[name + "_id"] = p[name + "_id"] == obj.get("id")
            if obj:
                tests[name + "_day"] = p["day"] == obj["day"]
        if w:
            tests["weather_window"] = (w["start"], w["end"]) == (p["start"], p["end"])
        for key in ("first", "backup"):
            opt = p.get(key)
            if not opt:
                continue
            total = opt["prep"] + opt["travel"] + opt["duration"]
            tests[key + "_time"] = (
                minutes(opt["return_at"]) - minutes(p["start"]) == total
                and minutes(p["end"]) - minutes(opt["return_at"]) >= p["buffer"]
            )
            tests[key + "_grounded"] = (
                opt["return_at"] in turn["reply"] and opt["title"] in turn["reply"]
            )
        if first:
            tests["duration_grounded"] = str(first["duration"]) + " 分钟" in turn["reply"]
            permitted = {o["return_at"] for o in (p.get("first"), p.get("backup")) if o}
            tests["no_extra_times"] = set(re.findall(r"\d{1,2}:\d{2}", turn["reply"])) <= permitted
        if previous.get("plan") and previous["plan"]["first"]:
            tests["revision"] = (
                p["id"] != previous["plan"]["id"] and p["replaces"] == previous["plan"]["id"]
            )
    for key, actual in [
        ("first", first.get("kind")),
        ("return", first.get("return_at")),
        ("end", p.get("end")),
        ("mode", e.get("mode")),
        ("signal", p.get("changed_by_model")),
        ("reason", turn.get("reason")),
        ("blank", not e),
        ("fallback", e.get("fallback")),
        ("discarded", w.get("discarded")),
        ("hours", len(w.get("hours", []))),
        ("indoors", first.get("outside") is False),
        ("solo", first.get("group") is False),
    ]:
        if key in step:
            tests[key] = step[key] == actual
    if step.get("same_probability"):
        tests["stable"] = bool(e) and e["probability"] == (previous.get("energy") or {}).get(
            "probability"
        )
    if step.get("failure") == "weather":
        tests["retry"] = w.get("attempts") == 2 and not w.get("hours")
    if step.get("missing"):
        tests["deficit"] = any(x.get("shortage") == step["missing"] for x in p.get("excluded", []))
    if step.get("confirm"):
        tests["bound_feedback"] = (
            bool(previous.get("for_plan"))
            and bool(turn["trace"])
            and (
                turn["trace"][0]["params"]["plan_id"] == previous.get("for_plan")
                and turn["trace"][0]["params"]["reason"] == step["confirm"]
            )
        )
    errors = [k for k, v in tests.items() if not v]
    tools = not any(
        key in errors
        for key in (
            "tool_sequence",
            "energy_id",
            "weather_id",
            "energy_day",
            "weather_day",
            "weather_window",
            "bound_feedback",
        )
    )
    return errors, tools


def summarize(runs):
    original = [r for r in runs if r["repeat"] == 0]
    repeats = [r for r in runs if r["repeat"] != 0]
    turns = [t for r in original for t in r["turns"]]
    times = sorted(t["ms"] for t in turns)
    api = [t for t in turns if t.get("remote")]
    all_turns = [t for r in runs for t in r["turns"]]
    network = dict()
    if api:
        network.update(
            remote_turns=len(api),
            proposed_matches=sum(
                t["remote"]["proposed"] == t["remote"]["executed"]
                and bool(t["remote"].get("route"))
                and not any(e["reason"] == "explicit_intent" for e in t["remote"]["issues"])
                for t in api
            ),
            deepseek_turns=sum(t["engine"] == "deepseek" for t in api),
            remote_calls=sum(t["remote"]["calls"] for t in api),
            total_remote_calls=sum(t.get("remote", {}).get("calls", 0) for t in all_turns),
            fallback_turns=sum(t["engine"] in ("fallback", "verified_template") for t in api),
        )
    return dict(
        **network,
        unique=len(original),
        multi=sum(len(r["turns"]) > 1 for r in original),
        success=sum(r["ok"] for r in original),
        turns=len(times),
        correct_tools=sum(t["tools_ok"] for t in turns),
        all_tools=sum(all(t["tools_ok"] for t in r["turns"]) for r in original),
        median_ms=round(statistics.median(times), 2),
        p95_ms=times[math.ceil(0.95 * len(times)) - 1],
        repeated=len(repeats),
        repeat_success=sum(r["ok"] for r in repeats),
        failures=[r["case"] for r in original if not r["ok"]],
    )


def run_case(case, repeat, folder, provider=None):
    ctx = workspace(case.get("profile", "steady"))
    ctx["settings"].update(mode=case.get("mode", "light"), source=case.get("snapshot", "clear"))
    bot = Assistant(folder=folder) if provider is None else Assistant(folder=folder, provider=provider)
    ctx["settings"]["online"] = bool(provider)
    turns = []
    for step in case["steps"]:
        if step.get("snapshot"):
            ctx["settings"]["source"] = step["snapshot"]
        if step.get("confirm"):
            t = bot.confirm(ctx, ctx["current"], step["confirm"], confirmed=True)
        else:
            t = bot.send(ctx, step["say"])
        errors, ok = judge(step, t, turns[-1] if turns else None)
        turns.append(dict(t, errors=errors, tools_ok=ok))
    return dict(
        case=case["case"],
        name=case["name"],
        repeat=repeat,
        ok=all(not t["errors"] for t in turns),
        turns=turns,
    )


def evaluate(provider=None, repeats=2):
    runs = []
    with TemporaryDirectory() as tmp:
        for n in range(repeats + 1):
            for case in scenario_list():
                if n and len(case["steps"]) == 1:
                    continue
                folder = Path(tmp) if case.get("fault") == "model" else MODELS
                runs.append(run_case(case, n, folder, provider))
    return dict(benchmark_sha256=DIGEST, summary=summarize(runs), runs=runs)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--online",
        action="store_true",
        help="Send the fixed synthetic prompts to DeepSeek. Paid API calls.",
    )
    cli.add_argument(
        "--max-requests", type=int, help="Required online. Stops before any request beyond this many."
    )
    args = cli.parse_args()
    service = None
    if args.online:
        if not args.max_requests or not 1 <= args.max_requests <= 100:
            cli.error("Online evaluation requires --max-requests between 1 and 100.")
        from run import provider

        service = provider()
        if service is None:
            cli.error("No DeepSeek key configured.")
        remaining = args.max_requests

        def reserve():
            nonlocal remaining
            if remaining == 0:
                raise SystemExit(
                    "Request limit reached. No subsequent tasks or paid requests attempted."
                )
            remaining -= 1

        service.reserve = reserve
    if args.out and args.out.exists():
        cli.error("Select a new output path to preserve prior receipts.")
    results = evaluate(service)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(results["summary"])


if __name__ == "__main__":
    main()
