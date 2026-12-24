"""Offline checks for the recorded synthetic sessions. No model provider is contacted."""

import json
from pathlib import Path
import re

from campuspause.agent import workspace
from campuspause.clock import minutes
from campuspause.runtime import ROOT, forecast
from scripts.assess import DIGEST, NAMES, scenario_list, judge, summarize


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inspect_turn(t):
    """Check factual bindings independently of task success and response style."""
    trace = t["trace"]
    ids = [event["id"] for event in trace]
    require(len(ids) == len(set(ids)), "Repeated result ID")
    for name, key in (
        ("plan_activity", "plan"),
        ("forecast_energy", "energy"),
        ("get_weather", "weather"),
    ):
        value = t.get(key)
        if value:
            require(
                any(v["id"] == value["id"] and v["tool"] == name for v in trace), "Unbound tool evidence"
            )
    network = t.get("remote")
    if network:
        require(network["executed"] == [r["tool"] for r in trace], "Execution list differs")
        require(network["calls"] == len(network["durations_ms"]), "Unaccounted remote request")
    p = t.get("plan")
    if not p:
        return
    for name in ("energy", "weather"):
        require(p[name + "_id"] == (t.get(name) or {}).get("id"), "Wrong tool reference")
    expected = minutes(p["end"]) - minutes(p["start"]) - p["buffer"]
    require(p["available"] == expected, "Incorrect available time")
    allowed = set()
    for ix, key in enumerate(("first", "backup")):
        o = p[key]
        if not o:
            continue
        require(o == p["options"][ix], "Presented activity differs from ranked option")
        used = o["prep"] + o["travel"] + o["duration"]
        require(o["total"] == used and o["spare"] == expected - used >= 0, "Infeasible time budget")
        cursor = minutes(p["start"])
        for part in o["timeline"]:
            require(minutes(part["start"]) == cursor, "Gap in plan")
            cursor += part["minutes"]
            require(minutes(part["end"]) == cursor, "Incorrect segment duration")
        require(minutes(o["return_at"]) == cursor == minutes(p["start"]) + used, "Incorrect return time")
        require(
            o["title"] in t["reply"] and o["return_at"] in t["reply"], "Missing title or return time"
        )
        allowed.add(o["return_at"])
        if key == "first":
            require(str(o["duration"]) + " 分钟" in t["reply"], "Stated duration differs")
    require(set(re.findall(r"\b[0-2]?\d:\d\d", t["reply"])) <= allowed, "Unsupported time in reply")
    if t["weather"]:
        w = t["weather"]
        require(
            w["day"] == p["day"] and (w["start"], w["end"]) == (p["start"], p["end"]),
            "Incorrect weather window",
        )
        if not w["ok"] or w["wet"]:
            require(not any(o["outside"] for o in p["options"]), "Unsafe weather gate")
    if t["energy"]:
        require(p["day"] == t["energy"]["day"], "Forecast date differs")


def inspect_series(subset, scenarios):
    total = tools = calls = remote = correct = matched = plans = success = 0
    for entry in subset:
        case = scenarios[entry["case"]]
        require(len(case["steps"]) == len(entry["turns"]), "Incomplete session")
        ctx = workspace(case.get("profile", "steady"))
        valid = True
        prev = None
        for turn, step in zip(entry["turns"], case["steps"]):
            total += 1
            check, used = judge(step, turn, prev)
            require(check == turn["errors"] and used == turn["tools_ok"], "Stored judgement differs")
            inspect_turn(turn)
            if turn["energy"]:
                e = turn["energy"]
                actual = forecast(ctx["diary"], e["day"], case.get("mode", "light"))
                require(
                    actual and abs(actual["probability"] - e["probability"]) < 1e-6,
                    "Forecast failed replay",
                )
            prev = turn
            valid = valid and not check
            tools += used
            plans += int(turn["plan"] is not None)
            m = turn.get("remote")
            if m:
                remote += 1
                calls += m["calls"]
                if m.get("route"):
                    correct += m["proposed"] == [NAMES[n] for n in step["tools"]]
                    matched += m["proposed"] == m["executed"]
        require(valid == entry["ok"], "Task result differs")
        success += valid
    return dict(
        tasks=len(subset),
        task_success=success,
        turns=total,
        tools_ok=tools,
        plan_checks=plans,
        proposals_total=remote,
        proposals_expected=correct,
        proposals_executed=matched,
        calls=calls,
    )


def inspect(where=ROOT / "examples"):
    scenarios = {r["case"]: r for r in scenario_list()}
    result = {}
    for name in ("offline", "online", "retest"):
        data = json.loads((Path(where) / (name + ".json")).read_bytes())
        require(data["benchmark_sha256"] == DIGEST, "Unexpected benchmark")
        runs = data["runs"]
        require(summarize(runs) == data["summary"], "Summary is not reproducible")
        expected = [
            (r["case"], i)
            for i in range(3)
            for r in scenarios.values()
            if (not i or len(r["steps"]) > 1) and (name != "retest" or r["case"] == "01")
        ]
        require([(r["case"], r["repeat"]) for r in runs] == expected, "Wrong task coverage")
        original = inspect_series([r for r in runs if not r["repeat"]], scenarios)
        repeats = inspect_series([r for r in runs if r["repeat"]], scenarios)
        result[name] = dict(
            original=original, repeats=repeats, calls=original["calls"] + repeats["calls"]
        )
    live = json.loads((Path(where) / "weather.json").read_bytes())
    inspect_turn(live["turn"])
    return result


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
