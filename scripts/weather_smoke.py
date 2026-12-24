"""Explicit online smoke test for a fixed public city and a hypothetical interval."""

import argparse
import json
from pathlib import Path

from campuspause.agent import Assistant, workspace
from campuspause.clock import local_now


def run():
    ctx = workspace("steady", day=str(local_now().date()))
    ctx["settings"].update(source="live")
    t = Assistant().send(ctx, "上海 17:00 到 18:40，有空想在校园散步。")
    assert t["plan"]["weather_id"] == t["weather"]["id"]
    if not t["weather"]["ok"]:
        raise SystemExit("No complete live forecast. The local planner used an indoor fallback.")
    assert [(h["time"], h["until"]) for h in t["weather"]["hours"]] == [
        ("17:00", "18:00"),
        ("18:00", "19:00"),
    ]
    return dict(
        source="Weather by Open-Meteo (https://open-meteo.com/), CC BY 4.0",
        transformation="City-centre hourly forecast. Temperature at start, precipitation at end of hour. Local time UTC+8.",
        synthetic="Fixed text, generated diary, actual forecast, no hosted language model",
        turn=t,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = run()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["turn"]["weather"])
    print(result["turn"]["reply"])
