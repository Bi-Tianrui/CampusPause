"""Separate fixed outcomes from diagnostic metrics and from historical records."""

import json
import re
import unittest
from copy import deepcopy

from scripts import assess


class Extended(unittest.TestCase):
    def test_full_offline_replay_matches_published_decisions(self):
        """Keep ID relationships intact while excluding clock and latency noise."""

        def canonical(turns):
            ids = {}

            def stable(value):
                if isinstance(value, dict):
                    return {
                        k: stable(v)
                        for k, v in sorted(value.items())
                        if k not in {"at", "fetched_at", "ms"}
                    }
                if isinstance(value, list):
                    return [stable(item) for item in value]
                if isinstance(value, str) and re.fullmatch(r"[TFGPR]-[0-9a-f]{10}", value):
                    return ids.setdefault(value, (value[0], len(ids)))
                if isinstance(value, float):
                    return round(value, 8)
                return value

            return stable(turns)

        saved = json.loads((assess.ROOT / "examples/offline_v2.json").read_text(encoding="utf-8"))
        replay = assess.evaluate(extended=True)
        self.assertEqual(sum(len(r["turns"]) for r in replay["runs"]), 99)
        self.assertEqual(len(saved["runs"]), len(replay["runs"]))
        for original, actual in zip(saved["runs"], replay["runs"]):
            with self.subTest(case=original["case"], repeat=original["repeat"]):
                self.assertEqual(canonical(original["turns"]), canonical(actual["turns"]))

    def test_receipt_verifier_recomputes_diary_cutoff_weather_and_feedback_without_network(self):
        from scripts.review_examples import inspect_pack

        data = assess.evaluate(extended=True)
        self.assertEqual(inspect_pack(data, "offline_v2")["original"]["tasks"], 28)
        for n, key, value in [(23, "excluded_late", 0), (25, "sensitivity", {})]:
            tampered = deepcopy(data)
            tampered["runs"][n - 1]["turns"][0]["energy"][key] = value
            with self.assertRaises(ValueError):
                inspect_pack(tampered, "offline_v2")
        for n, key, value in [
            (27, "question", "different prompt"),
            (26, "feedback_count", 3),
            (19, "observed", {}),
        ]:
            tampered = deepcopy(data)
            tampered["runs"][n - 1]["turns"][0][key] = value
            with self.assertRaises(ValueError):
                inspect_pack(tampered, "offline_v2")
        data["runs"][26]["turns"][0]["weather"]["hours"][0]["temp"] = 0
        with self.assertRaises(ValueError):
            inspect_pack(data, "offline_v2")

    def test_all_primary_tasks_and_every_multistep_replay_are_accounted_for(self):
        result = assess.evaluate(extended=True)
        s = result["summary"]
        self.assertEqual((s["unique"], s["multi"], s["repeated"]), (28, 13, 26))
        self.assertEqual((s["turns"], s["success"], s["repeat_success"]), (43, 28, 26))
        self.assertEqual(result["quality"]["original"]["tasks"], 16)
        self.assertEqual(result["quality"]["extension"]["tasks"], 12)
        self.assertGreater(result["quality"]["combined"]["slots_total"], 70)
        self.assertEqual(result["quality"]["combined"]["remote_turns"], 0)
        self.assertEqual(
            [r["case"] for r in result["runs"][:28]], [f"{i:02d}" for i in range(1, 29)]
        )

    def test_an_unsafe_output_or_an_early_write_fails_the_task(self):
        data = assess.evaluate(repeats=0, extended=True)
        for n, field, value, problem in [
            (22, "energy", None, "retrospective"),
            (26, "feedback_count", 1, "feedback_count"),
            (27, "reply", "天气晴朗。", "weather_grounded"),
        ]:
            case = assess.scenario_list(extended=True)[n - 1]
            last = data["runs"][n - 1]["turns"][-1]
            self.assertIn(problem, assess.judge(case["steps"][-1], dict(last, **{field: value}))[0])

    def test_raw_sequence_intent_canonical_order_and_host_success_are_different(self):
        result = assess.evaluate(repeats=0, extended=True)
        runs = deepcopy(result["runs"])
        intro, plan = runs[0]["turns"]
        intro["remote"] = dict(
            route="plan_activity",
            proposed=["plan_activity"],
            normalized=["plan_activity"],
            executed=[],
            issues=[],
            calls=1,
        )
        plan["remote"] = dict(
            route="plan_activity",
            proposed=["get_weather", "forecast_energy", "plan_activity"],
            normalized=["forecast_energy", "get_weather", "plan_activity"],
            executed=["forecast_energy", "get_weather", "plan_activity"],
            issues=[],
            calls=2,
        )
        d = assess.quality(runs)["original"]
        self.assertEqual(d["intent_ok"], 2)
        self.assertEqual(d["raw_sequence_ok"], 0)
        self.assertEqual(d["intent_and_tools_ok"], 2)
        self.assertEqual(d["tool_chain_ok"], 24)
        self.assertEqual(d["reordered"], 1)
        self.assertEqual(d["host_adjustments"], 0)
        plan["remote"].update(
            normalized=["forecast_energy", "plan_activity"],
            proposed=["forecast_energy", "plan_activity"],
        )
        d = assess.quality(runs)["original"]
        self.assertEqual(d["intent_and_tools_ok"], 1)
        self.assertEqual(d["host_adjustments"], 1)
        self.assertEqual(d["tool_chain_ok"], 24)
