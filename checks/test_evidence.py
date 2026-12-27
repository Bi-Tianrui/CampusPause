import unittest
import json
from campuspause.runtime import ROOT


class Receipts(unittest.TestCase):
    def test_evidence_is_verifiable_and_retest_never_replaces_initial_results(self):
        from scripts.review_examples import inspect_browser, model_effect

        def pack(name):
            return json.loads((ROOT / "examples" / (name + ".json")).read_bytes())

        online, offline, retest = pack("online"), pack("offline"), pack("retest")
        self.assertEqual(online["summary"]["correct_tools"], 23)
        self.assertEqual(online["summary"]["proposed_matches"], 11)
        self.assertEqual(online["summary"]["success"], 15)
        self.assertEqual(online["summary"]["repeat_success"], 10)
        self.assertEqual(online["summary"]["total_remote_calls"], 83)
        self.assertEqual(retest["summary"]["unique"], 1)
        self.assertEqual(retest["summary"]["repeat_success"], 2)
        self.assertEqual(offline["summary"]["success"], 16)
        self.assertEqual(offline["summary"]["repeat_success"], 12)
        self.assertEqual(offline["summary"].get("total_remote_calls", 0), 0)
        for name in ("offline_v2", "online_v2"):
            data = pack(name)
            effect = model_effect(data["runs"])
            self.assertEqual(data["summary"]["success"], 28)
            self.assertEqual(data["summary"]["correct_tools"], 43)
            self.assertEqual(data["summary"]["repeat_success"], 26)
            self.assertEqual(effect["plans"], 30)
            self.assertEqual(effect["with_prediction"], 26)
            self.assertEqual(effect["first_changed"], 6)
            self.assertEqual(effect["only_backup_changed"], 0)
            self.assertEqual(effect["changed_cases"], ["06", "09", "10", "23", "24", "25"])
        self.assertEqual(pack("offline_v2")["summary"].get("total_remote_calls", 0), 0)
        self.assertEqual(pack("online_v2")["summary"]["total_remote_calls"], 162)
        self.assertEqual(
            inspect_browser(json.loads((ROOT / "examples/browser_timing.json").read_bytes()))["turns"],
            48,
        )

    def test_synthetic_receipts_keep_each_layer_separate(self):
        pack = json.loads((ROOT / "examples/online_v2.json").read_bytes())
        before = pack["quality"]["original"]
        self.assertEqual(before["raw_sequence_ok"], 19)
        self.assertEqual(before["remote_turns"], 20)
        combined = pack["quality"]["combined"]
        self.assertEqual(combined["raw_sequence_ok"], 36)
        self.assertEqual(combined["intent_and_tools_ok"], 38)
        self.assertEqual(combined["remote_turns"], 38)
        self.assertEqual(combined["accepted_fields"], {"mood": 2})
        self.assertEqual(combined["rejected_fields"], 47)
        first = {r["case"]: r["turns"] for r in pack["runs"] if not r["repeat"]}
        for key in ("13", "14", "15"):
            self.assertNotIn("remote", first[key][0])
        for key in ("16", "26", "27", "28"):
            self.assertIn("remote", first[key][-1])
        self.assertNotIn("venue_note", json.dumps(first["16"]))
        self.assertEqual(first["26"][-1]["feedback_count"], 0)
        self.assertEqual(first["27"][0]["weather"]["hours"][0]["rain"], 85)

    def test_model_influence_is_computed_against_a_no_score_control(self):
        from scripts.review_examples import model_effect

        runs = json.loads((ROOT / "examples/online_v2.json").read_bytes())["runs"]
        runs[23]["turns"][0]["plan"]["changed_by_model"] = False
        with self.assertRaises(ValueError):
            model_effect(runs)

    def test_ui_times_have_all_repetitions_and_statistics(self):
        from scripts.review_examples import inspect_browser

        data = json.loads((ROOT / "examples/browser_timing.json").read_bytes())
        actual = inspect_browser(data)
        self.assertAlmostEqual(actual["median_ms"], 28.15)
        data["samples"].pop()
        with self.assertRaises(ValueError):
            inspect_browser(data)

    def test_independent_fact_checker_rejects_changed_evidence(self):
        from scripts.review_examples import inspect_turn

        t = json.loads((ROOT / "examples/online.json").read_bytes())["runs"][1]["turns"][0]
        inspect_turn(t)
        t["plan"]["first"]["return_at"] = "22:00"
        with self.assertRaises(ValueError):
            inspect_turn(t)
