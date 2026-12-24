import unittest
import json
from campuspause.runtime import ROOT


class Receipts(unittest.TestCase):
    def test_evidence_is_verifiable_and_retest_never_replaces_initial_results(self):
        from scripts.review_examples import inspect

        d = inspect()
        self.assertEqual(d["online"]["original"]["tools_ok"], 23)
        self.assertEqual(d["online"]["original"]["proposals_expected"], 12)
        self.assertEqual(d["online"]["original"]["proposals_executed"], 11)
        self.assertEqual(d["online"]["original"]["proposals_total"], 20)
        self.assertEqual(d["online"]["original"]["plan_checks"], 15)
        self.assertEqual(d["online"]["original"]["task_success"], 15)
        self.assertEqual(d["online"]["repeats"]["task_success"], 10)
        self.assertEqual(d["online"]["calls"], 83)
        self.assertEqual(d["retest"]["original"]["tasks"], 1)
        self.assertEqual(d["retest"]["repeats"]["task_success"], 2)
        self.assertEqual(d["offline"]["original"]["task_success"], 16)
        self.assertEqual(d["offline"]["repeats"]["task_success"], 12)
        self.assertEqual(d["offline"]["calls"], 0)

    def test_independent_fact_checker_rejects_changed_evidence(self):
        from scripts.review_examples import inspect_turn

        t = json.loads((ROOT / "examples/online.json").read_bytes())["runs"][1]["turns"][0]
        inspect_turn(t)
        t["plan"]["first"]["return_at"] = "22:00"
        with self.assertRaises(ValueError):
            inspect_turn(t)
