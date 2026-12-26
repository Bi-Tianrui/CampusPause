import unittest
import numpy as np


class DecisionTests(unittest.TestCase):
    def test_person_level_pairing_skips_single_class_for_auc_only(self):
        from energy.v6.scores import compare, summary

        ids = np.array(["a", "a", "b", "b", "b", "c"])
        y = np.array([0, 1, 1, 0, 1, 1])
        new = np.array([0, 1, 0, 0, 0, 1], bool)
        a = np.full(6, 0.3)
        b = np.array([0.2, 0.4, 0.9, 0.2, 0.9, 0.1])
        report = summary(ids, y, new, b, np.full(6, 0.7))
        self.assertEqual(report["auc_students"], 2)
        self.assertEqual(report["within_auc"], 1)
        self.assertAlmostEqual(report["brier"], (0.20 + (0.01 + 0.04 + 0.01) / 3 + 0.81) / 3)
        self.assertEqual(report["hits"], 1)
        self.assertEqual(report["new_days"], 2)
        self.assertEqual(report["new_recall"], 0.5)
        self.assertEqual(report["budget_recall"], 0.5)
        self.assertEqual(report["tp"], 3)
        self.assertEqual(report["fn"], 1)
        delta = compare(ids, y, a, b)
        self.assertEqual(delta["auc_gain"], 0.5)
        self.assertEqual(delta["auc_lo"], 0.5)
        self.assertEqual(delta["auc_hi"], 0.5)
        self.assertEqual(delta["n_auc"], 2)

    def test_a_more_complex_model_does_not_win_on_an_error_breach_or_tiny_tie(self):
        from energy.v6.diary import select, extra_required, budget_line

        scores = {
            "current": (0.554, 0.174),
            "B": (0.565, 0.1745),
            "A": (0.5654, 0.174),
            "AH": (0.586, 0.176),
        }
        self.assertEqual(select(scores), "B")
        self.assertFalse(extra_required(scores))
        scores.pop("B")
        scores.pop("A")
        self.assertTrue(extra_required(scores))
        self.assertEqual(select(scores), "current")
        self.assertAlmostEqual(budget_line(np.arange(11) / 10), 0.7)

    def test_two_stage_stack_uses_only_training_labels_and_falls_back_on_sparse_days(self):
        from energy.v6.diary import tables
        from types import SimpleNamespace

        rng = np.random.default_rng(8)
        ids = np.repeat(np.arange(14), 10)
        y = rng.integers(0, 2, len(ids))
        st = SimpleNamespace(
            y=y.copy(), ids=ids, x=SimpleNamespace(complete=np.arange(len(ids)) % 7)
        )
        train, val = np.arange(100), np.arange(100, 140)
        raw = {
            k + "_" + g + s: rng.uniform(0.1, 0.8, len(ids))
            for k in ("long", "single", "short", "lr", "tree")
            for g in ("Q1", "F6", "F6-H")
            for s in ("", "_week")
        }
        raw.update(long_F9=raw["long_F6"], constant=np.full(len(ids), 0.3), recent=raw["long_Q1"])
        a, _ = tables(st, train, val, raw, "F6")
        st.y[val] = 1 - st.y[val]
        b, _ = tables(st, train, val, raw, "F6")
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        sparse = st.x.complete[val] < 3
        np.testing.assert_array_equal(a["AH"][sparse], a["A"][sparse])
        self.assertTrue((a["AH"][~sparse] != a["A"][~sparse]).any())

    def test_higher_auc_cannot_hide_a_loss_of_transition_hits_or_bad_calibration(self):
        from energy.v6.gates import diary_gate, device_gate

        perf = dict(new_recall=0.32, budget_recall=0.58)
        delta = dict(auc_gain=0.013, auc_lo=0.002, brier_cost=0.0002)
        gains = {"group": delta, "time": delta}
        self.assertTrue(all(diary_gate(gains, perf, perf).values()))
        self.assertFalse(all(diary_gate(gains, perf, dict(perf, new_recall=0.31)).values()))
        self.assertFalse(
            all(diary_gate(dict(gains, time=dict(delta, auc_lo=-0.001)), perf, perf).values())
        )
        self.assertFalse(all(device_gate(gains, gains, gains, perf, perf, 0.0).values()))
        self.assertTrue(
            all(
                device_gate(gains, gains, gains, perf, dict(perf, budget_recall=0.59), 0.0).values()
            )
        )
        self.assertFalse(
            all(
                device_gate(
                    gains, gains, gains, perf, dict(perf, budget_recall=0.59), 1e-8
                ).values()
            )
        )
