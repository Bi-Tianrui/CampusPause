import unittest
import numpy as np
import pandas as pd


class SplitIntegrity(unittest.TestCase):
    def test_stop_calibration_and_selection_obey_outer_boundary(self):
        from energy.v6.folds import design, walk, validate

        t = pd.date_range("2021-09-01", "2022-09-01")
        f = pd.DataFrame(dict(pid=np.repeat(np.arange(25), len(t)), day=np.tile(t, 25)))
        cuts = design(f)
        self.assertEqual(len(cuts), 8)
        self.assertEqual(sum(len(list(walk(c))) for c in cuts), 104)
        for cut in cuts:
            validate(f, cut)
            for s in walk(cut):
                if cut.name.startswith("T"):
                    self.assertLess(f.day.iloc[s.fit].max(), f.day.iloc[s.stop].min())
                    self.assertLess(f.day.iloc[s.train].max(), f.day.iloc[s.eval].min())
                else:
                    self.assertFalse(set(f.pid.iloc[s.fit]) & set(f.pid.iloc[s.stop]))
                    self.assertFalse(set(f.pid.iloc[s.train]) & set(f.pid.iloc[s.eval]))
        t1 = cuts[5]
        t1.inner[0].stop = t1.eval[:50]
        with self.assertRaises(ValueError):
            validate(f, t1)


class Learner(unittest.TestCase):
    def test_changes_to_eval_targets_leave_predictions_and_epochs_unchanged(self):
        from energy.v6.learn import Neural, neural
        from energy.v6.folds import design
        from energy.v6.data import Study, build_features

        rng = np.random.default_rng(21)
        t = pd.date_range("2021-09-01", "2022-09-20", freq="4D")
        df = pd.DataFrame(dict(pid=np.repeat(np.arange(28), len(t)), day=np.tile(t, 28)))
        for k in ["q4", "q2", "q3", "q5", "q7", "q8", "q9", "q6_6", "q6_7"]:
            df[k] = rng.integers(1, 6, len(df))
        raw = df.copy()
        raw.day -= pd.Timedelta(days=1)
        x = build_features(raw, df)
        y = rng.integers(0, 2, len(df))
        cut = design(df)[0]
        for family in ("long", "single", "rank"):
            spec = Neural(family, "F6", False)
            study = Study(df, x, df.pid.to_numpy(), y.copy(), np.zeros(len(df), bool), raw)
            first, meta = neural(study, cut, spec, seeds=(42,), cap=2)
            study.y[cut.eval] = 1 - study.y[cut.eval]
            second, other = neural(study, cut, spec, seeds=(42,), cap=2)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(meta, other)
            self.assertTrue(np.all((0 < first) & (first < 1)))
            if family != "long":
                self.assertGreaterEqual(meta[0]["alpha"], 0)

    def test_training_cache_rejects_shuffled_indices_and_changed_inputs(self):
        from pathlib import Path
        import tempfile
        from energy.v6.train import read_bank, save_bank

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "G1.npz"
            idx = np.array([1, 2, 3])
            save_bank(path, idx, {"a": np.array([0.2, 0.5, 0.7])}, {"run": []}, "fixed")
            self.assertEqual(read_bank(path, idx, "fixed")[0]["a"][1], 0.5)
            with self.assertRaises(ValueError):
                read_bank(path, idx[::-1], "fixed")
            with self.assertRaises(ValueError):
                read_bank(path, idx, "changed")
