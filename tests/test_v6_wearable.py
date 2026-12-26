import unittest
import numpy as np
import pandas as pd


class DeviceBranch(unittest.TestCase):
    def test_device_updates_are_dependent_on_authorization_and_complete_observations(self):
        from energy.v6.device import update

        p = np.array([0.12, 0.38, 0.47, 0.51])
        q = np.array([0.5, 0.42, 0.11, 0.55])
        observed = np.array([False, True, False, True])
        np.testing.assert_array_equal(update(p, q, observed, False), p)
        np.testing.assert_array_equal(update(p, q, observed, True), [0.12, 0.42, 0.47, 0.55])
        with self.assertRaises(ValueError):
            update(p, q[:1], observed, True)
        self.assertEqual(p[1], 0.38)

    def test_unchanged_training_inputs_and_availability_only_control(self):
        from energy.v6.device import corrections
        from energy.v6.sleep import Snapshot, MEASURED, AVAIL

        rng = np.random.default_rng(871)
        n, split = 360, 260
        ids = np.repeat(np.arange(18), 20)
        y = rng.integers(0, 2, n)
        base = rng.uniform(0.1, 0.8, n)
        data = pd.DataFrame(rng.normal(size=(n, 6)), columns=AVAIL + MEASURED)
        mask = np.arange(n) % 4 != 2
        data.loc[~mask, MEASURED] = np.nan
        sample = Snapshot(data, mask, np.where(mask, "ready", "delay"))
        train, val = np.arange(split), np.arange(split, n)
        p, _ = corrections(ids, y, base, sample, train, val, secondary=True)
        y[val] = 1 - y[val]
        q, _ = corrections(ids, y, base, sample, train, val, secondary=True)
        for key, v in p.items():
            np.testing.assert_array_equal(v[val], q[key][val])
            np.testing.assert_array_equal(v[~mask], base[~mask])
        data.loc[val, MEASURED] = 18.0
        rev, _ = corrections(ids, y, base, sample, train, val, secondary=False)
        np.testing.assert_array_equal(rev["availability"], p["availability"])
        self.assertGreater(np.abs(rev["values"][val] - p["values"][val]).max(), 0.0001)
