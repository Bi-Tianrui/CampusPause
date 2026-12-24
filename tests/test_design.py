import unittest
import numpy as np
import pandas as pd
from energy.design import schedule


class FoldTest(unittest.TestCase):
    def test_nested_scores_exclude_own_participants(self):
        ids = np.repeat([f'D{i:03d}' for i in range(132)], 3)
        dates = pd.to_datetime(['2021-12-01','2022-02-11','2022-06-11']*132)
        frame = pd.DataFrame({'pid':ids, 'day':dates})
        splits = schedule(frame, scheme='group')
        self.assertEqual(len(splits), 5)
        seen = []
        for cut in splits:
            self.assertFalse(set(ids[cut.eval]) & set(ids[cut.train]))
            self.assertFalse(set(ids[cut.fit]) & set(ids[cut.stop]))
            np.testing.assert_array_equal(np.sort(np.r_[cut.fit, cut.stop]), cut.train)
            seen.extend(cut.eval)
            used = []
            for inner in cut.inner:
                self.assertFalse(set(ids[inner.eval]) & set(ids[inner.train]))
                self.assertFalse(set(ids[inner.fit]) & set(ids[inner.stop]))
                np.testing.assert_array_equal(np.sort(np.r_[inner.train, inner.eval]), cut.train)
                used.extend(inner.eval)
            self.assertEqual(sorted(used), cut.train.tolist())
        self.assertEqual(sorted(seen), list(range(len(ids))))

    def test_time_windows_exclusively_use_earlier_labels(self):
        ids = np.repeat([f'D{i:03d}' for i in range(132)], 5)
        dates = pd.to_datetime(['2021-12-31','2022-01-01','2022-04-01','2022-07-01','2023-01-01']*132)
        folds = schedule(pd.DataFrame({'pid':ids, 'day':dates}), scheme='time')
        self.assertEqual(len(folds), 3)
        for s in folds:
            self.assertLess(dates[s.train].max(), dates[s.eval].min())
        self.assertEqual(sorted(np.concatenate([s.eval for s in folds]).tolist()),
                         list(np.flatnonzero(dates >= pd.Timestamp('2022-01-01'))))

    def test_cleaning_variants_keep_same_people_in_each_role(self):
        from energy.design import remap
        x = pd.DataFrame({'pid':np.repeat([f'D{i:03d}' for i in range(132)], 3)})
        y = pd.concat([x, x.iloc[0:2]], ignore_index=True)
        for fold in schedule(x):
            b = remap(fold, x, y)
            for a1,b1 in zip([fold,*fold.inner],[b,*b.inner]):
                for role in ('fit','stop','eval','train'):
                    self.assertEqual(set(x.pid.iloc[getattr(a1, role)]),
                                     set(y.pid.iloc[getattr(b1, role)]))
