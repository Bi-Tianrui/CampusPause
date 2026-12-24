import unittest
import numpy as np
import pandas as pd
from tests.test_data import record
from energy.diary import clean
from energy.features import features


class AsOfTest(unittest.TestCase):
    def test_prior_window_uses_unpaired_days_and_excludes_yesterday(self):
        # D=10. Day 1 is too early. Days 2, 5, 8 need not form pairs.
        rows = [record(f'2022-01-{d:02d}', q4=q)
                for d,q in [(1, 1), (2, 4), (5, 5), (8, 3), (9, 1), (10, 2)]]
        daily, _ = clean(pd.DataFrame(rows))
        keys = pd.DataFrame({'pid': ['one'], 'day': [pd.Timestamp('2022-01-10')]})
        f = features(daily, keys)
        x = f.tables['Q1'].iloc[0]
        self.assertEqual(x['q4'], 1)
        self.assertEqual(x['q4_mean'], 4)
        self.assertEqual(x['q4_n'], 3)
        self.assertEqual(x['q4_low'], 0)
        self.assertEqual(f.smooth_n[0], 3)
        self.assertEqual(f.smooth_k[0], 1)

    def test_groups_never_use_more_than_they_request(self):
        def view(**sent):
            d, _ = clean(pd.DataFrame([record('2022-02-08', q2=1, q6_6=6),
                                       record('2022-02-09', q2=4, **sent)]))
            return features(d, pd.DataFrame({'pid':['one'], 'day':[pd.Timestamp('2022-02-10')]}))
        a, b = view(q3=1, q5=1), view(q3=4, q5=5)
        self.assertEqual(set(a.tables), {'Q1','B3','P5','S4','F6','B3-H','F6-H'})
        for g in ('Q1','B3','S4','B3-H'):
            pd.testing.assert_frame_equal(a.tables[g], b.tables[g])
        for g in ('P5','F6','F6-H'):
            self.assertFalse(a.tables[g].equals(b.tables[g]))
        self.assertEqual(a.tables['F6-H'].loc[0,'q2_delta'], 3)
        self.assertEqual(a.tables['F6-H'].loc[0,'q6_6_freq6'], 1)
        self.assertNotIn('q6_6_mean', a.tables['F6-H'])

    def test_future_and_another_student_have_zero_influence_even_with_missing_history(self):
        x = [record('2022-03-09', q2=4, q4=5), record('2022-03-06', pid='two')]
        keys = pd.DataFrame({'pid': ['one'], 'day': [pd.Timestamp('2022-03-10')]})
        before = features(clean(pd.DataFrame(x))[0], keys)
        after = features(clean(pd.DataFrame(x + [
            record('2022-03-10', q4=1), record('2022-03-11', q4=2),
            record('2022-03-05', pid='two', q4=2)]))[0], keys)
        self.assertTrue(np.isnan(before.tables['F6-H'].loc[0, 'q2_delta']))
        self.assertEqual(before.tables['F6-H'].loc[0, 'q2_has'], 0)
        for k in before.tables:
            pd.testing.assert_frame_equal(before.tables[k], after.tables[k])
        np.testing.assert_array_equal(before.sequence, after.sequence)
        self.assertEqual(before.sequence.shape[1], 7)
        self.assertTrue(np.isfinite(before.sequence).all())
        self.assertFalse(before.observed.any())
        self.assertEqual(before.last.shape, (1,17))

    def test_auxiliary_inputs_follow_their_own_missingness(self):
        d, _ = clean(pd.DataFrame([
            record('2022-01-02', q6_6=None, q4=1),
            record('2022-01-05', q6_6=5),
            record('2022-01-09', q6_6=3)]))
        data = features(d, pd.DataFrame({'pid':['one'], 'day':[pd.Timestamp('2022-01-10')]}))
        self.assertEqual(data.tables['F6-H'].loc[0, 'q6_6_n'], 1)
        self.assertEqual(data.tables['F6-H'].loc[0, 'q4_n'], 2)
        self.assertEqual(data.observed.tolist(), [[True,False,False,True,False,False,False]])
        self.assertAlmostEqual(data.last[0,-1], 4/8)
