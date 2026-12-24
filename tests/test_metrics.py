import unittest
import numpy as np
from energy.metrics import metrics


class Scores(unittest.TestCase):
    def test_unequal_followup_gives_equal_weight_per_person(self):
        persons = np.array(['A', 'B', 'B', 'B'])
        y = np.array([1,1,1,0])
        proba = np.array([0.,1.,1.,0.])
        result = metrics(persons, y, proba)
        self.assertAlmostEqual(result['brier'], 0.5)
        self.assertAlmostEqual(result['brier_day'], 0.25)
        self.assertAlmostEqual(result['bias'], -0.5)
        self.assertEqual(result['within_auc'], 1.)
        self.assertEqual(result['auc_students'], 1)

    def test_paired_bootstrap_resamples_people_not_rows(self):
        from energy.metrics import paired
        d = paired(np.array(['A','B','B','B']), np.array([1,0,0,0]),
                   np.array([0.,1.,1.,1.]), np.array([1.,1.,1.,1.]))
        self.assertAlmostEqual(d['gain'], 0.5)
        self.assertAlmostEqual(d['lower'], 0)
        self.assertAlmostEqual(d['upper'], 1)
