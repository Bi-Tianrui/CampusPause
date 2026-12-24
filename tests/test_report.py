import unittest
import numpy as np
import pandas as pd


class ReportTest(unittest.TestCase):
    def test_scores_per_fold_person_and_pool_reconcile(self):
        from energy.report import summarize
        oof=pd.DataFrame(dict(pid=['a','a','b','c'], day=range(4), low=[1,0,0,1],
                              prior_days=[3,4,7,7], fold=['G1','G1','G2','G2'],
                              raw_mlp_B3=[.5,.5,.5,.5], cal_mlp_B3=[.5,.5,.5,.5],
                              raw_mlp_F6=[.5,.5,.5,.5], cal_mlp_F6=[1.,.5,0.,.2]))
        metrics, students=summarize(oof,'main','group')
        tab=metrics['scores'].query("model=='mlp_F6' and version=='cal'")
        self.assertAlmostEqual(tab.brier.item(),(.125+.64)/3)
        self.assertEqual(len(metrics['fold_scores']),8)
        self.assertEqual(len(metrics['thresholds']),198)
        self.assertAlmostEqual(students.query("model=='mlp_F6'").brier_cal.mean(),tab.brier.item())
        self.assertAlmostEqual(metrics['contrasts'].query("version=='cal'").gain.item(),
                               .25-tab.brier.item())
        self.assertAlmostEqual(metrics['calibration_effect'].query("model=='mlp_F6'").gain.item(),
                               .25-tab.brier.item())

    def test_loader_rejects_predictions_from_the_wrong_fold_even_when_count_matches(self):
        from energy.report import assert_identity
        job=('main','G4','mlp','F6')
        entry={'idx':np.array([0,2]),'meta':dict(family='mlp',fold='G4',variant='F6')}
        assert_identity(job, entry, np.array([0,2]))
        with self.assertRaises(ValueError):
            assert_identity(job, entry, np.array([1,2]))
        with self.assertRaises(ValueError):
            assert_identity(('main','G2','mlp','F6'), entry, np.array([0,2]))
