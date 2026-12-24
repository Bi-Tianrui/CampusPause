import unittest
import numpy as np
from energy.evaluate import threshold_table, reliability


class EvaluationTest(unittest.TestCase):
    def test_boundaries_and_student_weights(self):
        ids = np.array(['A','B','B','B'])
        y = np.array([1,1,0,0])
        p = np.array([0.50,0.7,0.8,0.1])
        tab = threshold_table(ids, y, p, np.array([0.4,0.9,0.6,0.05]))
        row = tab.loc[tab.threshold==.5].iloc[0]
        self.assertEqual((row.tp,row.fp,row.fn,row.tn),(2,1,0,1))
        self.assertAlmostEqual(row.trigger,5/6)
        self.assertAlmostEqual(row.flip_vs_b3,.5)
        self.assertAlmostEqual(row.precision,4/5)
        self.assertAlmostEqual(row.recall,1)
        self.assertAlmostEqual(row.trigger_day,.75)
        self.assertAlmostEqual(row.lift,4/5-2/3)

    def test_bins_include_probability_one_and_preserve_mass(self):
        tab = reliability(np.array(['x','y','y']), np.array([1,0,1]), np.array([1.,0.,1.]))
        self.assertAlmostEqual(tab.mass.sum(),1)
        row = tab.iloc[-1]
        self.assertEqual(row.n,2)
        self.assertAlmostEqual(row.mass,.75)
        self.assertAlmostEqual(row.observed,1.)
        self.assertEqual(tab.n.sum(),3)

    def test_does_not_conflate_early_and_late_coverage(self):
        from energy.evaluate import slices
        import pandas as pd
        y=np.array([1,1,1,0,1,0,0,0])
        ids=np.array(['a','a','b','b','c','c','c','c'])
        table=slices(ids, y, np.linspace(.2,.9,8),np.arange(8))
        self.assertEqual(table.pairs.tolist(), [1,2,4,1])
        self.assertEqual(table.low.tolist(), [1,2,1,0])

    def test_collect_rejects_missing_or_duplicate_evaluation_rows(self):
        from energy.evaluate import align
        a = {'idx':np.array([3,0]), 'raw':np.array([.5,.1]), 'cal':np.array([.4,.2])}
        b = {'idx':np.array([1,2]), 'raw':np.array([.8,.6]), 'cal':np.array([.9,.6])}
        got = align([a,b], np.arange(4))
        np.testing.assert_array_equal(got['cal'], [.2,.9,.6,.4])
        with self.assertRaises(ValueError):
            align([a], np.arange(4))
        with self.assertRaises(ValueError):
            align([a,b,a], np.arange(4))

    def test_comparison_uses_same_person_date_and_equal_person_weight(self):
        from energy.evaluate import compare
        ids=np.array(['a','a','b','b'])
        y=np.array([1,0,1,1])
        p={'mlp_B3':np.array([.5,.5,.5,.5]),'mlp_F6':np.array([1.,0.,1.,1.])}
        got=compare(ids,y,p,np.array(['G1','G1','G2','G2'])).iloc[0]
        self.assertEqual((got.ref, got.candidate), ('mlp_B3','mlp_F6'))
        self.assertAlmostEqual(got.gain,.25)
        self.assertEqual(got.winning_folds,2)

    def test_failures_are_actual_high_loss_rows_without_a_fixed_threshold(self):
        from energy.evaluate import examples
        import pandas as pd
        f=pd.DataFrame({'pid':['x','x','y','z'], 'day':range(4), 'low':[1,0,1,0],
                        'fold':['G1','G1','G2','G3'], 'cal_mlp_F6':[.2,.92,.03,.67],
                        'cal_mlp_B3':[.4,.92,.05,.81]})
        got=examples(f, count=1)
        self.assertEqual(sorted(got.day), [1,2])
        self.assertEqual(got.loss.min(), .92**2)

    def test_policy_sensitivity_joins_days_and_rejects_changed_labels(self):
        from energy.evaluate import common_days
        import pandas as pd
        a=pd.DataFrame({'pid':['x','y','z'],'day':[1,2,3],'low':[1,0,1],
                        'fold':['G1','G2','G3'],'cal_mlp_B3':[.1,.2,.3],'cal_mlp_F6':[.4,.5,.6]})
        b=a.iloc[[2,0]].copy()
        b['cal_mlp_B3']=[.8,.8]
        got=common_days(a,b)
        self.assertEqual(got['n_pairs'],2)
        self.assertAlmostEqual(got['gain'], .04-(.16+.36)/2)
        self.assertAlmostEqual(got['gain_main'], (.81+.49-.16-.36)/2)
        b.iloc[0,2]=0
        with self.assertRaises(ValueError):
            common_days(a,b)
