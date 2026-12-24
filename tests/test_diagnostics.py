import unittest
import numpy as np
import pandas as pd


class SupplementalTest(unittest.TestCase):
    def test_person_mean_and_changes_reconstitute_error(self):
        from energy.diagnostics import separate
        frame=pd.DataFrame(dict(pid=['a','a','b'],low=[1,0,1],
                                cal_mlp_F6=[.8,.4,.5],cal_rule_constant=[.5,.5,.5]))
        rows=separate(frame)
        row=rows.loc[rows.model=='mlp_F6'].iloc[0]
        self.assertAlmostEqual(row.level,(.1**2+.5**2)/2)
        self.assertAlmostEqual(row.fluctuation,.09/2)
        self.assertAlmostEqual(row.level+row.fluctuation,row.brier)
        self.assertAlmostEqual(row.auc,1)
        self.assertEqual(row.auc_people,1)

    def test_same_trigger_rate_may_mean_different_people_are_prompted(self):
        from energy.diagnostics import exposure
        frame=pd.DataFrame(dict(pid=['x','x','y','y'],low=[0,1,1,0],
                                cal_mlp_F6=[.8,.6,.1,.1],cal_mlp_B3=[.1,.5,.7,.1]))
        r=exposure(frame,models=['mlp_B3','mlp_F6'],thresholds=[.5])
        self.assertEqual(r.trigger.tolist(),[.5,.5])
        self.assertEqual(r.never.tolist(),[0,1])
        self.assertEqual(r.always.tolist(),[0,1])
        self.assertAlmostEqual(r.iloc[1].switch_to_short,.25)
        self.assertAlmostEqual(r.iloc[1].switch_to_standard,.25)
        self.assertAlmostEqual(r.iloc[1].low_to_standard,.25)
        self.assertAlmostEqual(r.iloc[1].other_to_short,.25)

    def test_paired_auc_change_uses_only_students_with_both_classes(self):
        from energy.diagnostics import auc_changes
        df=pd.DataFrame(dict(pid=['x','x','y','y','z'],low=[1,0,1,0,1],
                             cal_mlp_F6=[.7,.3,.3,.3,.2],cal_mlp_B3=[.1,.9,.2,.9,.1]))
        r=auc_changes(df).iloc[0]
        self.assertEqual(r.people,2)
        self.assertAlmostEqual(r.gain,.75)
