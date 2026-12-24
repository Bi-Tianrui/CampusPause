import unittest
import numpy as np
import pandas as pd
from energy.fit import prepare


class ModelTest(unittest.TestCase):
    def test_fold_preprocessing_only_sees_training_values(self):
        x = pd.DataFrame(dict(q4=[2,4,5,1], q4_mean=[1,3,np.nan,100],
                              q4_has=[1,1,0,1], q6_7_bin6=[0,0,0,1]))
        a, state = prepare(x, np.array([0,1]))
        self.assertEqual(a[:,0].tolist(), [-1.,1.,2.,-2.])
        self.assertEqual(a[2,1],0)
        self.assertEqual(a[:,3].tolist(),[0,0,0,1])
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a, prepare(x, state=state)[0])

    def test_history_rule_uses_training_base_rate_and_known_past_only(self):
        from energy.fit import rules
        tr, va = np.arange(4), np.arange(4,6)
        y = np.array([0,1,0,0,1,1])
        yesterday = np.array([2,2,4,4,2,5])
        n, k = np.array([1]*4+[1,7]), np.array([0]*4+[1,0])
        r = rules(y, yesterday, n, k, tr, va)
        np.testing.assert_allclose(r['constant'], [.25,.25])
        np.testing.assert_allclose(r['yesterday'], [.50,.25])
        np.testing.assert_allclose(r['smooth7'], [.4375,.075])

    def test_fold_predictions_unaffected_by_outer_labels(self):
        from types import SimpleNamespace
        from energy.design import schedule
        from energy.fit import fit_fold
        ids = np.repeat([f'D{i:03d}' for i in range(60)], 8)
        rng = np.random.default_rng(147)
        x = pd.DataFrame({'q4':rng.integers(1,6,len(ids))})
        y = (x.q4 < 3).to_numpy().astype(int)
        y[::4] = 1-y[::4]
        frame = pd.DataFrame({'pid':ids, 'low':y, 'q4':x.q4})
        cut = schedule(frame)[0]
        inputs = SimpleNamespace(tables={'B3': x})
        for family in ['lr','tree','mlp']:
            out = fit_fold(family, 'B3', frame, inputs, cut, seeds=(42,), cap=3)
            changed = frame.copy()
            changed.loc[cut.eval,'low'] = 1-y[cut.eval]
            alt = fit_fold(family, 'B3', changed, inputs, cut, seeds=(42,), cap=3)
            for key in ('raw','cal'):
                np.testing.assert_array_equal(out[key], alt[key])
                self.assertEqual(len(out[key]), len(cut.eval))
                self.assertTrue(((out[key]>0)&(out[key]<1)).all())

    def test_gru_skips_missing_dates_and_does_not_impute_false_responses(self):
        import torch
        from energy.network import DiaryGRU
        torch.manual_seed(42)
        m = DiaryGRU(23)
        x = torch.randn(3, 7, 23)
        missing = torch.tensor([[True,False,False,True,False,True,False]]*3)
        last = torch.randn(3, 17)
        changed = x.clone()
        changed[~missing] += 10
        with torch.inference_mode():
            self.assertTrue(torch.equal(m(x, missing, last), m(changed, missing, last)))
            self.assertFalse(torch.equal(m(x, missing, last), m(x+10, missing, last)))
