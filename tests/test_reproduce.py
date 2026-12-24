import unittest
import copy
import numpy as np


class ReproductionTest(unittest.TestCase):
    def test_does_not_confuse_timing_noise_with_changed_models(self):
        from energy.reproduce import difference
        a={'idx':np.array([0,1]), 'raw':np.array([.2,.3]), 'cal':np.array([.21,.35]),
           'meta':dict(seconds=3.,trace=[dict(seed=42,best=2)])}
        b=copy.deepcopy(a)
        b['meta']['seconds']=4.
        self.assertEqual(difference(a,b),0)
        b['cal'][0]+=.003
        self.assertAlmostEqual(difference(a,b),.003)
        b['meta']['trace'][0]['best']=3
        with self.assertRaises(ValueError):
            difference(a,b)
        b['meta']=a['meta']
        b['idx']=np.array([1,0])
        with self.assertRaises(ValueError):
            difference(a,b)
