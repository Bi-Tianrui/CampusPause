import unittest
import numpy as np
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
from energy.run import run_job, read_prediction
from energy.design import schedule
from energy.features import features
from energy.diary import clean, pairs
from tests.test_data import record


class SavedFoldTest(unittest.TestCase):
    def test_saved_predictions_match_weight_replay_for_both_networks(self):
        rows = [record(f'2022-01-{day:02d}',pid=f'D{p:03}',q4=(day+p)%5 + 1)
                for p in range(25) for day in range(1, 12)]
        d, _ = clean(pd.DataFrame(rows))
        frame = pairs(d)
        split = schedule(frame)[0]
        f = features(d, frame)
        with TemporaryDirectory() as folder:
            for family in ('mlp','gru'):
                path = Path(folder)/f'{family}.npz'
                ckpt = path.with_suffix('.pt')
                run_job(frame, f, split, family,'F6-H', path, ckpt, seeds=(42,), cap=3)
                data = read_prediction(path)
                from energy.replay import replay
                check = replay(ckpt, f, split.eval)
                np.testing.assert_array_equal(data['idx'], split.eval)
                for key in ('raw','cal'):
                    np.testing.assert_allclose(data[key], check[key], atol=1e-7, rtol=0)

    def test_matrix_separates_main_forward_and_cleaning_checks(self):
        from energy.run import jobs
        plan = jobs()
        self.assertEqual(len(plan),len(set(plan)))
        full = [(g,m) for policy,fold,g,m in plan if policy=='main' and fold=='G1']
        self.assertEqual(len(full),25)
        self.assertIn(('gru','F6-H'),full)
        self.assertEqual({s for p,s,_,_ in plan if p=='main'},
                         {'G1','G2','G3','G4','G5','T1','T2','T3'})
        for p in ['late','drop','late_drop']:
            self.assertIn((p,'G5','mlp','B3'),plan)
            self.assertIn((p,'G5','mlp','F6'),plan)

    def test_development_run_has_no_holdout_entrypoint(self):
        from energy.run import run_one
        with self.assertRaises(ValueError):
            run_one(('test','G1','mlp','F6'))
