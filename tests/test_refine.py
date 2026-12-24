import unittest

import numpy as np
import pandas as pd


class WindowTest(unittest.TestCase):
    def test_personal_prior_excludes_yesterday_and_all_future_values(self):
        from energy.refine.inputs import calendar
        d = pd.Timestamp('2022-01-05')
        rows = [('A', d-pd.Timedelta(days=i),v) for i,v in
                [(30,1),(29,2),(16,4),(15,2),(9,2),(8,5),(2,1),(1,4),(0,1),(-1,1)]]
        days = pd.DataFrame(rows+[('B',d-pd.Timedelta(days=3),1)],columns=['pid','day','q4'])
        keys = pd.DataFrame({'pid':['A','C'],'day':[d,d]})
        h=calendar(days,keys)
        np.testing.assert_array_equal(h[7].count,[2,0])
        np.testing.assert_array_equal(h[7].low,[1,0])
        np.testing.assert_array_equal(h[14].count,[4,0])
        np.testing.assert_array_equal(h[14].low,[3,0])
        np.testing.assert_array_equal(h[28].count,[6,0])
        np.testing.assert_array_equal(h[28].low,[4,0])
        np.testing.assert_allclose(h[28].probability(.25),[4.75/9,.25])
        np.testing.assert_array_equal(h[7].recent_count,[2,0])
        np.testing.assert_array_equal(h[7].recent_low,[1,0])

    def test_person_weights_are_renormalized_on_each_fit(self):
        from energy.refine.inputs import loss_weights
        ids = np.array(['a','a','a','b','b','b','b'])
        fit = np.array([0,1,2,3])
        np.testing.assert_allclose(loss_weights(ids[fit],'person'),[2/3,2/3,2/3,2])
        np.testing.assert_allclose(loss_weights(ids[fit],'day'),np.ones(4))
        np.testing.assert_allclose(loss_weights(ids[[0,3,4]],'person'),[1.5,.75,.75])

    def test_matched_input_and_training_only_prior_are_replayable(self):
        from energy.refine.inputs import History, design_matrix
        from scipy.special import expit
        x = pd.DataFrame({'q4':[1.,4.,3.,3.]})
        h = History(np.array([0,0,2,4]),np.array([0,0,1,0]),None,None)
        z, offset, state = design_matrix(x,h,7,rate=.25,train=np.array([0,1]))
        self.assertEqual(z.shape,(4,3))
        np.testing.assert_allclose(expit(offset),[.25,.25,1.75/5,.75/7],atol=1e-7)
        np.testing.assert_array_equal(z[:2], [[-1,0,0],[1,0,0]])
        z2, offset2, _ = design_matrix(x,h,7,state=state)
        np.testing.assert_array_equal(z,z2)
        np.testing.assert_array_equal(offset,offset2)


class FitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from types import SimpleNamespace
        from tests.test_data import record
        from energy.diary import clean, pairs
        from energy.features import features
        from energy.design import schedule
        from energy.refine.inputs import calendar
        rows = [record(f'2022-01-{d:02d}',pid=f'D{p:03}',q4=(d+p)%5+1)
                for p in range(25) for d in range(1,10+p%5)]
        days,_=clean(pd.DataFrame(rows))
        frame=pairs(days)
        cls.c=SimpleNamespace(frame=frame,f=features(days,frame))
        cls.hist=calendar(days,frame)
        cls.cut=schedule(frame)[0]

    def test_unweighted_original_architecture_recreates_v51(self):
        from energy.refine.train import Spec, fit
        from energy.fit import fit_fold
        a=fit_fold('mlp','Q1',self.c.frame,self.c.f,self.cut,seeds=(42,),cap=3)
        b=fit(Spec('plain','Q1',0,'day'),self.c,self.hist,self.cut,seeds=(42,),cap=3)
        np.testing.assert_array_equal(a['raw'],b['raw'])
        np.testing.assert_array_equal(a['cal'],b['cal'])

    def test_residual_and_weighting_are_distinct_and_outer_outcomes_stay_hidden(self):
        from energy.refine.train import Spec, fit
        from types import SimpleNamespace
        def run(family,weight,data):
            return fit(Spec(family,'F6',28,weight),data,self.hist,self.cut,seeds=(43,),cap=3)
        r=run('residual','person',self.c)
        self.assertFalse(np.allclose(r['raw'],run('direct','person',self.c)['raw']))
        self.assertFalse(np.allclose(r['raw'],run('residual','day',self.c)['raw']))
        frame=self.c.frame.copy()
        frame.loc[self.cut.eval,'low']=1-frame.loc[self.cut.eval,'low']
        after=run('residual','person',SimpleNamespace(frame=frame,f=self.c.f))
        np.testing.assert_array_equal(r['cal'],after['cal'])

    def test_calendar_rules_and_matched_classical_controls(self):
        from energy.refine.train import Spec, fit
        from energy.fit import fit_fold
        def run(name,group='Q1'):
            r=fit(Spec(name,group,7),self.c,self.hist,self.cut)
            self.assertIsNone(r['state'])
            return r['raw']
        expected=fit_fold('rule','smooth7',self.c.frame,self.c.f,self.cut)
        np.testing.assert_array_equal(run('recent'),expected['raw'])
        for name in ('lr','tree','prior'):
            p=run(name)
            self.assertTrue(((p>0)&(p<1)).all())
        with self.assertRaises(ValueError):
            run('other')

    def test_saved_development_fold_replays_and_forbids_unregistered_data(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from energy.refine.train import Spec
        from energy.refine.run import save_fit, replay, grid, run_one
        from energy.run import read_prediction
        configs=grid()
        self.assertEqual(len(configs),len(set(s.name for s in configs)))
        s=Spec('residual','F6',14,'person')
        self.assertIn(s,configs)
        with self.assertRaises(ValueError):
            run_one('heldout','G1',s)
        with TemporaryDirectory() as temp:
            dest=Path(temp)/'demo.npz'
            save_fit(s,self.c,self.hist,self.cut,dest,seeds=(42,),cap=3)
            a=read_prediction(dest)
            b=replay(dest.with_suffix('.pt'),self.c.f,self.hist,self.cut.eval)
            np.testing.assert_array_equal(a['idx'],self.cut.eval)
            for key in ('raw','cal'):
                np.testing.assert_array_equal(a[key],b[key])


class SelectionTest(unittest.TestCase):
    def test_predeclared_tradeoff_uses_both_validations_and_calibration(self):
        from energy.refine.selection import rank
        rows=[]
        # The best on group alone fares poorly on time. The 0.0002 tie goes to lower ECE.
        for name,bs,ec in [('a',(.17,.19),(.01,.02)),('b',(.171,.181),(.01,.03)),
                           ('c',(.1711,.1811),(.01,.02)),('d',(.172,.18),(.01,.015))]:
            for s,b,e in zip(('group','time'),bs,ec):
                rows.append(dict(model=name,scheme=s,brier=b,ece=e,window=7))
        r=rank(pd.DataFrame(rows))
        self.assertEqual(r.iloc[0].model,'c')
        self.assertAlmostEqual(r.iloc[0].worst_gap,.0011)
        with self.assertRaises(ValueError):
            rank(pd.DataFrame(rows[:-1]))

    def test_threshold_operating_cost_is_equal_student_weighted(self):
        from energy.refine.selection import decisions
        df=pd.DataFrame(dict(pid=['A','B','B','B'],low=[1,1,0,0],new=[.4,.39,.56,.1]))
        r=decisions(df,'new',[.4,.5])
        a,b=r.iloc[0], r.iloc[1]
        self.assertEqual((a.tp,a.fp,a.fn,a.tn),(1,1,1,1))
        self.assertAlmostEqual(a.trigger,2/3)
        self.assertAlmostEqual(a.precision,.75)
        self.assertAlmostEqual(a.recall,.75)
        self.assertAlmostEqual(a.cost,2.5/6)
        self.assertAlmostEqual(b.cost,7/6)
        self.assertEqual(a.paired_gain,0)
        self.assertAlmostEqual(b.paired_gain,-.75)
        self.assertAlmostEqual(a.negative_rate,.5)

    def test_forecast_assembly_compares_on_the_same_days(self):
        from energy.refine.compare import collect
        from energy.refine.train import Spec
        from energy.refine.run import location
        spec=Spec('residual','Q1',28,'day')
        if not all(location('main','G'+str(i),spec).exists() for i in range(1,6)):
            self.skipTest('requires fitted development folds')
        f=collect('group',[spec])
        self.assertEqual(len(f),13857)
        self.assertEqual(f.pid.nunique(),132)
        self.assertEqual(f.low.sum(),4196)
        self.assertIn('cal_mlp_Q1',f)
        self.assertTrue(f['cal_'+spec.name].between(0,1).all())
        self.assertEqual(f.groupby('pid').fold.nunique().max(),1)

    def test_change_threshold_requires_common_gain_for_both_models_and_schemes(self):
        from energy.refine.selection import choose_threshold
        frame=pd.DataFrame([dict(scheme=s,model=m,threshold=t,lower=float(t==.35),cost=t)
                            for t in (.3,.35,.4,.5) for s in ('group','time') for m in ('a','b')])
        self.assertEqual(choose_threshold(frame,['a','b']),.35)
        frame.loc[7,'lower']=-.001
        self.assertEqual(choose_threshold(frame,['a','b']),.4)
        with self.assertRaises(ValueError):
            choose_threshold(frame.drop(index=7),['a','b'])

    def test_controlled_contrasts_change_only_one_factor(self):
        from energy.refine.compare import contrasts
        from energy.refine.run import grid
        specs={s.name:s for s in grid()}
        pairs=contrasts(dict(light='residual_Q1_28_day',full='direct_F6-H_28_person',
                             three='direct_B3_14_day'))
        mapping={'weight':'weighting','offset':'family','window':'window'}
        for label,ref,cand in pairs:
            if label not in mapping:
                continue
            first,second=vars(specs[ref]),vars(specs[cand])
            self.assertEqual([k for k in first if first[k]!=second[k]],[mapping[label]])
        self.assertEqual(sum(label=='weight' for label,_,_ in pairs),28)
        self.assertEqual(sum(label=='offset' for label,_,_ in pairs),24)
        self.assertEqual(sum(label=='window' for label,_,_ in pairs),48)


class DiagnosticTest(unittest.TestCase):
    def test_independent_calendar_verifier_catches_displaced_history(self):
        from energy.refine.inputs import calendar
        from energy.refine.validate import check_calendar
        d=pd.Timestamp('2022-02-03')
        df=pd.DataFrame({'pid':['A']*4,'day':[d-pd.Timedelta(days=k) for k in (1,2,8,29)],
                         'q4':[5,1,4,1]})
        keys=pd.DataFrame({'pid':['A','B'],'day':[d,d]})
        h=calendar(df,keys)
        check_calendar(df,keys,h)
        h[28].low[0]-=1
        with self.assertRaises(AssertionError):
            check_calendar(df,keys,h)

    def test_saver_refuses_model_choice_from_other_training_signature(self):
        from energy.refine.diagnose import selection
        from unittest.mock import patch
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'selection.json').write_text('{"sha256":"old"}')
            with patch('energy.refine.diagnose.SUMMARY',Path(d)), patch(
                    'energy.refine.diagnose.check_signature',return_value='new'):
                with self.assertRaises(ValueError):
                    selection()


class ForecastTest(unittest.TestCase):
    def test_diary_needs_yesterday_but_not_28_full_days(self):
        from energy.refine.forecast import clean_input
        series=[{'day':'2022-04-01','q4':2},{'day':'2022-04-04','q4':4},
                {'day':'2022-04-05','q4':1},{'day':'2022-04-06','q4':1}]
        days,keys=clean_input(series,'2022-04-05','Q1')
        self.assertEqual(days.q4.tolist(),[2,4])
        self.assertEqual(keys.day.iloc[0],pd.Timestamp('2022-04-05'))
        with self.assertRaises(ValueError):
            clean_input(series,'2022-04-04','Q1')
        with self.assertRaises(ValueError):
            clean_input(series,'2022-04-05','F6')
        with self.assertRaises(ValueError):
            clean_input(series+[series[0]],'2022-04-05','Q1')
        with self.assertRaises(ValueError):
            clean_input([{'pid':'A',**series[0]},{'pid':'B',**series[1]}],'2022-04-05','Q1')
        with self.assertRaises(ValueError):
            clean_input([{'day':'2022-04-04','q4':2.1}],'2022-04-05','Q1')

    def test_numeric_archive_handles_residual_and_checks_integrity(self):
        from energy.refine.forecast import predict
        from energy.refine.inputs import calendar,design_matrix
        from energy.features import features
        from energy.network import DiaryMLP
        from energy.source import canonical
        from energy.refine.forecast import clean_input
        import hashlib
        import tempfile
        from pathlib import Path
        r=[{'day':'2022-04-01','q4':2},{'day':'2022-04-04','q4':4}]
        days,keys=clean_input(r,'2022-04-05','Q1')
        f,h=features(days,keys),calendar(days,keys)
        x,_,state=design_matrix(f.tables['Q1'],h[28],28,train=[0],rate=.2)
        zero={k:(v*0).tolist() for k,v in DiaryMLP(x.shape[1]).state_dict().items()}
        obj=dict(preprocess=state,states=[zero]*3,calibration={'a':1.,'b':0.},
                 spec=dict(family='residual',window=28,group='Q1',weighting='day'))
        with tempfile.TemporaryDirectory() as folder:
            dest=Path(folder)/'light.json'
            dest.write_bytes(canonical(obj))
            digest=hashlib.sha256(dest.read_bytes()).hexdigest()
            (dest.parent/'manifest.json').write_bytes(canonical(dict(
                threshold=.4,models={'light':{'sha256':digest,'name':'residual_Q1_28_day'}})))
            a=predict(r,'2022-04-05',folder=folder)
            self.assertAlmostEqual(a['probability'],.4,places=6)
            self.assertEqual(a['observations'],1)
            self.assertEqual(a,predict(r+[{'day':'2022-04-05','q4':5}],'2022-04-05',folder=folder))
            dest.write_text('{}')
            with self.assertRaises(ValueError):
                predict(r,'2022-04-05',folder=folder)

    def test_refit_schedule_uses_only_outer_group_epochs_for_each_seed(self):
        from energy.refine.final import frozen_epochs
        trace=[dict(split=f'G{i}',seed=s,best=3*i+s-42) for i in range(1,6) for s in (42,43,44)]
        trace.extend(dict(split=f'G{i}.c1',seed=42,best=80) for i in range(1,6))
        trace.append(dict(split='T1',seed=42,best=77))
        self.assertEqual(frozen_epochs(trace),[9,10,11])
        with self.assertRaises(ValueError):
            frozen_epochs(trace[1:])


class SummaryTest(unittest.TestCase):
    def test_one_row_per_method_in_the_cross_validation_comparison(self):
        from energy.refine.compare import side_by_side
        rows=[]
        for m,dup in [('mlp_Q1',''),('plain_Q1_0_day','mlp_Q1'),('residual_Q1_28_day','')]:
            for s in ('group','time'):
                rows.append(dict(model=m,scheme=s,repeat_of=dup,brier=.16 if s=='time' else .17,
                                 within_auc=.59,ece=.015,log_loss=.5))
        result=side_by_side(pd.DataFrame(rows),{'light':'residual_Q1_28_day'})
        self.assertEqual(set(result['模型']),{'mlp_Q1','residual_Q1_28_day'})
        self.assertEqual(result.iloc[0]['选型'],'默认')
        self.assertAlmostEqual(result.iloc[0]['前推 Brier'],.16)


class FinalWeightsTest(unittest.TestCase):
    def test_frozen_weights_work_offline_and_respect_question_boundaries(self):
        from energy.refine.forecast import MODELS,predict
        from unittest.mock import patch
        if not (MODELS/'manifest.json').exists():
            self.skipTest('requires frozen development weights')
        sample={'day':'2022-02-02','q4':4,'q2':2,'q3':2,'q5':3,'q6_7':2,'q6_6':3}
        today='2022-02-03'
        with patch('energy.source.verify_dev',side_effect=AssertionError('unexpected training access')):
            q=predict([sample],today)
            self.assertEqual(q,predict([{'day':sample['day'],'q4':4}],today))
            f=predict([sample],today,mode='full')
            self.assertNotEqual(f['model'],q['model'])
            self.assertEqual(f['threshold'],q['threshold'])
            for answer in (q,f):
                self.assertEqual(answer['observations'],0)
                self.assertTrue(0<answer['probability']<1)
                self.assertEqual(answer['at_or_above_threshold'],
                                 answer['probability']>=answer['threshold'])
            with self.assertRaises(ValueError):
                predict([{**sample,'q6_6':7}],today,mode='full')
