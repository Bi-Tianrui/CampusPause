"""Offline verification of fold predictions, dates, roles and frozen choices."""
from datetime import timedelta
import json

import numpy as np
import pandas as pd

from ..cohort import cohort
from ..fit import recalibrate, SEEDS
from ..source import canonical
from ..verify import check_roles, require
from .run import (check_signature, history, location, main_jobs, NEURAL, read_fit,
                  replay, SUMMARY)


def check_calendar(days,keys,hist):
    """Reference loop over calendar dates, independent of the panel join."""
    from math import isfinite
    dates={(p,d.date()):float(x) for p,d,x in days[['pid','day','q4']].itertuples(index=False,name=None)}
    deltas=[timedelta(days=i) for i in range(1,max(hist)+2)]
    reference={w:[] for w in hist}
    for p,day in keys[['pid','day']].itertuples(index=False,name=None):
        d=day.date()
        values=[dates.get((p,d-delta),np.nan) for delta in deltas]
        for w in hist:
            recent=values[:w]
            prior=values[1:w+1]
            reference[w].append([sum(map(isfinite,prior)),sum(v<=2 for v in prior),
                                 sum(map(isfinite,recent)),sum(v<=2 for v in recent)])
    for w,actual in hist.items():
        a=np.column_stack([actual.count,actual.low,actual.recent_count,actual.recent_low])
        np.testing.assert_array_equal(a,np.asarray(reference[w]))


def check_jobs(jobs):
    replayed=traces=0
    maximum=0.
    for policy,fold,s in jobs:
        c=cohort(policy)
        cut=c.splits[fold]
        saved=read_fit(policy,fold,s)
        meta=saved['meta']
        np.testing.assert_array_equal(saved['cal'],recalibrate(saved['raw'],meta['calibration']))
        if s.family in NEURAL:
            expected={(part.name,seed) for part in (cut,*cut.inner) for seed in SEEDS}
            names=[(r['split'],r['seed']) for r in meta['trace']]
            require(len(expected)==len(names) and set(names)==expected,'Missing early-stop fit')
            for r in meta['trace']:
                require(len(r['curve'])==r['tried']==min(80,r['best']+8) and np.isfinite(r['curve']).all()
                        and np.argmin(r['curve'])+1==r['best'],'Invalid epoch selection')
                traces+=1
            path=location(policy,fold,s).with_suffix('.pt')
            p=replay(path,c.f,history(policy),cut.eval)
            replayed+=1
            for key in ('raw','cal'):
                maximum=max(maximum,float(np.max(np.abs(p[key]-saved[key]))))
                np.testing.assert_array_equal(p[key],saved[key])
        elif s.family in ('prior','recent'):
            h=history(policy)[s.window]
            k,n=(h.low,h.count) if s.family=='prior' else (h.recent_low,h.recent_count)
            rate=c.frame.low.iloc[cut.train].mean()
            np.testing.assert_array_equal(saved['raw'],(k[cut.eval]+3*rate)/(n[cut.eval]+3))
    return dict(jobs=len(jobs),replayed=replayed,early_stop_traces=traces,max_abs=maximum)


def verify_selection():
    from .compare import collect,pick
    from .selection import choose_threshold
    from ..verify import validate_score
    scores=pd.read_csv(SUMMARY/'scores.csv')
    chosen,_=pick(scores)
    decision=json.loads((SUMMARY/'selection.json').read_text())
    require(chosen==decision['choices'],'Unexpected choices')
    table=pd.read_csv(SUMMARY/'thresholds.csv')
    t=choose_threshold(table,[chosen['light'],chosen['full']])
    require(t==decision['threshold'],'Unexpected threshold')
    for scheme,part in scores.groupby('scheme'):
        df=collect(scheme)
        require(len(part)==df.filter(regex='^cal_').shape[1] and part.model.is_unique,
                'Missing or repeated model')
        for row in part.to_dict('records'):
            validate_score(df,'cal_'+row['model'],row)
        for r in table[table.scheme==scheme].itertuples():
            flag=df['cal_'+r.model]>=r.threshold
            y=df.low.eq(1)
            err=(flag&~y).astype(float)+1.5*(~flag&y)
            check=float(err.groupby(df.pid).mean().mean())
            require(abs(check-r.cost)<1e-10,'Wrong person-weighted loss')
            require((int((flag&y).sum()),int((flag&~y).sum()),int((~flag&y).sum()),
                     int((~flag&~y).sum()))==(r.tp,r.fp,r.fn,r.tn),'Counts disagree')
    return dict(score_rows=len(scores),threshold_rows=len(table),threshold=t,choices=chosen)


def repeat_outer(specs):
    """Refit one held-person and one forward fold per finalist from seeds only."""
    from .train import fit
    checks=[]
    for s in specs.values():
        for fold in ('G1','T1'):
            c=cohort()
            expected=read_fit('main',fold,s)
            actual=fit(s,c,history('main'),c.splits[fold])
            require(actual['trace']==expected['meta']['trace'],'Early-stop trajectory changed')
            for key in ('raw','cal'):
                np.testing.assert_array_equal(expected[key],actual[key])
            checks.append(dict(fold=fold,model=s.name,pairs=len(actual['cal']),max_abs=0.))
    return checks


def main():
    from .diagnose import selection,sensitivity_jobs
    digest=check_signature()
    choices,_=selection()
    jobs=main_jobs()
    extra=sensitivity_jobs(choices)
    dates={}
    for policy in sorted({j[0] for j in jobs+extra}):
        c=cohort(policy)
        check_calendar(c.days,c.frame,history(policy))
        dates[policy]=len(c.frame)
        for cut in c.splits.values():
            check_roles(c.frame,cut)
    validation=dict(sha256=digest,calendar_pairs=dates,main=check_jobs(jobs),
                    diagnostics=check_jobs(extra),selection=verify_selection(),
                    refit_checks=repeat_outer(choices))
    (SUMMARY/'verification.json').write_bytes(canonical(validation))
    print(validation)


if __name__=='__main__':
    main()
