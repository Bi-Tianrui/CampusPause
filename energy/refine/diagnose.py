"""Post-selection checks only. No new candidates or threshold changes."""
import argparse
import json
import numpy as np
import pandas as pd

from ..audit import write_csv
from ..cohort import cohort, POLICIES
from ..evaluate import align
from ..features import features
from ..metrics import paired, weights
from ..report import collect as previous, score
from .inputs import calendar
from .run import (check_signature, execute, grid, location, read_fit, replay, SUMMARY)
from .selection import interval


def selection():
    decision=json.loads((SUMMARY/'selection.json').read_text())
    if decision['sha256']!=check_signature():
        raise ValueError('Choices do not belong to this development run')
    names={s.name:s for s in grid()}
    return {key:names[decision['choices'][key]] for key in ('light','full')},decision['threshold']


def sensitivity_jobs(specs):
    return [(key,fold,s) for key in POLICIES if key!='main' for fold in cohort(key).splits
            for s in specs.values()]


def q1_missing(spec):
    """Replay the original G1..G5 networks for Q4 pairs without all five extra items."""
    c=cohort()
    other=c.all_pairs.loc[~c.all_pairs.F6].reset_index(drop=True)
    if not len(other):
        return pd.DataFrame()
    f,h=features(c.days,other),calendar(c.days,other)
    p=np.full(len(other),np.nan)
    rate=np.full(len(other),np.nan)
    for name,cut in c.splits.items():
        if name.startswith('G'):
            roles=c.frame.pid.iloc[cut.eval].unique()
            idx=np.flatnonzero(other.pid.isin(roles))
            if not len(idx):
                continue
            if np.isfinite(p[idx]).any() or set(roles)&set(c.frame.pid.iloc[cut.train]):
                raise ValueError('Person must be scored once by a model fit on other people')
            path=location('main',name,spec).with_suffix('.pt')
            p[idx]=replay(path,f,h,idx)['cal']
            rate[idx]=c.frame.low.iloc[cut.train].mean()
    ids,y=other.pid.to_numpy(),other.low.to_numpy()
    return pd.DataFrame([dict(model=m,**score(ids,y,prob)[0]) for m,prob in
                         [(spec.name,p),('rule_constant',rate)]])


def policies(specs):
    for policy in POLICIES:
        c=cohort(policy)
        df,_,_=previous(policy,'group')
        ids,y=df.pid.to_numpy(),df.low.to_numpy()
        keys=['pid','day','low']
        pd.testing.assert_frame_equal(df[keys],c.frame[keys])
        pred={name:df['cal_'+name].to_numpy() for name in ('rule_smooth7','mlp_B3','mlp_F6')}
        for spec in specs.values():
            fits=[read_fit(policy,fold,spec) for fold in c.splits if fold.startswith('G')]
            pred[spec.name]=align(fits,np.arange(len(ids)))['cal']
        short,full=specs['light'].name,specs['full'].name
        for ref,cand in [('rule_smooth7',short),('mlp_B3',short),('mlp_F6',full),(short,full)]:
            b=score(ids,y,pred[cand])[0]
            yield dict(policy=policy,ref=ref,candidate=cand,**b,
                       **paired(ids,y,pred[ref],pred[cand]))


def exposure(specs,t):
    """Proxy utility compared to two trivial decisions and a recent-history rule."""
    from .compare import collect
    from .train import Spec
    recent=Spec('recent','Q1',28)
    for scheme in ('group','time'):
        df=collect(scheme,[*specs.values(),recent])
        y=df.low.to_numpy().astype(bool)
        ids=df.pid.to_numpy()
        w=weights(ids)
        flags={name:df['cal_'+name].to_numpy()>=t for name in
               [recent.name,'mlp_Q1','mlp_F6',*(s.name for s in specs.values())]}
        flags.update(never=np.zeros(len(y),bool),always=np.ones(len(y),bool))
        cost={name: (flag&~y).astype(float)+1.5*(~flag&y) for name,flag in flags.items()}
        for key,s in specs.items():
            cand=s.name
            for ref in flags:
                if ref==cand:
                    continue
                a,b=flags[ref],flags[cand]
                d=pd.Series(cost[ref]-cost[cand]).groupby(ids).mean()
                gain,lo,hi=interval(d)
                yield dict(scheme=scheme,ref=ref,candidate=cand,threshold=t,cost=w@cost[cand],
                           reference_cost=w@cost[ref],gain=gain,lower=lo,upper=hi,
                           change=w@(a!=b),more_flags=w@(~a&b),fewer_flags=w@(a&~b))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=4,choices=range(1,9))
    specs,t=selection()
    execute(sensitivity_jobs(specs),cli.parse_args().workers)
    write_csv(pd.DataFrame(policies(specs)),SUMMARY/'sensitivity.csv')
    write_csv(q1_missing(specs['light']),SUMMARY/'missing_extras.csv')
    write_csv(pd.DataFrame(exposure(specs,t)),SUMMARY/'decision_changes.csv')


if __name__=='__main__':
    main()
