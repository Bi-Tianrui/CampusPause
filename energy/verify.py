"""Rebuild records from CSV by an independent calendar loop and check fitted outputs."""
from collections import defaultdict
from datetime import datetime, timedelta
import csv
import hashlib

import numpy as np
import pandas as pd

from .cohort import cohort, POLICIES
from .run import jobs, paths, read_prediction, signature
from .source import ROOT, RAW, access, canonical, verify_dev


def require(condition, message):
    if not condition:
        raise ValueError(message)


NAMES = ('q4','q2','q6_7','q3','q5','q6_6')


def reference_days(rows, end_hour, strict):
    """For these files all values are either absent or in range. Reject anything else."""
    pool = defaultdict(list)
    for r in rows:
        a,b = (datetime.fromisoformat(s) for s in r[2:4])
        if not (17 <= a.hour < end_hour and a.date()==b.date() and a<=b):
            continue
        answers = tuple(int(float(s)) if s else None for s in r[4:])
        for i,v in enumerate(answers):
            require(v is None or 1<=v<=(6 if 4<=i<=7 else 5),'Unexpected input range')
        if answers[2] is not None:
            pool[a.date()].append(answers)
    result={}
    for day, versions in pool.items():
        if len(set(versions))>1 or (strict and len(versions)>1):
            continue
        result[day]=tuple(versions[0][i] for i in [2,0,6,1,3,5])
    return result


def window(days, target):
    """Straightforward reference implementation. Retain exactly eight calendar days."""
    prior = [days.get(target-timedelta(days=i)) for i in range(8,0,-1)]
    recent=[r[0] for r in prior[1:] if r]
    obj=dict(smooth_n=len(recent),smooth_k=sum(v<=2 for v in recent))
    for i,q in enumerate(NAMES):
        v = prior[-1][i]
        hist=[r[i] for r in prior[:-1] if r is not None and r[i] is not None]
        n=len(hist)
        obj[q+'_n']=n
        obj[q+'_has']=int(n>0)
        if q in ('q6_6','q6_7'):
            for k in range(1,7):
                obj[f'{q}_bin{k}']=int(v==k)
                obj[f'{q}_freq{k}']=hist.count(k)/n if n else np.nan
        else:
            obj[q]=v
            avg=sum(hist)/n if n else np.nan
            obj[q+'_mean']=avg
            obj[q+'_delta']=v-avg
            if i==0:
                obj['q4_low']=sum(s<=2 for s in hist)/n if n else np.nan
    seq, observed, prev = [],[],None
    for t,row in enumerate(prior):
        vector=[]
        for i,v in enumerate(row or (None,)*6):
            if i==2 or i==5:
                vector.extend(int(v==k) for k in range(1,7))
            else:
                vector.append((v-3)*.5 if v is not None else 0)
        gap=1.0 if prev is None else (t-prev)/8
        if t==7:
            obj['last']=vector+[gap]
        else:
            mask=[int(s is not None) for s in row] if row else [0]*6
            seq.append(vector+mask+[gap])
            observed.append(row is not None)
        if row:
            prev=t
    obj.update(sequence=seq, observed=observed)
    return obj


def check_roles(frame, cut):
    ids=frame.pid.to_numpy()
    if cut.name.startswith('T'):
        require(frame.day.iloc[cut.train].max()<frame.day.iloc[cut.eval].min(),
                'Forecast training precedes evaluation dates')
    require(np.array_equal(np.sort(np.concatenate([s.eval for s in cut.inner])),cut.train),
            'Incomplete or repeated calibration records')
    for s in [cut,*cut.inner]:
        if s is not cut:
            require(np.array_equal(np.sort(np.r_[s.train,s.eval]),cut.train),
                    'Inner role mismatch')
        require(np.array_equal(np.sort(np.r_[s.fit,s.stop]),s.train),
                'An early-stop role is missing or repeated')
        require(set(ids[s.fit]).isdisjoint(ids[s.stop]), 'Early-stopping person leakage')
        if s is not cut or cut.name.startswith('G'):
            require(set(ids[s.train]).isdisjoint(ids[s.eval]), 'Fold person leakage')


def validate_score(frame, name, summary):
    err=(frame[name]-frame.low)**2
    macro=err.groupby(frame.pid).mean().mean()
    require(frame.pid.nunique()==summary['people'] and len(frame)==summary['pairs']
            and frame.low.sum()==summary['low'], 'Outcome count mismatch')
    require(abs(macro-summary['brier'])<1e-10 and abs(err.mean()-summary['brier_day'])<1e-10,
            'Student- or day-weighted probability score is inconsistent')


def check_records(receipts, key):
    """Match all days, all eligible pairs and all feature arrays for one policy."""
    c=cohort(key)
    count=0
    expected=[]
    aux=[]
    for j,receipt in enumerate(receipts,1):
        with (RAW/(receipt['pid']+'.csv')).open(encoding='utf-8-sig') as file:
            rows=csv.reader(file)
            next(rows)
            dates=reference_days(rows,*POLICIES[key])
        count+=len(dates)
        for d in sorted(dates):
            last=dates.get(d-timedelta(days=1))
            if last is None or None in last:
                continue
            expected.append((f'D{j:03d}',pd.Timestamp(d),*last,dates[d][0],int(dates[d][0]<=2)))
            aux.append(window(dates,d))
    require(count==len(c.days),'Date filtering mismatch')
    actual=c.frame[['pid','day',*NAMES,'target','low']]
    require(expected==list(actual.itertuples(index=False,name=None)),'Date pair mismatch')
    for name in ('smooth_k','smooth_n','sequence','last','observed'):
        np.testing.assert_array_equal(getattr(c.f,name),np.array([row.pop(name) for row in aux]))
    ref=pd.DataFrame(aux)
    require(set(ref.columns)==set(c.f.tables['F6-H'].columns),'Reference is incomplete')
    for name,table in c.f.tables.items():
        np.testing.assert_allclose(table.to_numpy(),ref[table.columns].to_numpy(),rtol=0,
                                   atol=1e-12,equal_nan=True,err_msg=name)
    for split in c.splits.values():
        check_roles(c.frame, split)
    print(key, len(expected), 'pairs and all feature values checked', flush=True)
    return dict(days=count,pairs=len(expected),outer_splits=len(c.splits),
                inner_splits=sum(len(s.inner) for s in c.splits.values()))


def check_files():
    from .replay import replay
    tables = ROOT/'results/metrics'
    scores=pd.read_csv(tables/'scores.csv')
    checked=0
    count=0
    trials=0
    deltas=[]
    for (policy,scheme), group in scores.groupby(['policy','scheme']):
        f=ROOT/f'results/private/oof_{policy}_{scheme}.csv.gz'
        df=pd.read_csv(f,parse_dates=['day'],float_precision='round_trip')
        require(not df.duplicated(['pid','day']).any(),'Repeated evaluation record')
        c=cohort(policy)
        prefix='G' if scheme=='group' else 'T'
        for _,summary in group.iterrows():
            validate_score(df,summary.version+'_'+summary.model,summary)
            checked+=1
        for job in jobs():
            kind,fold,family,variant=job
            if policy!=kind or not fold.startswith(prefix):
                continue
            path,ckpt=paths(job)
            data=read_prediction(path)
            cut=c.splits[fold]
            np.testing.assert_array_equal(cut.eval,data['idx'])
            ref=c.frame.iloc[cut.eval]
            sub=df[df.fold==fold]
            for field in ('day','pid','target','q4','low'):
                np.testing.assert_array_equal(sub[field].to_numpy(),ref[field].to_numpy())
            for v in ['raw','cal']:
                np.testing.assert_array_equal(data[v],sub[f'{v}_{family}_{variant}'].to_numpy())
            if family=='rule':
                p0=c.frame.iloc[cut.train].low.mean()
                if variant=='constant':
                    expected=np.repeat(p0,len(sub))
                elif variant=='yesterday':
                    rates=c.frame.iloc[cut.train].groupby('q4').low.mean()
                    expected=sub.q4.map(rates).fillna(p0).to_numpy()
                else:
                    n=c.f.smooth_n[cut.eval]
                    k=c.f.smooth_k[cut.eval]
                    expected=(k+3*p0)/(n+3)
                np.testing.assert_array_equal(data['raw'],expected)
            if family in ('mlp','gru'):
                log=data['meta']['trace']
                expected={(s.name,seed) for s in [cut,*cut.inner] for seed in (42,43,44)}
                require(len(log)==len(expected) and {(r['split'],r['seed']) for r in log}==expected,
                        'Unexpected seeds or calibration split')
                for r in log:
                    require(r['best']==np.argmin(r['curve'])+1 and r['valid_bs']==min(r['curve'])
                            and r['tried']==len(r['curve'])==min(r['best']+8,80),
                            'Inconsistent early-stopping record')
                    trials+=1
            if ckpt:
                rep=replay(ckpt,c.f,cut.eval)
                delta=max(float(np.max(np.abs(rep[k]-data[k]))) for k in ('raw','cal'))
                require(delta<=1e-7,'Replayed prediction mismatch')
                deltas.append(delta)
            count+=1
    require(count==len(jobs()) and checked==2*len({(p,f[0],m,v) for p,f,m,v in jobs()}),
            'Missing or extra model groups')
    require(len(deltas)==sum(paths(job)[1] is not None for job in jobs()), 'Checkpoint count')
    return dict(jobs=count,score_rows=checked,early_stopping_traces=trials,
                replayed_checkpoints=len(deltas),replay_max_abs_delta=max(deltas))


def verify():
    dev,held=access()
    receipts=verify_dev()
    sig=(ROOT/'results/private/signature.json').read_bytes()
    require(sig==canonical(signature()),'Training signature mismatch')
    require(set(held).isdisjoint(p.stem for p in RAW.iterdir()),'Unexpected holdout file')
    raw_checks={key:check_records(receipts,key) for key in POLICIES}
    result=dict(development=len(dev),heldout_identifiers=len(held),heldout_files_in_raw=0,
                signature_digest=hashlib.sha256(sig).hexdigest(),policies=raw_checks,**check_files())
    (ROOT/'results/verification.json').write_bytes(canonical(result))
    print('All development cross-checks passed.',result['jobs'],'jobs,',
          result['replayed_checkpoints'],'weight files.')


if __name__=='__main__':
    verify()
