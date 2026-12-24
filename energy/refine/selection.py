"""Selection on paired development forecasts. No paths to other respondents."""
import numpy as np
import pandas as pd


def rank(table):
    """Minimize the larger of two Brier gaps in the chosen neural input family."""
    t=table.pivot(index='model',columns='scheme',values=['brier','ece'])
    if set(t.brier.columns) != {'group','time'} or t.isna().any().any():
        raise ValueError('Require complete group and time metrics for each candidate')
    result=t.brier.copy().add_prefix('brier_')
    result['worst_gap']=(t.brier-t.brier.min()).max(axis=1)
    result['max_ece']=t.ece.max(axis=1)
    result['window']=table.groupby('model').window.first()
    result['shortlist']=result.worst_gap<=result.worst_gap.min()+.0002+1e-12
    return result.reset_index().sort_values(['shortlist','max_ece','window','worst_gap','model'],
                                           ascending=[False,True,True,True,True]).reset_index(drop=True)


def interval(d):
    """Person-paired uncertainty, conditional on existing fits."""
    a=np.asarray(d,dtype=float)
    if not len(a):
        return np.nan,np.nan,np.nan
    sample=np.random.default_rng(42).choice(a,size=(2000,len(a))).mean(axis=1)
    lo,hi=np.quantile(sample,[.025,.975])
    return float(a.mean()),float(lo),float(hi)


def decisions(df,model,thresholds):
    """Costs concern y only, never activity preference or outcome."""
    from ..metrics import weights
    w=weights(df.pid.to_numpy())
    codes,_=pd.factorize(df.pid,sort=True)
    n=np.bincount(codes)
    y=df.low.to_numpy()==1
    p=df[model].to_numpy()
    if not ((p>=0)&(p<=1)).all():
        raise ValueError('Invalid probabilities')
    base=((p>=.4)&~y).astype(float)+1.5*((p<.4)&y)
    rows=[]
    for t in thresholds:
        flagged=p>=t
        tp,fp,fn,tn=flagged&y,flagged&~y,~flagged&y,~flagged&~y
        flags=np.bincount(codes,weights=flagged)/n
        gain,lo,hi=interval(np.bincount(codes,weights=base-(fp+1.5*fn))/n)
        hit,false,miss,ok=(w[mask].sum() for mask in (tp,fp,fn,tn))
        rows.append(dict(model=model,threshold=t,tp=tp.sum(),fp=fp.sum(),fn=fn.sum(),tn=tn.sum(),
                         trigger=flags.mean(),precision=hit/(hit+false) if flagged.any() else np.nan,
                         recall=hit/(hit+miss) if y.any() else np.nan,
                         specificity=ok/(ok+false) if (~y).any() else np.nan,
                         negative_rate=miss/(miss+ok) if (~flagged).any() else np.nan,
                         cost=false+1.5*miss,equal_cost=false+miss,double_cost=false+2*miss,
                         paired_gain=gain,lower=lo,upper=hi,never=(flags==0).sum(),
                         always=(flags==1).sum(),p10=np.quantile(flags,.1),
                         p50=np.median(flags),p90=np.quantile(flags,.9)))
    return pd.DataFrame(rows)


def choose_threshold(table, models):
    """Retain the prespecified 0.40 unless all four paired intervals favor a change."""
    t=table[table.model.isin(models)]
    g=t.pivot(index='threshold',columns=['model','scheme'],values='lower')
    expected={(m,s) for m in models for s in ('group','time')}
    if set(g.columns)!=expected or g.isna().any().any() or .4 not in g.index:
        raise ValueError('Incomplete threshold comparison')
    candidates=g.index[(g>0).all(axis=1)]
    if candidates.empty:
        return .4
    return float(t[t.threshold.isin(candidates)].groupby('threshold').cost.mean().idxmin())
