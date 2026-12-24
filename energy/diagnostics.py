"""Post hoc diagnostics only. Never feed these full-person summaries to a model."""
import numpy as np
import pandas as pd

from .audit import INTERNAL, write_csv
from .metrics import weights
from .report import OUT
from .source import ROOT

EXTRA = ROOT/'results/diagnostics'


def _aucs(df):
    """Compute each person's AUC from positive class rank sums, averaging exact ties."""
    p=df.filter(regex='^cal_')
    rank=p.groupby(df.pid).rank()
    rank_sums=rank.mul(df.low,axis=0).groupby(df.pid).sum()
    positives=df.groupby('pid').low.sum()
    both=df.groupby('pid').size().sub(positives).mul(positives)
    return rank_sums.sub(positives*(positives+1)/2,axis=0).div(both.mask(both==0),axis=0).dropna()


def separate(df):
    """Split Brier into squared person-average error and within-person residual variance."""
    aucs=_aucs(df)
    rows=[]
    for col in aucs:
        residual=df[col]-df.low
        per_person=residual.groupby(df.pid)
        level=(per_person.mean()**2).mean()
        fluctuation=per_person.var(ddof=0).mean()
        bs=(residual**2).groupby(df.pid).mean().mean()
        if abs(level+fluctuation-bs)>1e-12:
            raise ValueError('Loss decomposition mismatch')
        rows.append(dict(model=col[4:],people=df.pid.nunique(),level=level,fluctuation=fluctuation,
                         brier=bs,auc=aucs[col].mean(),auc_people=len(aucs)))
    return pd.DataFrame(rows)


def auc_changes(df):
    a=_aucs(df)
    rows=[]
    contrasts=[('mlp_B3','mlp_F6'), ('mlp_Q1','mlp_F6'), ('mlp_P5','mlp_F6'),
               ('mlp_F6','mlp_F6-H'),('rule_smooth7','mlp_Q1'),
               ('rule_smooth7','mlp_F6'), ('mlp_F6-H','gru_F6-H')]
    for ref,cand in contrasts:
        if 'cal_'+ref in a and 'cal_'+cand in a:
            d=(a['cal_'+cand]-a['cal_'+ref]).to_numpy()
            rng=np.random.default_rng(42)
            samples=rng.choice(d,size=(2000,len(d)),replace=True).mean(axis=1)
            lo,hi=np.quantile(samples,[.025,.975])
            rows.append(dict(ref=ref,candidate=cand,people=len(d),gain=d.mean(),lower=lo,
                             upper=hi,wins=(d>1e-12).sum(),losses=(d< -1e-12).sum()))
    return pd.DataFrame(rows)


def exposure(df, models, thresholds):
    """Describe who sees a short-first ordering and changes relative to B3."""
    codes, unique=pd.factorize(df.pid)
    y=df.low.to_numpy()
    w=weights(df.pid.to_numpy())
    denom=np.bincount(codes)
    rows=[]
    for model in models:
        for t in thresholds:
            mask=df['cal_'+model].to_numpy()>=t
            ref=df.cal_mlp_B3.to_numpy()>=t
            frac=np.bincount(codes,weights=mask.astype(float))/denom
            lo,mid,hi=np.quantile(frac,[.1,.5,.9])
            shorter=mask & ~ref
            longer=ref & ~mask
            rows.append(dict(model=model,threshold=t,people=len(unique),trigger=frac.mean(),
                             p10=lo,p50=mid,p90=hi,never=(frac==0).sum(),always=(frac==1).sum(),
                             switch_to_short=w[shorter].sum(),switch_to_standard=w[longer].sum(),
                             low_to_short=w[shorter & (y==1)].sum(),
                             low_to_standard=w[longer & (y==1)].sum(),
                             other_to_short=w[shorter & (y==0)].sum(),
                             other_to_standard=w[longer & (y==0)].sum()))
    return pd.DataFrame(rows)


def diagnostics():
    EXTRA.mkdir(parents=True,exist_ok=True)
    scores=pd.read_csv(OUT/'scores.csv').query("policy=='main' and version=='cal'")
    summary, effects=[],[]
    for scheme in ['group','time']:
        df=pd.read_csv(INTERNAL/f'oof_main_{scheme}.csv.gz',float_precision='round_trip')
        parts=separate(df).assign(scheme=scheme)
        check=parts.merge(scores.query('scheme==@scheme'),on='model',validate='1:1')
        np.testing.assert_allclose(check.brier_x,check.brier_y,rtol=0,atol=1e-10)
        np.testing.assert_allclose(check.auc,check.within_auc,rtol=0,atol=1e-10)
        summary.append(parts)
        effects.append(auc_changes(df).assign(scheme=scheme))
        if scheme=='group':
            changes=exposure(df,['mlp_Q1','mlp_B3','mlp_F6','mlp_F6-H','rule_smooth7'],
                             [j/100 for j in range(1,100)])
            check=changes.merge(pd.read_csv(OUT/'thresholds.csv'),on=['model','threshold'],
                                validate='1:1')
            np.testing.assert_allclose(check.trigger_x,check.trigger_y,atol=1e-10,rtol=0)
            write_csv(changes,EXTRA/'trigger_distribution.csv')
    write_csv(pd.concat(summary,ignore_index=True),EXTRA/'error_decomposition.csv')
    write_csv(pd.concat(effects,ignore_index=True),EXTRA/'auc_changes.csv')
    print('Retrospective diagnostics checked against registered scores and threshold tables.')


if __name__=='__main__':
    diagnostics()
