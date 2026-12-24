"""All comparisons use the same held-out student-date keys within each scheme."""
import numpy as np
import pandas as pd

from ..cohort import cohort
from ..evaluate import align
from ..report import collect as previous_predictions
from ..run import signature
from ..source import ROOT, canonical
from .run import grid, read_fit, history


def collect(scheme, configs=None):
    """Join the original 25 methods and the last experiments without modifying old runs."""
    if (ROOT/'results/private/signature.json').read_bytes()!=canonical(signature()):
        raise ValueError('Original development runs do not match the current code or data')
    previous,_,_=previous_predictions('main',scheme)
    c=cohort()
    prefix={'group':'G','time':'T'}[scheme]
    cuts=[s for s in c.splits.values() if s.name.startswith(prefix)]
    idx=np.sort(np.concatenate([s.eval for s in cuts]))
    ref=c.frame.iloc[idx]
    for key in ['pid','day','low','target','q4']:
        np.testing.assert_array_equal(previous[key].to_numpy(),ref[key].to_numpy())
    extra={f'coverage_{w}':h.count[idx] for w,h in history('main').items()}
    for spec in (grid() if configs is None else configs):
        saved=[read_fit('main',s.name,spec) for s in cuts]
        for version,p in align(saved,idx).items():
            if spec.family=='plain' and spec.weighting=='day':
                np.testing.assert_array_equal(p,previous[f'{version}_mlp_{spec.group}'])
            if spec.family=='recent' and spec.window==7:
                np.testing.assert_array_equal(p,previous[version+'_rule_smooth7'])
            extra[version+'_'+spec.name]=p
    return pd.concat([previous,pd.DataFrame(extra)],axis=1,verify_integrity=True)


def contrasts(picks):
    from dataclasses import replace
    from itertools import combinations
    from .inputs import WINDOWS
    from .run import NEURAL
    pairs=[]
    def add(label,ref,cand):
        if ref!=cand:
            pairs.append((label,ref,cand))
    for s in grid():
        if s.family not in NEURAL:
            continue
        if s.weighting=='person':
            add('weight',replace(s,weighting='day').name,s.name)
        if s.family=='residual':
            add('offset',replace(s,family='direct').name,s.name)
        if s.window==WINDOWS[-1]:
            for u,v in combinations(WINDOWS,2):
                add('window',replace(s,window=u).name,replace(s,window=v).name)
        if s.group=='F6':
            for group in ('Q1','B3'):
                add('questions',replace(s,group=group).name,s.name)
            add('history',s.name,replace(s,group='F6-H').name)
        if s.family=='residual' and s.weighting=='day' and s.window==28:
            add('primary' if s.group in ('Q1','F6') else 'old', 'mlp_'+s.group,s.name)
        if s.name in picks.values():
            for base in ['rule_constant','rule_smooth7','mlp_'+s.group,'tree_F6-H',
                         'recent_Q1_28_day','prior_Q1_28_day', 'mlp_B3','mlp_F6','mlp_Q1',
                         'recent_Q1_14_day','lr_Q1_28_day','tree_Q1_28_day']:
                add('selected',base,s.name)
            if s.window:
                for alg in ('lr','tree'):
                    add('selected',replace(s,family=alg,weighting='day').name,s.name)
    for u,v in [('light','three'),('light','full'),('three','full')]:
        add('modes',picks[u],picks[v])
    return list(dict.fromkeys(pairs))


def metrics_for(df,scheme):
    from ..diagnostics import separate
    from ..metrics import weights
    from ..report import score
    specs={s.name:s for s in grid()}
    ids,y=df.pid.to_numpy(),df.low.to_numpy()
    parts=separate(df).set_index('model')
    rows,bins,folds=[],[],[]
    for name,data in parts.iterrows():
        raw,_=score(ids,y,df['raw_'+name].to_numpy())
        p=df['cal_'+name].to_numpy()
        m,rel=score(ids,y,p)
        if abs(data.brier-m['brier'])>1e-12 or abs(data.auc-m['within_auc'])>1e-12:
            raise AssertionError('Disagreement in per-person metrics')
        spec=specs.get(name)
        info=vars(spec) if spec else dict(family=name.split('_')[0],group=name.split('_')[1])
        repeat=''
        if spec and spec.family=='plain' and spec.weighting=='day':
            repeat='mlp_'+spec.group
        if name=='recent_Q1_7_day':
            repeat='rule_smooth7'
        tag=dict(scheme=scheme,model=name)
        rows.append(dict(**tag,**info,stage='refine' if spec else 'original',repeat_of=repeat,
                         **m,raw_brier=raw['brier'],raw_ece=raw['ece'],
                         level=data.level,fluctuation=data.fluctuation))
        bins.append(rel.assign(**tag))
        for fold,idx in df.groupby('fold').indices.items():
            w=weights(ids[idx])
            folds.append(dict(**tag,fold=fold,brier=w@((p[idx]-y[idx])**2),
                              people=len(np.unique(ids[idx])),pairs=len(idx)))
    return pd.DataFrame(rows), pd.concat(bins,ignore_index=True), pd.DataFrame(folds)


def pick(scores):
    from .selection import rank
    from .run import NEURAL
    choices,ranking={},[]
    nets=scores[(scores.stage=='refine') & scores.family.isin(NEURAL)]
    for mode,groups in dict(light=['Q1'],full=['F6','F6-H'],three=['B3']).items():
        r=rank(nets[nets.group.isin(groups)]).assign(mode=mode)
        choices[mode]=r.iloc[0].model
        ranking.append(r)
    return choices,pd.concat(ranking,ignore_index=True)


def effects(df,scheme,picks,folds):
    from ..diagnostics import _aucs
    from ..metrics import paired,weights
    from .selection import interval
    aucs=_aucs(df)
    bs=folds[folds.scheme==scheme].pivot(index='fold',columns='model',values='brier')
    ids,y=df.pid.to_numpy(),df.low.to_numpy()
    w=weights(ids)
    for label,ref,cand in contrasts(picks):
        a,b='cal_'+ref,'cal_'+cand
        delta,lo,hi=interval(aucs[b]-aucs[a])
        p,q=df[a].to_numpy(),df[b].to_numpy()
        yield dict(scheme=scheme,contrast=label,ref=ref,candidate=cand,
                   **paired(ids,y,p,q),auc_gain=delta,auc_lower=lo,auc_upper=hi,
                   auc_people=len(aucs),winning_folds=(bs[ref]>bs[cand]).sum(),
                   folds=len(bs),flip_040=w@((p>=.4)!=(q>=.4)))


def stratify(df,scheme,models):
    from ..metrics import paired
    from ..report import score
    ranges={'0':(0,0),'1-6':(1,6),'7-13':(7,13),'14-20':(14,20),'21-28':(21,28)}
    for label,(lo,hi) in ranges.items():
        part=df[df.coverage_28.between(lo,hi)]
        if part.empty:
            continue
        ids,y=part.pid.to_numpy(),part.low.to_numpy()
        for name in models:
            p=part['cal_'+name].to_numpy()
            m,_=score(ids,y,p)
            d=paired(ids,y,part.cal_mlp_Q1,p)
            yield dict(scheme=scheme,prior_28=label,model=name,**m,
                       gain_vs_old_q1=d['gain'],lower=d['lower'],upper=d['upper'])


def side_by_side(scores,picks):
    """One row per distinct method. Repeat fits serve as reproducibility checks."""
    unique=scores[scores.repeat_of.fillna('').eq('')]
    role={picks[k]:v for k,v in [('light','默认'),('full','可选'),('three','三题对照')] if k in picks}
    result=pd.DataFrame({'模型':list(dict.fromkeys([*role,*unique.model]))})
    result['选型']=result['模型'].map(role).fillna('')
    for key,title in [('brier','Brier'),('within_auc','个人内 AUC'),('ece','ECE'),
                      ('log_loss','对数损失')]:
        wide=unique.pivot(index='model',columns='scheme',values=key)
        for scheme,tag in [('group','五折'),('time','前推')]:
            result[tag+' '+title]=result['模型'].map(wide[scheme])
    if result.isna().any().any():
        raise ValueError('Missing comparison data')
    return result


def main():
    from ..audit import write_csv
    from .inputs import PROTOCOL
    from .run import check_signature, SUMMARY
    from .selection import choose_threshold,decisions
    digest=check_signature()
    oof={s:collect(s) for s in ('group','time')}
    scores,bins,folds=(pd.concat(tables,ignore_index=True) for tables in
                       zip(*(metrics_for(df,s) for s,df in oof.items())))
    picks,ranking=pick(scores)
    focus=list(dict.fromkeys([*picks.values(),'mlp_Q1','mlp_B3','mlp_F6','mlp_F6-H',
                              'tree_F6-H','rule_smooth7','recent_Q1_28_day','lr_Q1_28_day',
                              'residual_Q1_28_day','residual_F6_28_day']))
    diff=pd.DataFrame([row for s,df in oof.items() for row in effects(df,s,picks,folds)])
    depth=pd.DataFrame([row for s,df in oof.items() for row in stratify(df,s,focus)])
    risks=pd.concat([decisions(df,'cal_'+name,PROTOCOL['thresholds']).assign(scheme=s,model=name)
                     for s,df in oof.items() for name in focus],ignore_index=True)
    threshold=choose_threshold(risks,[picks['light'],picks['full']])
    decision=dict(sha256=digest,development_people=132,choices=picks,threshold=threshold,
                  cost={'fp':1,'fn':1.5},threshold_purpose='simulated ordering only',
                  methods_per_scheme=int((scores.repeat_of=='').sum()//2))
    SUMMARY.mkdir(parents=True,exist_ok=True)
    for name,t in dict(scores=scores,folds=folds,reliability=bins,selection=ranking,
                       comparisons=diff,history=depth,thresholds=risks).items():
        write_csv(t,SUMMARY/(name+'.csv'))
    write_csv(side_by_side(scores,picks),SUMMARY/'横向对照.csv')
    (SUMMARY/'selection.json').write_bytes(canonical(decision))
    print(decision,flush=True)


if __name__=='__main__':
    main()
