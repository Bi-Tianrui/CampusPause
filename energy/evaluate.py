"""Fold-level and participant-level evaluation of saved development predictions."""
import numpy as np
import pandas as pd

from .metrics import weights, metrics, paired


def _fraction(a, b):
    return a / b if b > 0 else np.nan


def threshold_table(ids, y, p, b3):
    """Simulation: two feasible versions, no stated preference, standard first."""
    w = weights(ids)
    rows = []
    for j in range(1, 100):
        t = j/100
        choice = p >= t
        tp, fp = choice & (y == 1), choice & (y == 0)
        fn, tn = ~choice & (y == 1), ~choice & (y == 0)
        precision = _fraction(w[tp].sum(), w[choice].sum())
        recall = _fraction(w[tp].sum(), w[y==1].sum())
        diff = choice != (b3 >= t)
        rows.append(dict(threshold=t, tp=tp.sum(), fp=fp.sum(), fn=fn.sum(), tn=tn.sum(),
                         trigger_day=choice.mean(), trigger=w[choice].sum(),
                         precision=precision, recall=recall,
                         specificity=_fraction(w[tn].sum(),w[y==0].sum()),
                         lift=precision - np.sum(w*y), flip_vs_b3=w[diff].sum(),
                         more_short_vs_b3=w[choice & diff].sum(),
                         more_standard_vs_b3=w[~choice & diff].sum()))
    return pd.DataFrame(rows)


def reliability(ids, y, p):
    """Equal width bins; each student's total weight is equal before binning."""
    w = weights(ids)
    bins = np.minimum((p*10).astype(int),9)
    rows = []
    for j in range(10):
        idx = bins == j
        mass = w[idx].sum()
        rows.append(dict(left=j/10, right=(j+1)/10, n=idx.sum(), mass=mass,
                         people=len(np.unique(ids[idx])),
                         predicted=_fraction(np.sum(w[idx]*p[idx]),mass),
                         observed=_fraction(np.sum(w[idx]*y[idx]),mass)))
    return pd.DataFrame(rows)


def slices(ids, y, p, n):
    rows = []
    for label, lo, hi in [('0',0,0),('1-2',1,2),('3-6',3,6),('7',7,7)]:
        idx = (n>=lo)&(n<=hi)
        if idx.any():
            rows.append(dict(depth=label, **metrics(ids[idx],y[idx],p[idx])))
    return pd.DataFrame(rows)


def align(saved, expected):
    idx = np.concatenate([row['idx'] for row in saved])
    order = idx.argsort()
    if not np.array_equal(idx[order], expected) or len(np.unique(idx)) != len(idx):
        raise ValueError('Missing, extra or duplicated predictions.')
    return {k:np.concatenate([row[k] for row in saved])[order] for k in ('raw','cal')}


def comparisons():
    changes = [('B3','F6'), ('Q1','B3'), ('B3','P5'), ('B3','S4'), ('P5','F6'),
               ('S4','F6'), ('B3','B3-H'), ('F6','F6-H'), ('B3-H','F6-H'),
               ('Q1','F6'), ('Q1','P5'), ('Q1','S4'), ('Q1','B3-H'), ('Q1','F6-H')]
    for family in ['mlp','lr','tree']:
        for left, right in changes:
            yield family+'_'+left, family+'_'+right
    for key in ['Q1','B3','P5','S4','F6','B3-H','F6-H']:
        for baseline in ['lr','tree']:
            yield baseline+'_'+key, 'mlp_'+key
        for rule in ['constant','yesterday','smooth7']:
            for family in ['lr','tree','mlp']:
                yield 'rule_'+rule, family+'_'+key
    for ref in ['rule_constant','rule_smooth7','mlp_Q1','mlp_F6-H','mlp_F6','lr_F6-H']:
        yield ref,'gru_F6-H'


def compare(ids, y, predictions, folds):
    """All vectors are aligned to a common (participant, target day) row index."""
    entries = []
    groups = [folds == name for name in np.unique(folds)]
    weights_by_fold = [weights(ids[mask]) for mask in groups]
    for ref, candidate in comparisons():
        if not {ref,candidate}.issubset(predictions):
            continue
        p, q = predictions[ref], predictions[candidate]
        delta = (p-y)**2 - (q-y)**2
        wins = sum(w @ delta[mask] > 1e-12 for mask,w in zip(groups,weights_by_fold))
        entries.append(dict(ref=ref, candidate=candidate, winning_folds=wins, folds=len(groups),
                            **paired(ids, y, p, q)))
    return pd.DataFrame(entries)


def examples(frame, count=5):
    """Most extreme probability errors, one per student in each direction."""
    items = []
    for value, reason in [(1,'underestimated'),(0,'overestimated')]:
        subset = frame.loc[frame.low==value].copy()
        subset['loss'] = (subset.cal_mlp_F6-value)**2
        subset['direction'] = reason
        items.append(subset.sort_values('loss',ascending=False,kind='stable')
                     .drop_duplicates('pid').head(count))
    return pd.concat(items,ignore_index=True)


def common_days(main, other):
    """Change in F6-vs-B3 gain for identical outcome keys under two pipelines."""
    joined = main.merge(other,on=['pid','day'],validate='one_to_one',suffixes=('_main',''))
    if not (joined.low_main.eq(joined.low) & joined.fold_main.eq(joined.fold)).all():
        raise ValueError('Targets or group folds differ for a common day.')
    ids, y = joined.pid.to_numpy(), joined.low.to_numpy()
    ref = paired(ids, y, joined.cal_mlp_B3_main, joined.cal_mlp_F6_main)
    alt = paired(ids, y, joined.cal_mlp_B3, joined.cal_mlp_F6)
    return dict(gain_main=ref['gain'], gain_change=alt['gain']-ref['gain'], **alt)
