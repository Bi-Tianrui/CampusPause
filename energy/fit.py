"""Fold-local transformations and predictors. All experiments run on CPU."""
import numpy as np
import pandas as pd

from .metrics import weights

SEEDS = (42, 43, 44)
MAX_EPOCHS = 80
PATIENCE = 8
BATCH = 128
LR = 0.001
DECAY = 0.01


def prepare(frame, train=None, *, state=None):
    """Scale ordinal, mean and contrast columns; preserve indicator geometry."""
    if state is None:
        if train is None:
            raise ValueError('Must supply training indices or fitted preprocessing.')
        mu, scale = [], []
        for col, values in frame.iloc[train].items():
            if col.endswith('_n'):
                mean, std = 0., 7.
            elif '_bin' in col or '_freq' in col or col.endswith(('_has', '_low')):
                mean, std = 0., 1.
            else:
                mean, std = values.mean(), values.std(ddof=0)
            mu.append(float(mean) if np.isfinite(mean) else 0.)
            scale.append(float(std) if std > 1e-7 else 1.)
        state = dict(columns=list(frame.columns), center=mu, scale=scale)
    if list(frame.columns) != state['columns']:
        raise ValueError('Unexpected feature order')
    z = (frame.to_numpy(dtype=np.float64) - state['center']) / state['scale']
    # Empty histories have an explicit indicator. For these days use zero
    # after standardization, and all zeros for their category frequencies.
    return np.nan_to_num(z, nan=0.).astype('float32'), state


def rules(y, yesterday, n, k, train, val):
    p0 = y[train].mean()
    tab = np.full(6, p0)
    for code in range(1, 6):
        ii = train[yesterday[train] == code]
        if len(ii):
            tab[code] = y[ii].mean()
    return {'constant': np.full(len(val), p0),
            'yesterday': tab[yesterday[val].astype(int)],
            'smooth7': (k[val] + 3*p0) / (n[val] + 3)}


def neural(family, variant, f, y, ids, cut, seeds, cap, keep):
    """Tune epochs on disjoint people and rerun from scratch on the training fold."""
    import torch
    from .network import pack, fit_predict
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    settings = dict(lr=LR, decay=DECAY, batch=BATCH, patience=PATIENCE)
    target = torch.tensor(y, dtype=torch.float32)
    w = torch.tensor(weights(ids[cut.stop]), dtype=torch.float32)
    def inputs(rows):
        if family == 'gru' and variant == 'F6-H':
            return tuple(torch.from_numpy(a) for a in (f.sequence, f.observed, f.last)), None
        if family != 'mlp':
            raise ValueError(f'Unknown network: {family}:{variant}')
        x, state = prepare(f.tables[variant], rows)
        return (torch.from_numpy(x),), state
    initial, _ = inputs(cut.fit)
    final, state = inputs(cut.train)
    tune = pack(initial, target, cut.fit)
    stop = (*pack(initial, target, cut.stop), w)
    refit = pack(final, target, cut.train)
    evaluation = tuple(a[cut.eval] for a in final)
    probs, trace, params = [], [], []
    for seed in seeds:
        best_epoch, curve = fit_predict(seed, tune, None, epochs=cap, stop=stop, **settings)
        p, weights_out = fit_predict(seed, refit, evaluation, epochs=best_epoch, **settings)
        trace.append(dict(split=cut.name, seed=seed, best=best_epoch, tried=len(curve),
                          valid_bs=curve[best_epoch-1], curve=curve))
        probs.append(p)
        if keep:
            params.append(weights_out)
    snapshot = dict(preprocess=state, states=params) if keep else None
    return np.mean(probs, axis=0, dtype=float), trace, snapshot


def _predict(family, variant, frame, f, cut, seeds, cap, keep=False):
    y = frame.low.to_numpy()
    if family == 'rule':
        p = rules(y, frame.q4.to_numpy(), f.smooth_n, f.smooth_k, cut.train, cut.eval)
        return p[variant], [], None
    if family in ('lr','tree'):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import HistGradientBoostingClassifier
        x, _ = prepare(f.tables[variant], cut.train)
        if family == 'lr':
            est = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
        else:
            est = HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=80, max_leaf_nodes=9, min_samples_leaf=50,
                l2_regularization=2.0, early_stopping=False, random_state=42)
        est.fit(x[cut.train], y[cut.train])
        return est.predict_proba(x[cut.eval])[:,1], [], None
    return neural(family, variant, f, y, frame.pid.to_numpy(), cut, seeds, cap, keep)


def _logit(p):
    from scipy.special import logit
    return logit(np.clip(p, 1e-6, 1-1e-6))


def recalibrate(raw, calibration):
    from scipy.special import expit
    return expit(calibration['a'] * _logit(raw) + calibration['b'])


def fit_fold(family, variant, frame, f, cut, *, seeds=SEEDS, cap=MAX_EPOCHS, keep=False):
    """Fit logit recalibration on nested OOF predictions, never on outer labels."""
    from sklearn.linear_model import LogisticRegression
    tr = cut.train
    ids = frame.pid.to_numpy()
    if len(np.intersect1d(tr, cut.eval)):
        raise ValueError('Overlap between evaluation and fitting')
    raw, log, snapshot = _predict(family, variant, frame, f, cut, seeds, cap, keep)
    if family == 'rule' and variant == 'constant':
        return dict(raw=raw, cal=raw.copy(), calibration={'a':1., 'b':0.},
                    trace=[], snapshot=None)
    oof = np.full(len(frame), np.nan)
    for sub in cut.inner:
        if (np.isfinite(oof[sub.eval]).any() or
                np.intersect1d(ids[sub.train], ids[sub.eval]).size or
                not np.array_equal(np.sort(np.r_[sub.train, sub.eval]), tr)):
            raise ValueError('Invalid calibration fold')
        p, sublog, _ = _predict(family, variant, frame, f, sub, seeds, cap)
        oof[sub.eval] = p
        log.extend(sublog)
    if not np.isfinite(oof[tr]).all() or np.isfinite(oof[cut.eval]).any():
        raise ValueError('Missing or contaminated calibration observations')
    clf = LogisticRegression(C=1., solver='lbfgs', tol=1e-9)
    clf.fit(_logit(oof[tr]).reshape(-1, 1), frame.low.to_numpy()[tr],
            sample_weight=weights(ids[tr])*len(tr))
    calibration = dict(a=float(clf.coef_[0,0]), b=float(clf.intercept_[0]))
    return dict(raw=raw, cal=recalibrate(raw, calibration), calibration=calibration,
                trace=log, snapshot=snapshot)
