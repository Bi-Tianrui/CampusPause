"""Split by student; inner OOF calibration and independent early stopping."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


@dataclass
class Split:
    name: str
    train: np.ndarray
    eval: np.ndarray
    fit: np.ndarray
    stop: np.ndarray
    inner: tuple = ()


def _groups(groups, idx, k):
    for tr, va in GroupKFold(n_splits=k).split(idx, groups=groups[idx]):
        yield idx[tr], idx[va]


def _split(name, groups, train, val, seed, inner=True):
    selector = GroupShuffleSplit(n_splits=1, test_size=0.16, random_state=seed)
    fit, stop = next(selector.split(train, groups=groups[train]))
    subs = ()
    if inner:
        subs = tuple(_split(f'{name}.c{j}', groups, t, v, seed*10+j, inner=False)
                     for j, (t,v) in enumerate(_groups(groups, train, 3), 1))
    return Split(name, train, val, train[fit], train[stop], subs)


def schedule(frame, scheme='group'):
    groups = frame.pid.to_numpy()
    idx = np.arange(len(frame))
    if scheme == 'group':
        return [_split(f'G{j}', groups, tr, val, 42+j)
                for j, (tr, val) in enumerate(_groups(groups, idx, 5), 1)]
    if scheme == 'time':
        cuts = pd.to_datetime(['2022-01-01','2022-04-01','2022-07-01'])
        day = frame.day.to_numpy()
        return [_split(f'T{j}', groups, idx[day < start], idx[(day >= start) & (day < end)], 52+j)
                for j, (start, end) in enumerate(zip(cuts, [*cuts[1:], pd.Timestamp.max]), 1)]
    raise ValueError(scheme)


def remap(s, reference, variant):
    """Keep all person roles unchanged when changing the cleaning policy."""
    if not s.name.startswith('G') or set(reference.pid) != set(variant.pid):
        raise ValueError('Requires identical participant sets and group CV.')

    def indices(ii):
        return np.flatnonzero(variant.pid.isin(reference.pid.iloc[ii].unique()))

    return Split(s.name, indices(s.train), indices(s.eval), indices(s.fit), indices(s.stop),
                 tuple(remap(i, reference, variant) for i in s.inner))
