"""One fixed policy grid, shared across model runs, diagnostics and verification."""
from dataclasses import dataclass
from functools import lru_cache
import pandas as pd

from .diary import development, clean, pairs
from .design import schedule, remap
from .features import features, Inputs

POLICIES = {'main':(23,False), 'late':(24,False), 'drop':(23,True), 'late_drop':(24,True)}


@dataclass
class Cohort:
    days: pd.DataFrame
    audit: dict
    all_pairs: pd.DataFrame
    frame: pd.DataFrame
    f: Inputs
    splits: dict


@lru_cache(maxsize=1)
def raw():
    return development()


@lru_cache(maxsize=4)
def cohort(policy='main'):
    days, audit = clean(raw(), *POLICIES[policy])
    p = pairs(days)
    ref = p.loc[p.F6].reset_index(drop=True)
    if ref.pid.nunique() != 132:
        raise ValueError('Missing development participants; review cohort construction.')
    x = features(days, ref)
    if policy == 'main':
        split = schedule(ref) + schedule(ref, 'time')
    else:
        m = cohort('main')
        split = [remap(s, m.frame, ref) for s in m.splits.values() if s.name.startswith('G')]
    return Cohort(days, audit, p, ref, x, {s.name:s for s in split})
