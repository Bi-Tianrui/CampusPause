"""Two nested stages below the original group and rolling outer partitions."""
import numpy as np
from ..design import Split, schedule, _split


def walk(cut):
    yield cut
    for sub in cut.inner:
        yield from walk(sub)


def _time(days, key, train, val, depth=2):
    # Boundaries are entire dates. Target labels from the cutoff are never fitted.
    dates = np.sort(days[train])
    stop_at = dates[int(len(train)*0.84)]
    fit = train[days[train] < stop_at]
    stop = train[days[train] >= stop_at]
    inner = ()
    if depth:
        starts = [dates[int(len(train)*p)] for p in (0.4,0.6,0.8)]
        sub = []
        for j,start in enumerate(starts):
            within = days[train] >= start
            if j < 2:
                within &= days[train] < starts[j+1]
            sub.append(_time(days, f"{key}.c{j+1}", train[days[train] < start], train[within], depth-1))
        inner = tuple(sub)
    return Split(key, train, val, fit, stop, inner)


def validate(data, cut):
    ids = data.pid.to_numpy()
    days = data.day.to_numpy()
    for s in walk(cut):
        if any(len(a)==0 or not np.all(np.diff(a)>0) for a in (s.train,s.eval,s.fit,s.stop)):
            raise ValueError("Unsorted, empty or repeated rows")
        if not np.array_equal(np.sort(np.r_[s.fit,s.stop]),s.train):
            raise ValueError("Early stopping split inconsistent")
        for left,right in ((s.train,s.eval),(s.fit,s.stop)):
            if cut.name.startswith("G"):
                if np.intersect1d(ids[left],ids[right]).size:
                    raise ValueError("Student overlap")
            elif days[left].max() >= days[right].min():
                raise ValueError("Time boundary leakage")
        if s.inner:
            subs = np.concatenate([part.eval for part in s.inner])
            if (np.unique(subs).size != len(subs)
                    or not np.isin(subs,s.train).all()
                    or any(not np.isin(part.train,s.train).all() for part in s.inner)):
                raise ValueError("Contaminated calibration set")
            if cut.name.startswith("G") and not np.array_equal(s.train,np.sort(subs)):
                raise ValueError("Incomplete group cross-fit")
            if cut.name.startswith("T") and not np.array_equal(
                    s.train[days[s.train] >= days[subs].min()], np.sort(subs)):
                raise ValueError("Non-contiguous time cross-fit")
    return cut


def design(frame):
    cuts = schedule(frame)
    for j,outer in enumerate(cuts, 1):
        # Keep V5 group folds, effective seeds and validation dates exactly.
        outer.inner = tuple(_split(part.name,frame.pid.to_numpy(),part.train,part.eval,
                                   10*(42+j)+k)
                            for k,part in enumerate(outer.inner,1))
    for outer in schedule(frame,"time"):
        cuts.append(_time(frame.day.to_numpy(),outer.name,outer.train,outer.eval))
    return [validate(frame,s) for s in cuts]
