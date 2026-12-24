"""Calendar-day filtering and construction of prediction rows from daily surveys."""
import pandas as pd

QUESTIONS = ['q2', 'q3', 'q4', 'q5', 'q6_5', 'q6_6', 'q6_7', 'q6_8', 'q7', 'q8', 'q9']
CATEGORIES = {'q6_5', 'q6_6', 'q6_7', 'q6_8'}
KEY = ['pid', 'day']


def clean(frame, until=23, drop_all=False):
    """One respondent-day per row. Interpret the clock exactly as stored."""
    x = frame.copy()
    for c in ('start', 'end'):
        x[c] = pd.to_datetime(x[c], format='mixed', errors='coerce')
    x['day'] = x.start.dt.normalize()
    audit = {'rows': len(x)}
    for q in QUESTIONS:
        v = pd.to_numeric(x[q], errors='coerce')
        legal = v.isin(range(1, 7 if q in CATEGORIES else 6))
        audit['invalid_' + q] = int((~legal & x[q].notna()).sum())
        x[q] = v.where(legal).astype('float64')
    x = x.dropna(subset=['q4'])
    audit['valid_q4'] = len(x)
    x = x.loc[(x.end >= x.start) & x.day.eq(x.end.dt.normalize())]
    audit['same_day'] = len(x)
    x = x.loc[x.start.dt.hour.between(17, until - 1)]
    audit['window'] = len(x)
    x = x.sort_values(KEY + ['end', 'start'], kind='stable')
    dup = x.duplicated(KEY, keep=False)
    audit['duplicate_rows'] = int(dup.sum())
    audit['duplicate_days'] = int(x.loc[dup].drop_duplicates(KEY).shape[0])
    # Duplicate equality includes all eleven questions. NaN matches only NaN.
    distinct = x.drop_duplicates(KEY + QUESTIONS, keep='last')
    conflict = distinct.duplicated(KEY, keep=False)
    audit['conflict_days'] = int(distinct.loc[conflict].drop_duplicates(KEY).shape[0])
    result = x.loc[~dup] if drop_all else distinct.loc[~conflict]
    audit['valid_days'] = len(result)
    return result.reset_index(drop=True), audit


FIELDS = {
    'Q1': ['q4'],
    'B3': ['q4', 'q2', 'q6_7'],
    'P5': ['q4', 'q2', 'q6_7', 'q3', 'q5'],
    'S4': ['q4', 'q2', 'q6_7', 'q6_6'],
    'F6': ['q4', 'q2', 'q6_7', 'q3', 'q5', 'q6_6'],
}


def pairs(daily):
    """The output day is D. Question columns come from D-1 only."""
    yesterday = daily[KEY + FIELDS['F6']].copy()
    yesterday['day'] += pd.Timedelta(days=1)
    label = daily[KEY + ['q4']].rename(columns={'q4': 'target'})
    out = yesterday.merge(label, on=KEY, validate='1:1', how='inner')
    out['low'] = out.target.le(2).astype('int64')
    for group, columns in FIELDS.items():
        out[group] = out[columns].notna().all(axis=1)
    return out.sort_values(KEY).reset_index(drop=True)


def development():
    """Verify before parsing. Only an anonymous alias survives this function."""
    from .source import RAW, verify_dev
    frames = []
    for n, entry in enumerate(verify_dev(), 1):
        pid = entry['pid']
        d = pd.read_csv(RAW / f'{pid}.csv', encoding='utf-8-sig', dtype=str, keep_default_na=False)
        if (not d.PID.str.lower().eq(pid).all() or
                [s.split(':')[0].lower() for s in d.columns[4:]] != QUESTIONS):
            raise ValueError(f'Unexpected question order or ID in file {n}')
        d.columns = ['pid', 'response', 'start', 'end', *QUESTIONS]
        d['pid'] = f'D{n:03d}'
        frames.append(d.drop(columns='response').replace('', float('nan')))
    return pd.concat(frames, ignore_index=True)
