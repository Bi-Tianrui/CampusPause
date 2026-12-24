"""Phase 1 outputs. All source files are checked before computing statistics."""
import numpy as np
import pandas as pd
from .diary import KEY, FIELDS, QUESTIONS
from .cohort import cohort, raw, POLICIES
from .source import ROOT, verify_dev, canonical

AUDIT = ROOT/'results/audit'
INTERNAL = ROOT/'results/private'
PROCESSED = ROOT/'data/processed'


def changes(main, other):
    base = main.set_index(KEY)
    extra = other.set_index(KEY)
    gained = extra.index.difference(base.index)
    lost = base.index.difference(extra.index)
    shared = base.index.intersection(extra.index)
    return dict(added=len(gained), removed=len(lost), net=len(gained)-len(lost),
                added_low=int(extra.loc[gained, 'low'].sum()),
                removed_low=int(base.loc[lost, 'low'].sum()), shared=len(shared),
                common_target_changes=int((extra.loc[shared,'low']!=base.loc[shared,'low']).sum()))


def write_csv(table, filename):
    table.to_csv(filename, index=False, encoding='utf-8-sig', float_format='%.12g')


def fold_roles(c):
    """An explicit register of both levels, with aliases rather than raw IDs."""
    for cut in c.splits.values():
        if not cut.name.startswith('G'):
            continue
        for split in [cut, *cut.inner]:
            for role in ('fit','stop','eval'):
                frame = c.frame.iloc[getattr(split, role)]
                for name, n in frame.groupby('pid').size().items():
                    yield dict(fold=split.name, role=role, pid=name, n=n)


def audit(out=AUDIT, private=INTERNAL, processed=PROCESSED):
    for folder in out, private, processed:
        folder.mkdir(parents=True, exist_ok=True)
    receipts = verify_dev()
    x = raw()
    c = cohort()
    p = c.frame
    main = c.all_pairs
    dates = pd.to_datetime(x.start, format='mixed')
    ends = pd.to_datetime(x.end, format='mixed')
    same = ends.ge(dates) & ends.dt.normalize().eq(dates.dt.normalize())
    hours = pd.DataFrame({'start_hour':dates.dt.hour, 'eligible_clock':same.astype(int)})
    hours = hours.groupby('start_hour').agg(raw=('start_hour','size'),
                                            same_day=('eligible_clock','sum'))
    write_csv(hours.reindex(range(24), fill_value=0).reset_index(), out/'start_hours.csv')
    info = dict(n_files=len(receipts), lfs_files=sum(r['lfs'] for r in receipts),
                n_bytes=sum(r['bytes'] for r in receipts), n_raw=len(x),
                start=str(p.day.min().date()), end=str(p.day.max().date()),
                backwards=int((ends < dates).sum()),
                cross_day=int(ends.dt.normalize().ne(dates.dt.normalize()).sum()),
                both_classes=int(p.groupby('pid').low.nunique().eq(2).sum()),
                low_rate_by_day=p.low.mean(), low_rate_by_person=p.groupby('pid').low.mean().mean(),
                per_person=p.groupby('pid').size().describe().to_dict())
    (out/'source_summary.json').write_bytes(canonical(info))

    rows = []
    coverage = []
    for policy,(until, drop) in POLICIES.items():
        b = cohort(policy)
        a = b.audit.copy()
        rows.append(dict(policy=policy, until=until, drop_all=drop,
                         **{k:v for k,v in a.items() if not k.startswith('invalid_')},
                         adjacent=len(b.all_pairs), f6_pairs=len(b.frame),
                         f6_people=b.frame.pid.nunique(), f6_low=b.frame.low.sum(),
                         low_rate=b.frame.low.mean(), **changes(p, b.frame)))
        for group in FIELDS:
            eligible = b.all_pairs[b.all_pairs[group]]
            coverage.append(dict(policy=policy, group=group, denominator=len(b.all_pairs),
                                 people=eligible.pid.nunique(), n=len(eligible),
                                 fraction=len(eligible)/len(b.all_pairs), low=eligible.low.sum()))
    write_csv(pd.DataFrame(rows), out/'cleaning.csv')
    write_csv(pd.DataFrame(coverage), out/'coverage.csv')

    missing = []
    for q in QUESTIONS:
        missing.append(dict(field=q, missing_raw=x[q].isna().sum(),
                            invalid=c.audit['invalid_'+q], missing_clean=c.days[q].isna().sum(),
                            unique_clean=c.days[q].nunique(), min_clean=c.days[q].min(),
                            max_clean=c.days[q].max(),
                            prior_missing=main[q].isna().sum() if q in main else None))
    write_csv(pd.DataFrame(missing), out/'missing.csv')

    # Exploring differences between and within people here never feeds the feature pipeline.
    by_group, corr = [], []
    for q in FIELDS['F6']:
        for code, block in p.groupby(q):
            by_group.append(dict(field=q, level=int(code), people=block.pid.nunique(),
                                 n=len(block), low=block.low.sum(), rate=block.low.mean()))
        if q in {'q6_6','q6_7'}:
            continue  # non-equally spaced categories
        z = p[[q,'target']].astype(float)
        diff = z - z.groupby(p.pid).transform('mean')
        corr.append(dict(field=q, pooled_r=z[q].corr(z.target),
                         within_centered_r=diff[q].corr(diff.target)))
    write_csv(pd.DataFrame(by_group), out/'previous_answers.csv')
    write_csv(pd.DataFrame(corr), out/'exploration.csv')
    hist = c.f.tables['Q1']['q4_n']
    t = p.assign(prior_days=hist)
    dist = t.groupby('prior_days').agg(n=('low','size'), people=('pid','nunique'),
                                       low=('low','sum'), low_rate=('low','mean'))
    write_csv(dist.reset_index(), out/'history_depth.csv')
    missing_next = c.days[KEY+['q4']].copy()
    missing_next.day += pd.Timedelta(days=1)
    follow = missing_next.merge(main[KEY+['low']], how='left', on=KEY, validate='1:1')
    summary = follow.groupby('q4').agg(previous=('low','size'), observed_next=('low','count'))
    summary['fraction_next'] = summary.observed_next/summary.previous
    write_csv(summary.reset_index(),out/'followup.csv')

    write_csv(pd.DataFrame(fold_roles(c)), private/'fold_roles.csv')
    design = []
    for k, split in c.splits.items():
        for role in ('train','fit','stop','eval'):
            b = p.iloc[getattr(split, role)]
            design.append(dict(fold=k, role=role, n=len(b), people=b.pid.nunique(),
                               first=b.day.min().date(), last=b.day.max().date(),
                               low=b.low.sum(), rate=b.low.mean()))
    write_csv(pd.DataFrame(design), out/'folds.csv')
    anon = p[['pid','day','q4','target','low']].copy()
    anon['prior_days'] = hist
    write_csv(anon, processed/'pairs.csv')
    write_csv(c.days[KEY + FIELDS['F6']], processed/'days.csv')
    (out/'feature_columns.json').write_bytes(canonical({k:list(v.columns) for k,v in c.f.tables.items()}))
    np.savez_compressed(processed/'dev_inputs.npz',
                        **{k:v.to_numpy(np.float32) for k,v in c.f.tables.items()},
                        sequence=c.f.sequence, observed=c.f.observed, last=c.f.last)
    print('Verified development files:',len(receipts), 'primary pairs:',len(p))


if __name__ == '__main__':
    audit()
