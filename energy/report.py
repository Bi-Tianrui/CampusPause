"""Summarize the registered development runs, including the full out-of-fold data."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .audit import INTERNAL, write_csv
from .cohort import cohort, POLICIES
from .evaluate import (align, common_days, compare, examples, reliability, slices,
                       threshold_table)
from .metrics import metrics, paired
from .run import jobs, paths, read_prediction, signature
from .source import ROOT, canonical, verify_dev

OUT = ROOT / 'results/metrics'


def score(ids, y, p):
    b = reliability(ids, y, p)
    return dict(**metrics(ids,y,p), ece=((b.predicted-b.observed).abs()*b.mass).sum()), b


def summarize(oof, policy, scheme):
    """Pooled metrics reweight all people from scratch, including for time windows."""
    ids, y, folds = (oof[k].to_numpy() for k in ('pid','low','fold'))
    depth = oof.prior_days.to_numpy()
    context = dict(policy=policy, scheme=scheme)
    tables = defaultdict(list)
    students = []
    main = (policy, scheme)==('main','group')
    models = [key[4:] for key in oof if key.startswith('cal_')]
    predictions = {v:{k:oof[v+'_'+k].to_numpy() for k in models} for v in ['raw','cal']}
    for version, pred in predictions.items():
        contrasts = compare(ids, y, pred, folds)
        tables['contrasts'].append(contrasts.assign(version=version))
    for name in models:
        raw, cal = [predictions[v][name] for v in ('raw','cal')]
        eff = paired(ids, y, raw, cal)
        for version, p in [('raw',raw),('cal',cal)]:
            tag = dict(model=name, version=version)
            row, bins = score(ids,y,p)
            eff['ece_'+version] = row['ece']
            tables['scores'].append(pd.DataFrame([{**tag, **row}]))
            tables['reliability'].append(bins.assign(**tag))
            fold_rows = []
            for f in np.unique(folds):
                ii = folds==f
                m,_ = score(ids[ii],y[ii],p[ii])
                fold_rows.append(dict(fold=f, **tag, **m))
            tables['fold_scores'].append(pd.DataFrame(fold_rows))
        tables['calibration_effect'].append(pd.DataFrame([dict(model=name, **eff)]))
        if main:
            student = oof[['pid','fold','low']].assign(
                err_raw=(raw-y)**2, err_cal=(cal-y)**2, predicted=cal)
            agg=student.groupby(['pid','fold'],sort=True).agg(
                pairs=('low','size'), rate=('low','mean'), mean_p=('predicted','mean'),
                brier_raw=('err_raw','mean'), brier_cal=('err_cal','mean'))
            students.append(agg.reset_index().assign(model=name))
            tables['history_depth'].append(slices(ids,y,cal,depth).assign(model=name))
            tables['thresholds'].append(
                threshold_table(ids,y,cal,predictions['cal']['mlp_B3']).assign(model=name))
    final = {}
    for title, entries in tables.items():
        df = pd.concat(entries, ignore_index=True)
        final[title] = df.assign(**context)[[*context, *df.columns]]
    return final, pd.concat(students,ignore_index=True) if students else None


def assert_identity(job, entry, idx):
    _, fold, family, variant = job
    m = entry['meta']
    if ((m['fold'],m['family'],m['variant']) != (fold,family,variant)
            or not np.array_equal(idx, entry['idx'])):
        raise ValueError(f'Fold predictions do not match registered job {job}')


def collect(policy, scheme):
    prefix = {'group':'G','time':'T'}[scheme]
    c = cohort(policy)
    rows = defaultdict(list)
    stages, params = [], []
    for job in jobs():
        key, fold, family, variant = job
        if key!=policy or not fold.startswith(prefix):
            continue
        row = read_prediction(paths(job)[0])
        name = family+'_'+variant
        assert_identity(job,row,c.splits[fold].eval)
        rows[name].append(row)
        meta = row['meta']
        desc = dict(policy=policy,scheme=scheme,fold=fold,model=name)
        params.append(dict(**desc, **meta['calibration'], seconds=meta['seconds']))
        for trace in meta['trace']:
            stages.append(dict(**desc, **{k:v for k,v in trace.items() if k!='curve'}))
    which = np.full(len(c.frame),'',dtype='<U2')
    for f in c.splits.values():
        if f.name.startswith(prefix):
            if (which[f.eval]!='').any():
                raise ValueError('An outcome was scored in multiple outer folds.')
            which[f.eval]=f.name
    expected = np.flatnonzero(which!='')
    if scheme=='group' and len(expected)!=len(c.frame):
        raise ValueError('Incomplete participant fold coverage.')
    df = c.frame.iloc[expected][['pid','day','q4','target','low']].copy()
    df['prior_days']=c.f.tables['Q1'].q4_n.to_numpy()[expected]
    df['fold']=which[expected]
    for key, values in rows.items():
        for version,p in align(values,expected).items():
            df[version+'_'+key]=p
    return df.reset_index(drop=True), pd.DataFrame(params), pd.DataFrame(stages)


def report():
    verify_dev()
    if (INTERNAL/'signature.json').read_bytes()!=canonical(signature()):
        raise RuntimeError('Mismatched training signature.')
    OUT.mkdir(parents=True,exist_ok=True)
    all_tables = defaultdict(list)
    shared = []
    reference = None
    for policy,scheme in [*( (p,'group') for p in POLICIES ), ('main','time')]:
        df, cal, train = collect(policy, scheme)
        label = policy+'_'+scheme
        print(label, 'pairs', len(df), 'model-fold jobs', len(cal),flush=True)
        df.to_csv(INTERNAL/f'oof_{label}.csv.gz', index=False,
                  compression={'method':'gzip','compresslevel':4,'mtime':0})
        tables, people = summarize(df,policy,scheme)
        for title, table in tables.items():
            all_tables[title].append(table)
        all_tables['fit_history'].append(train)
        all_tables['calibrators'].append(cal)
        if scheme=='group':
            if policy=='main':
                reference=df
                write_csv(people, INTERNAL/'per_student.csv')
                errors = examples(df)
                keys = ['pid','day','fold','prior_days','q4','target','low',
                        'cal_mlp_Q1','cal_mlp_B3','cal_mlp_F6','loss','direction']
                write_csv(errors[keys], INTERNAL/'error_examples.csv')
                write_csv(errors[keys[2:]], OUT/'errors_anonymous.csv')
            shared.append(dict(policy=policy,**common_days(reference,df)))
    write_csv(pd.DataFrame(shared), OUT/'common_days.csv')
    for name, tables in all_tables.items():
        write_csv(pd.concat(tables,ignore_index=True), OUT/f'{name}.csv')
    print('Wrote summaries to', OUT)


if __name__=='__main__':
    report()
