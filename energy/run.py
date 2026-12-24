"""Fit reproducible, development-only jobs. No held-out evaluation path."""
from pathlib import Path
import json
import time

import numpy as np
from .fit import fit_fold, SEEDS, MAX_EPOCHS


def run_job(frame, features, cut, family, variant, path, checkpoint=None,
            seeds=SEEDS, cap=MAX_EPOCHS):
    path = Path(path)
    start = time.perf_counter()
    fitted = fit_fold(family, variant, frame, features, cut, seeds=seeds,
                      cap=cap, keep=checkpoint is not None)
    common = dict(family=family, variant=variant, fold=cut.name,
                  calibration=fitted['calibration'])
    if checkpoint is not None:
        import torch
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(exist_ok=True, parents=True)
        tmp = checkpoint.with_suffix('.pt.tmp')
        torch.save({**common, **fitted['snapshot'], 'seeds': list(seeds),
                    'purpose':'development-fold-replay-only'}, tmp)
        tmp.replace(checkpoint)
    meta = dict(**common, trace=fitted['trace'], seconds=time.perf_counter()-start)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, idx=cut.eval, raw=fitted['raw'], cal=fitted['cal'],
                            meta=json.dumps(meta, allow_nan=False))
    tmp.replace(path)


def read_prediction(path):
    with np.load(path, allow_pickle=False) as result:
        pred = {k:result[k] for k in ('idx','raw','cal')}
        pred['meta'] = json.loads(result['meta'].item())
    for kind in ('raw','cal'):
        p = pred[kind]
        if p.shape != pred['idx'].shape or not ((0 <= p) & (p <= 1)).all():
            raise ValueError(f'Invalid probability in {path}')
    return pred


VARIANTS = ('Q1','B3','P5','S4','F6','B3-H','F6-H')


def jobs():
    from .cohort import POLICIES
    result = []
    for policy in POLICIES:
        variants = VARIANTS if policy == 'main' else ('B3','F6')
        folds = ['G1','G2','G3','G4','G5']
        if policy == 'main':
            folds += ['T1','T2','T3']
        models = [('rule', g) for g in ('constant', 'yesterday', 'smooth7')]
        models += [(a,g) for a in ('lr','tree','mlp') for g in variants]
        if policy == 'main':
            models += [('gru','F6-H')]
        result.extend((policy,cut,model,g) for cut in folds for model,g in models)
    return result


def paths(job):
    from .source import ROOT
    p, fold, family, variant = job
    stem = f'{fold}_{family}_{variant}'
    dst = ROOT / 'results/private/runs' / p / f'{stem}.npz'
    keep = family in ('mlp','gru') and p=='main' and fold.startswith('G')
    return dst, ROOT / 'results/checkpoints' / f'{stem}.pt' if keep else None


def signature():
    from .source import ROOT
    import hashlib
    import platform, torch, pandas, sklearn, scipy
    files = ['data/manifest/split.json','data/manifest/files.json', 'docs/实验约定.md',
             *[f'energy/{s}.py' for s in ('__init__','source','diary','features','design',
                                         'cohort','network','fit','metrics','run')]]
    return {'runtime': {'python':platform.python_version(), 'torch':torch.__version__,
                        'numpy': np.__version__, 'sklearn':sklearn.__version__,
                        'pandas':pandas.__version__, 'scipy':scipy.__version__},
            'sha256': {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}}


def run_one(job):
    from .cohort import cohort
    if job not in jobs():
        raise ValueError('Only registered development jobs are supported.')
    p, fold, family, variant = job
    dest, ckpt = paths(job)
    data = cohort(p)
    run_job(data.frame, data.f, data.splits[fold], family, variant, dest, ckpt)
    return job


def execute(workers=3):
    from .source import ROOT, canonical, verify_dev
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    import os
    verify_dev()
    sig = ROOT/'results/private/signature.json'
    sig.parent.mkdir(parents=True,exist_ok=True)
    new = canonical(signature())
    if sig.exists() and sig.read_bytes() != new:
        raise RuntimeError('Code, data or environment changed. Archive the previous results directory first.')
    sig.write_bytes(new)
    todo = []
    for job in jobs():
        path, ckpt = paths(job)
        if path.exists() and (not ckpt or ckpt.is_file()):
            read_prediction(path)
        else:
            todo.append(job)
    print(f'PID={os.getpid()}, {len(todo)} pending of {len(jobs())} development jobs', flush=True)
    if not todo:
        return
    start = time.monotonic()
    # Put long jobs early. All random states belong to a fit, never to job order.
    todo.sort(key=lambda j: (j[0]!='main', j[1].startswith('T'), j[2]!='gru', j[2]!='mlp'))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        results = [pool.submit(run_one, j) for j in todo]
        try:
            for n, task in enumerate(as_completed(results), 1):
                job = task.result()
                if n <= 6 or n%10 == 0 or n == len(todo):
                    print(f'{n}/{len(todo)} {time.monotonic()-start:.1f}s', *job, flush=True)
        except BaseException:
            for future in results:
                future.cancel()
            raise


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int, default=3, choices=range(1, 9))
    execute(parser.parse_args().workers)
