"""Run and replay the fixed development grid, separately from the V5.1 cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch

from ..cohort import cohort, POLICIES
from ..fit import recalibrate, SEEDS, MAX_EPOCHS
from ..network import DiaryMLP
from ..run import read_prediction, signature
from ..source import canonical, ROOT, verify_dev
from .inputs import calendar, design_matrix, GROUPS, WINDOWS
from .train import Spec, fit

PRIVATE = ROOT/'results/private/refine'
SUMMARY = ROOT/'results/refine'
NEURAL = ('plain','direct','residual')


def grid():
    configs = []
    for group in GROUPS:
        for weighting in ('day','person'):
            configs.append(Spec('plain',group,0,weighting))
            for window in WINDOWS:
                configs.extend(Spec(family,group,window,weighting) for family in ('direct','residual'))
        for w in WINDOWS:
            configs.extend(Spec(family,group,w) for family in ('lr','tree'))
    for w in WINDOWS:
        configs.extend(Spec(family,'Q1',w) for family in ('recent','prior'))
    return configs


def training_signature():
    sig = signature()
    for basename in ('__init__.py','inputs.py','train.py','run.py','protocol.json'):
        path = Path(__file__).with_name(basename)
        sig['sha256'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    sig['specs']=[asdict(s) for s in grid()]
    return canonical(sig)


def check_signature(*, initialize=False):
    verify_dev()
    path = PRIVATE/'signature.json'
    current = training_signature()
    if not path.exists() and initialize:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(current)
    if not path.is_file() or current!=path.read_bytes():
        raise RuntimeError('Mismatched experiment cache, inputs, code, or runtime.')
    return hashlib.sha256(current).hexdigest()


def location(policy,fold,spec):
    return PRIVATE/'runs'/policy/f'{fold}_{spec.name}.npz'


@lru_cache(maxsize=4)
def history(policy):
    c=cohort(policy)
    return calendar(c.days,c.frame)


def save_fit(spec,c,hist,cut,dest,*,seeds=SEEDS,cap=MAX_EPOCHS):
    result = fit(spec,c,hist,cut,seeds=seeds,cap=cap)
    dest.parent.mkdir(parents=True,exist_ok=True)
    common = dict(fold=cut.name, spec=result['spec'],calibration=result['calibration'])
    if result['state'] is not None:
        tmp=dest.with_suffix('.pt.tmp')
        torch.save(dict(**common,**result['state'],seeds=list(seeds),purpose='development-fold'),tmp)
        tmp.replace(dest.with_suffix('.pt'))
    meta=dict(**common,trace=result['trace'])
    tmp=dest.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,idx=cut.eval,raw=result['raw'],cal=result['cal'],
                            meta=json.dumps(meta,allow_nan=False))
    tmp.replace(dest)


def replay(ckpt,f,hist,idx):
    torch.set_num_threads(1)
    obj=torch.load(ckpt, map_location='cpu',weights_only=True)
    spec=Spec(**obj['spec'])
    if obj['purpose']!='development-fold' or spec not in grid() or spec.family not in NEURAL:
        raise ValueError('Not a registered development neural replay')
    x, offset, _ = design_matrix(f.tables[spec.group],hist.get(spec.window),spec.window,
                                  state=obj['preprocess'])
    net=DiaryMLP(x.shape[1]).eval()
    data=torch.from_numpy(x[idx])
    out=[]
    with torch.inference_mode():
        for state in obj['states']:
            net.load_state_dict(state)
            scores = net(data)
            if spec.family=='residual':
                scores += torch.from_numpy(offset[idx])
            out.append(scores.sigmoid().numpy())
    p=np.mean(out,axis=0,dtype=float)
    return dict(raw=p,cal=recalibrate(p,obj['calibration']))


def read_fit(policy,fold,spec):
    path=location(policy,fold,spec)
    r=read_prediction(path)
    if (r['meta']['fold']!=fold or r['meta']['spec']!=asdict(spec) or
            not np.array_equal(r['idx'],cohort(policy).splits[fold].eval)):
        raise ValueError('Unexpected fold, model, or date alignment')
    return r


def run_one(policy,fold,spec):
    if policy not in POLICIES or spec not in grid():
        raise ValueError('Only registered development jobs are permitted')
    c=cohort(policy)
    save_fit(spec,c,history(policy),c.splits[fold],location(policy,fold,spec))


def execute(jobs,workers):
    check_signature(initialize=True)
    todo=[]
    for policy,fold,spec in jobs:
        if policy not in POLICIES or spec not in grid() or fold not in cohort(policy).splits:
            raise ValueError('Unregistered configuration')
        path=location(policy,fold,spec)
        if path.exists() and (spec.family not in NEURAL or path.with_suffix('.pt').is_file()):
            read_fit(policy,fold,spec)
        else:
            todo.append((policy,fold,spec))
    print('Development jobs pending',len(todo),'of',len(jobs),flush=True)
    if not todo:
        return
    # Start the paired 28-day experiments first. A failed run is safe to resume.
    todo.sort(key=lambda j:(j[2].family not in NEURAL,j[2].window!=28,
                             j[2].group not in ('Q1','F6'),j[2].family!='residual'))
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
        tasks={pool.submit(run_one,*job):job for job in todo}
        try:
            for i,task in enumerate(as_completed(tasks),1):
                task.result()
                if i<3 or i%20==0 or i==len(todo):
                    print(f'{i}/{len(todo)} after {time.monotonic()-start:.1f}s',flush=True)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise


def main_jobs():
    return [('main',fold,s) for s in grid() for fold in cohort().splits]


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=4,choices=range(1,9))
    execute(main_jobs(),cli.parse_args().workers)
