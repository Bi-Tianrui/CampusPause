"""Run the pre-specified nested V6 base predictions in a private output tree."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

from ..source import ROOT, canonical
from .acquire import atomic
from .data import dev_diary
from .folds import design, walk
from .learn import Neural, neural, candidates, reference


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(home):
    files = ["source.py","diary.py","features.py","fit.py","design.py","network.py","metrics.py",
             "refine/train.py","refine/inputs.py","refine/protocol.json",
             "v6/protocol.json","v6/train.py","v6/learn.py","v6/data.py","v6/folds.py","v6/acquire.py"]
    return dict(version=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
                             pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__),
                code={f:digest(ROOT/"energy"/f) for f in files},
                data={f:digest(home/"data/manifest"/f) for f in ("split.json","files.json")})


def lock(home):
    folder = home/"v6/private"
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    release = folder/"signature.json"
    obj = canonical(signature(home))
    if not release.exists():
        atomic(release,obj)
    if release.read_bytes() != obj:
        raise ValueError("Changed inputs or runtime. Do not mix prediction caches.")
    return digest(release)


def save_bank(path,idx,p,log,version):
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,idx=idx,signature=version,trace=json.dumps(log,allow_nan=False),**p)
    tmp.replace(path)


def read_bank(path,idx,version):
    with np.load(path,allow_pickle=False) as b:
        if not np.array_equal(idx,b["idx"]) or version != str(b["signature"]):
            raise ValueError("Mismatched fold or signature")
        scores = {k:b[k] for k in b.files if k not in ("idx","signature","trace")}
        for p in scores.values():
            if p.shape != idx.shape or not ((0<=p)&(p<=1)).all():
                raise ValueError("Invalid prediction")
        return scores, json.loads(str(b["trace"]))


@lru_cache(maxsize=1)
def study_and_splits(home):
    study = dev_diary(home)
    return study,{s.name:s for c in design(study.rows) for s in walk(c)}


def path_for(home,name,rank):
    return home/"v6/private"/(name+(".rank" if rank else "")+".npz")


def compute(home,name,version,rank):
    torch.set_num_threads(1)
    study, all_splits = study_and_splits(home)
    cut = all_splits[name]
    path = path_for(home,name,rank)
    if not path.exists():
        p, trace = {}, {}
        if not rank:
            rate = study.y[cut.train].mean()
            p["constant"] = np.full(len(cut.eval), rate)
            p["recent"] = study.x.prior.probability(rate,recent=True)[cut.eval]
        grid = [Neural("rank","F6")] if rank else candidates()
        for spec in grid:
            if spec.family in ("lr","tree"):
                p[spec.name] = reference(study,cut,spec)
            else:
                p[spec.name],trace[spec.name] = neural(study,cut,spec)
        save_bank(path,cut.eval,p,trace,version)
    vals,_ = read_bank(path,cut.eval,version)
    expected = {"rank_F6"} if rank else {n.name for n in candidates()}|{"constant","recent"}
    if set(vals) != expected:
        raise ValueError("Incomplete fold")
    return name, digest(path)


def execute(home,workers,rank_parents=None):
    if not 1 <= workers <= 6:
        raise ValueError("Use 1-6 workers")
    version = lock(home)
    _, parts = study_and_splits(home)
    rank = rank_parents is not None
    keys = [k for k in parts if not rank or k.split(".")[0] in rank_parents]
    if not keys:
        return
    keys.sort(key=lambda k: (-k.count("."),-len(parts[k].train),k))
    started = time.monotonic()
    hashes = {}
    print("rank experiment" if rank else "base experiment",version,len(keys),"jobs",flush=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        tasks = [pool.submit(compute,home,k,version,rank) for k in keys]
        try:
            for n, item in enumerate(as_completed(tasks),1):
                label, sha = item.result()
                hashes[label] = sha
                if n<3 or n%5==0 or n==len(keys):
                    print(f"{n}/{len(keys)}  {time.monotonic()-started:.2f}s",flush=True)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    if lock(home) != version:
        raise ValueError("Unexpected training signature")
    atomic(home/"v6/private"/("rank.json" if rank else "base.json"),canonical(hashes))


if __name__=="__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home",required=True,type=Path)
    cli.add_argument("--workers",type=int,default=4)
    opts = cli.parse_args()
    execute(opts.home,opts.workers)
