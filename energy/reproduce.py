"""Optional independent clean-directory rerun, no downloads or cached fits."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from .source import ROOT, verify_dev, canonical
from .run import jobs, paths, read_prediction, signature


def difference(a, b):
    meta = [{k:v for k,v in r['meta'].items() if k!='seconds'} for r in (a,b)]
    if not np.array_equal(a['idx'],b['idx']) or meta[0]!=meta[1]:
        raise ValueError('Recreated fold or training trace differs.')
    return float(max(np.abs(a[v]-b[v]).max() for v in ('raw','cal')))


def rerun(workers):
    receipts = verify_dev()
    sig = ROOT/'results/private/signature.json'
    if sig.read_bytes()!=canonical(signature()):
        raise RuntimeError('Reproduce with the same training version and environment.')
    files = [*ROOT.glob('energy/*.py'), *ROOT.glob('data/manifest/*'),
             ROOT/'docs/实验约定.md']
    for receipt in receipts:
        p = ROOT/'data/raw/dev'/receipt['pid']
        files.append(p.with_suffix('.csv'))
        if receipt['lfs']:
            files.append(p.with_suffix('.lfs'))
    with tempfile.TemporaryDirectory(prefix='recheck-',dir=ROOT/'results/private') as temp:
        scratch = Path(temp)
        for path in files:
            dest = scratch/path.relative_to(ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
        for command in [('energy.audit',),('energy.run','--workers',str(workers)),('energy.report',)]:
            subprocess.run([sys.executable,'-m',*command],cwd=scratch,check=True)
        diffs = []
        n = 0
        for job in jobs():
            original = paths(job)[0]
            a = read_prediction(original)
            b = read_prediction(scratch/original.relative_to(ROOT))
            diffs.append(difference(a,b))
            n+=len(a['idx'])
        matches = {}
        for section in ['audit','metrics']:
            for path in sorted((scratch/'results'/section).iterdir()):
                if path.name=='calibrators.csv':
                    continue  # the only table including wall-clock seconds
                local = path.relative_to(scratch)
                if path.read_bytes()!=(ROOT/local).read_bytes():
                    raise ValueError(f'Recreated table differs at {local}')
                matches[str(local)] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = dict(verified_jobs=len(diffs), rows=n, probability_values=2*n,
               max_absolute_delta=max(diffs), exact_jobs=diffs.count(0.0),
               method='same machine and interpreter, temporary directory, no prior outputs',
               role='development only', signature_digest=hashlib.sha256(sig.read_bytes()).hexdigest(),
               matching_table_digests=matches)
    (ROOT/'results/reproduction.json').write_bytes(canonical(out))
    print('Clean rerun:', len(diffs),'jobs;', 2*n, 'probabilities; max abs change', max(diffs))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=3,choices=range(1,9))
    rerun(cli.parse_args().workers)
