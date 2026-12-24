"""Freeze development-only weights after checking all selection and replay outputs."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import numpy as np
import torch

from ..cohort import cohort
from ..evaluate import align
from ..fit import recalibrate, SEEDS, MAX_EPOCHS
from ..source import canonical
from .diagnose import selection
from .forecast import MODELS, load_model, probabilities
from .run import history, read_fit, SUMMARY
from .train import _one_seed, calibration, training_inputs

FOLDS=tuple('G'+str(i) for i in range(1,6))


def frozen_epochs(trace):
    result=[]
    for seed in SEEDS:
        runs=[r for r in trace if r['seed']==seed and r['split'] in FOLDS]
        if sorted(r['split'] for r in runs)!=list(FOLDS):
            raise ValueError('Expected one outer run per seed and fold')
        epochs=[r['best'] for r in runs]
        if not all(1<=v<=MAX_EPOCHS for v in epochs):
            raise ValueError('Unexpected epoch')
        result.append(int(np.median(epochs)))
    return result


def train_selected(spec,c,h):
    runs=[read_fit('main',fold,spec) for fold in FOLDS]
    epochs=frozen_epochs([item for run in runs for item in run['meta']['trace']])
    rows=np.arange(len(c.frame))
    oof=align(runs,rows)['raw']
    y=c.frame.low.to_numpy()
    calibrator=calibration(oof,y,c.frame.pid.to_numpy())
    x,extra,preprocessor=training_inputs(spec,c,h,rows)
    target=torch.tensor(y,dtype=torch.float32)
    states,check=[],[]
    for seed,n in zip(SEEDS,epochs,strict=True):
        net,_,_=_one_seed(seed,x,target,rows,n,**extra)
        states.append({k:v.tolist() for k,v in net.state_dict().items()})
        # These values are used only for an exact serialization round trip.
        with torch.inference_mode():
            logits=net(x)
            if extra['offset'] is not None:
                logits+=extra['offset']
            check.append(logits.sigmoid().numpy())
    raw=np.mean(check,axis=0,dtype=float)
    artifact=dict(spec=asdict(spec),seeds=list(SEEDS),epochs=epochs,
                  preprocess=preprocessor,calibration=calibrator,states=states)
    return artifact,(raw,recalibrate(raw,calibrator))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    choices,threshold=selection()
    decision=json.loads((SUMMARY/'selection.json').read_bytes())
    checked=json.loads((SUMMARY/'verification.json').read_bytes())
    if (checked['sha256']!=decision['sha256'] or checked['selection']['choices']!=decision['choices']
        or checked['selection']['threshold']!=threshold or checked['main']['max_abs']!=0):
        raise ValueError('Repeat the offline checks before refitting')
    c,h=cohort(),history('main')
    manifest=dict(version=1,training_sha256=decision['sha256'],population='development only',
                  people=int(c.frame.pid.nunique()),pairs=len(c.frame),target='evening Q4 <= 2',
                  calibration='logistic fit on raw group-OOF predictions, one per row, equal person weight',
                  epochs='median outer group best epoch by seed',threshold=threshold,
                  assumed_cost=decision['cost'],threshold_purpose=decision['threshold_purpose'],
                  default='light',optional='full',models={})
    checks={}
    MODELS.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as tmp:
        directory=Path(tmp)
        for key,spec in choices.items():
            artifact,checks[key]=train_selected(spec,c,h)
            payload=json.dumps(artifact,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
            (directory/(key+'.json')).write_bytes(payload)
            manifest['models'][key]=dict(name=spec.name,sha256=hashlib.sha256(payload).hexdigest(),
                                         epochs=artifact['epochs'],seeds=list(SEEDS),
                                         columns=len(artifact['preprocess']['scaler']['columns']))
        (directory/'manifest.json').write_bytes(canonical(manifest))
        for key in checks:
            obj,_,_=load_model(key,directory)
            for expected,actual in zip(checks[key],probabilities(obj,c.f,h),strict=True):
                np.testing.assert_array_equal(expected,actual)
        for key in [*choices,'manifest']:
            (directory/(key+'.json')).replace(MODELS/(key+'.json'))
    print('Saved development-only models, exact probability round trips',manifest['models'])


if __name__=='__main__':
    main()
