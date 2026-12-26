"""Seeded day-level networks and matched reference models for V6."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from ..network import DiaryMLP
from ..fit import BATCH, DECAY, LR, MAX_EPOCHS, PATIENCE, SEEDS, prepare, _logit
from ..metrics import weights
from ..refine.inputs import design_matrix
from ..refine.train import _one_seed


@dataclass(frozen=True)
class Neural:
    family: str
    group: str
    week: bool = False

    @property
    def name(self):
        return f"{self.family}_{self.group}" + ("_week" if self.week else "")


def candidates():
    for group in ("Q1","F6","F6-H"):
        families = ["short","lr","tree"]
        if group != "F6-H":
            families += ["long","single"]
        for week in (False,True):
            for f in families:
                yield Neural(f,group,week)
    yield Neural("long","F9")


def inputs(study, spec, rows):
    x = study.x
    table = x.frames[spec.group]
    if spec.week:
        table = pd.concat((table, x.weekday),axis=1)
    base = x.prior
    rate = study.y[rows].mean()
    if spec.family in ("single","rank"):
        # The network sees coverage, never the prior logit as an input feature.
        z, scaler = prepare(table.assign(prior_coverage=base.count/28),rows)
        offset = _logit(base.probability(rate)).astype("float32")
        meta = dict(rate=float(rate),window=28,scaler=scaler)
    else:
        window = 0 if spec.family == "short" else 28
        z,offset,meta = design_matrix(table,base,window,rate=rate,train=rows)
    return torch.from_numpy(z), torch.from_numpy(offset), meta


def reference(study,cut,spec):
    x, _, _ = inputs(study,spec,cut.train)
    x = x.numpy()
    if spec.family == "lr":
        model = LogisticRegression(C=1.0,max_iter=500,solver="lbfgs")
    elif spec.family == "tree":
        model = HistGradientBoostingClassifier(
            learning_rate=.06,max_iter=80,max_leaf_nodes=9,min_samples_leaf=50,
            l2_regularization=2.,early_stopping=False,random_state=42)
    else:
        raise ValueError(spec.family)
    model.fit(x[cut.train],study.y[cut.train])
    return model.predict_proba(x[cut.eval])[:,1]


def opponents(ids,y):
    """For each labelled training row, the offsets into the opposite-class pool."""
    codes = pd.factorize(ids)[0]
    key = 2*codes + y.astype(int)
    counts = np.bincount(key, minlength=2*(codes.max()+1))
    starts = np.cumsum(counts) - counts
    other = key ^ 1
    return np.argsort(key,kind="stable"), starts[other], counts[other]


def adaptive(seed,x,offset,y,ids,rows,epochs,*,stop=None,rank=False):
    """Learn the strength of the fixed personal offset, constrained to be nonnegative."""
    torch.manual_seed(seed)
    model = DiaryMLP(x.shape[1])
    alpha = nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([dict(params=model.parameters()),dict(params=[alpha],weight_decay=0.)],
                            lr=LR, weight_decay=DECAY)
    gen = torch.Generator().manual_seed(seed)
    features, base, labels = x[rows],offset[rows],y[rows]
    best, selected, curve = float("inf"), 0, []
    if rank:
        rng = np.random.default_rng(seed+700)
        order, starts, sizes = opponents(ids[rows],labels.numpy())
        eligible = torch.from_numpy(sizes > 0)
    for epoch in range(1,epochs+1):
        model.train()
        if rank:
            # Sample one opposite-class date per eligible row of the same person.
            paired = torch.from_numpy(order[(starts + (rng.random(len(rows))*sizes).astype(int))
                                            .clip(0,len(rows)-1)])
        for j in torch.randperm(len(rows),generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            scores = model(features[j])+alpha*base[j]
            loss = F.binary_cross_entropy_with_logits(scores,labels[j])
            if rank:
                mask = eligible[j]
                if mask.any():
                    other = paired[j[mask]]
                    diff = scores[mask] - model(features[other])-alpha*base[other]
                    loss = loss + .10*F.softplus((1-2*labels[j][mask])*diff).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                alpha.clamp_(min=0.)
        if stop is not None:
            model.eval()
            where, w = stop
            with torch.inference_mode():
                e = (model(x[where])+alpha*offset[where]).sigmoid() - y[where]
                brier = (e.square() @ w).item()
            if not np.isfinite(brier):
                raise ValueError("Nonfinite early-stop error")
            curve.append(brier)
            if brier < best:
                best, selected = brier, epoch
            elif epoch-selected >= PATIENCE:
                break
    return model.eval(), selected, curve, float(alpha.detach())


def fit_net(study,spec,rows,seed,x,offset,y,epochs,stop=None):
    if spec.family in ("single","rank"):
        return adaptive(seed,x,offset,y,study.ids,rows,epochs,stop=stop,rank=spec.family=="rank")
    if spec.family not in ("short","long"):
        raise ValueError("Unregistered neural learner")
    net, best, curve = _one_seed(seed,x,y,rows,epochs,stop=stop,
                                 offset=offset if spec.family=="long" else None)
    return net,best,curve,float(spec.family=="long")


def neural(study,cut,spec,*,seeds=SEEDS,cap=MAX_EPOCHS):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    y = torch.tensor(study.y, dtype=torch.float32)
    xe,oe,_ = inputs(study,spec,cut.fit)
    xf,of,_ = inputs(study,spec,cut.train)
    stop = (cut.stop, torch.tensor(weights(study.ids[cut.stop]),dtype=torch.float32))
    predictions, log = [], []
    for seed in seeds:
        _,best,curve,_ = fit_net(study,spec,cut.fit,seed,xe,oe,y,cap,stop)
        model,_,_,alpha = fit_net(study,spec,cut.train,seed,xf,of,y,best)
        with torch.inference_mode():
            z = model(xf[cut.eval]) + alpha * of[cut.eval]
            predictions.append(z.sigmoid().numpy())
        log.append(dict(seed=seed,best=best,tried=len(curve),alpha=alpha,stop_brier=curve[best-1]))
    return np.mean(predictions,axis=0,dtype=float),log
