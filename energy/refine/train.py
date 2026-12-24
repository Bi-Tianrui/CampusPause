"""Fold-local training of a diary network, with optional prior and student weights."""
from dataclasses import asdict, dataclass
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from ..fit import BATCH, DECAY, LR, MAX_EPOCHS, PATIENCE, SEEDS, recalibrate
from ..metrics import weights
from ..network import init
from .inputs import design_matrix, loss_weights


@dataclass(frozen=True)
class Spec:
    family: str
    group: str
    window: int
    weighting: str = 'day'

    @property
    def name(self):
        return f'{self.family}_{self.group}_{self.window}_{self.weighting}'


def _fit_data(spec, c, hist, rows):
    y = c.frame.low.to_numpy()
    rate = y[rows].mean()
    x, offset, state = design_matrix(c.f.tables[spec.group], hist.get(spec.window),
                                      spec.window, rate=rate, train=rows)
    return x, offset, state


def _one_seed(seed, x, y, rows, epochs, *, stop=None, offset=None, weight=None):
    model, optimizer, generator = init(x.shape[1], False, seed, LR, DECAY)
    inputs, labels = x[rows], y[rows]
    base = offset[rows] if offset is not None else None
    best, selected, curve = float('inf'), 0, []
    for epoch in range(1,epochs+1):
        model.train()
        for j in torch.randperm(len(rows), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            score = model(inputs[j])
            if base is not None:
                score = score + base[j]
            # Mean over rows, not a within-batch normalization by the weight sum.
            loss = binary_cross_entropy_with_logits(score, labels[j],
                                                    weight=None if weight is None else weight[j])
            loss.backward()
            optimizer.step()
        if stop is not None:
            model.eval()
            idx, stop_weight = stop
            with torch.inference_mode():
                val = model(x[idx])
                if offset is not None:
                    val += offset[idx]
                error = val.sigmoid()-y[idx]
                score = (error.square() @ stop_weight).item()
            if not np.isfinite(score):
                raise ValueError('Nonfinite stopping loss')
            curve.append(score)
            if score < best:
                best, selected = score, epoch
            elif epoch-selected >= PATIENCE:
                break
    return model.eval(), selected, curve


def training_inputs(spec,c,hist,rows):
    x, offset, state = _fit_data(spec,c,hist,rows)
    w = None
    if spec.weighting != 'day':
        w = torch.tensor(loss_weights(c.frame.pid.to_numpy()[rows],spec.weighting),dtype=torch.float32)
    base = torch.from_numpy(offset) if spec.family=='residual' else None
    return torch.from_numpy(x), dict(offset=base,weight=w), state


def _predict(spec,c,hist,cut,seeds,cap):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if spec.family in ('prior','recent'):
        rate = c.frame.low.to_numpy()[cut.train].mean()
        p = hist[spec.window].probability(rate,recent=spec.family=='recent')
        return p[cut.eval], [], None
    if spec.family in ('lr','tree'):
        from sklearn.ensemble import HistGradientBoostingClassifier
        x, _, _ = _fit_data(spec,c,hist,cut.train)
        if spec.family == 'lr':
            m = LogisticRegression(C=1.,max_iter=500,solver='lbfgs')
        else:
            m = HistGradientBoostingClassifier(
                learning_rate=.06, max_iter=80, max_leaf_nodes=9, min_samples_leaf=50,
                l2_regularization=2.,early_stopping=False,random_state=42)
        m.fit(x[cut.train],c.frame.low.to_numpy()[cut.train])
        return m.predict_proba(x[cut.eval])[:,1], [], None
    if spec.family not in ('plain','direct','residual'):
        raise ValueError(spec.family)
    ids = c.frame.pid.to_numpy()
    y = torch.tensor(c.frame.low.to_numpy(),dtype=torch.float32)
    x, final, state = training_inputs(spec,c,hist,cut.train)
    tune, early, _ = training_inputs(spec,c,hist,cut.fit)
    stop = cut.stop, torch.tensor(weights(ids[cut.stop]),dtype=torch.float32)
    predictions, trace, nets = [], [], []
    for seed in seeds:
        _, best, curve = _one_seed(seed,tune,y,cut.fit,cap,stop=stop,**early)
        net, _, _ = _one_seed(seed,x,y,cut.train,best,**final)
        with torch.inference_mode():
            scores = net(x[cut.eval])
            if final['offset'] is not None:
                scores += final['offset'][cut.eval]
            predictions.append(scores.sigmoid().numpy())
        trace.append(dict(split=cut.name,seed=seed,best=best,tried=len(curve),curve=curve))
        nets.append(net.state_dict())
    return np.mean(predictions,axis=0,dtype=float), trace, dict(preprocess=state,states=nets)


def calibration(p,y,ids):
    scores = logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1)
    m = LogisticRegression(C=1.,solver='lbfgs',tol=1e-9)
    m.fit(scores,y,sample_weight=weights(ids)*len(ids))
    return dict(a=float(m.coef_[0,0]),b=float(m.intercept_[0]))


def fit(spec, c, hist, cut, *, seeds=SEEDS, cap=MAX_EPOCHS):
    from ..verify import check_roles
    check_roles(c.frame,cut)
    raw, trace, state = _predict(spec,c,hist,cut,seeds,cap)
    inner = np.full(len(c.frame),np.nan)
    for sub in cut.inner:
        p, log, _ = _predict(spec,c,hist,sub,seeds,cap)
        inner[sub.eval]=p
        trace.extend(log)
    if np.isfinite(inner[cut.eval]).any() or not np.isfinite(inner[cut.train]).all():
        raise ValueError('Invalid calibration coverage')
    tr = c.frame.iloc[cut.train]
    cal = calibration(inner[cut.train],tr.low.to_numpy(),tr.pid.to_numpy())
    return dict(raw=raw,cal=recalibrate(raw,cal),calibration=cal,trace=trace,
                state=state, spec=asdict(spec))
