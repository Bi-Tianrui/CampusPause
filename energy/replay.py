"""Verify saved development checkpoints without launching the assistant."""
import torch
import numpy as np
from .fit import prepare, recalibrate
from .network import DiaryMLP, DiaryGRU


def replay(checkpoint, features, idx):
    torch.set_num_threads(1)
    artifact = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if artifact['purpose'] != 'development-fold-replay-only':
        raise ValueError('Only development checkpoints can be replayed here.')
    if artifact['family'] == 'mlp':
        x, _ = prepare(features.tables[artifact['variant']], state=artifact['preprocess'])
        inputs = [torch.from_numpy(x[idx])]
        net = DiaryMLP(x.shape[1])
    else:
        inputs = [torch.from_numpy(v[idx]) for v in (features.sequence, features.observed, features.last)]
        net = DiaryGRU(inputs[0].shape[-1])
    net.eval()
    predictions = []
    with torch.inference_mode():
        for state in artifact['states']:
            net.load_state_dict(state)
            predictions.append(net(*inputs).sigmoid().numpy())
    raw = np.mean(predictions, axis=0, dtype=float)
    return {'raw':raw, 'cal':recalibrate(raw, artifact['calibration'])}
