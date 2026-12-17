"""Fail-fast checks for scientific runs; no replacement of NaN/Inf by zeros."""
from pathlib import Path
import time
import torch


def fail(model, message, batch=None):
    folder = Path(__file__).resolve().parents[1] / 'runs' / 'failures'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'failure_{time.time_ns()}.pt'
    batch = batch if batch is not None else getattr(model, '_audit_batch', None)
    payload = {'message': message, 'model_state': {k:v.detach().cpu() for k,v in model.state_dict().items()}}
    if batch is not None:
        payload['batch'] = batch.clone().cpu()
    torch.save(payload, path)
    raise RuntimeError(f'{message}; failure snapshot: {path}')


def finite(value, name, model=None, batch=None):
    if not torch.is_tensor(value) or not torch.isfinite(value).all():
        if model is not None:
            fail(model, f'Non-finite or missing {name}', batch)
        raise FloatingPointError(f'Non-finite or missing {name}')
    return value


def complete_graph_ids(loader):
    """Read the complete fixed dataset, never shuffle/drop_last iterator batches."""
    ids = []
    for graph in loader.dataset:
        value = getattr(graph, 'graph_id', None)
        if value is None:
            raise ValueError('Missing graph_id in training dataset; refusing descriptor fallback')
        value = torch.as_tensor(value).reshape(-1)
        if value.numel() != 1 or not torch.isfinite(value).all() or value.item() != int(value.item()):
            raise ValueError('Each graph must have one finite integer graph_id')
        ids.append(int(value.item()))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Empty or duplicate training graph IDs')
    return ids
