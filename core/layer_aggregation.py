"""Shared learnable aggregation for single-task and multitask predictions."""
import torch


def aggregate_layer_logits(logits, aggregation_logits):
    if not logits:
        raise ValueError('Cannot aggregate an empty layer list')
    weights = torch.softmax(aggregation_logits[:len(logits)], dim=0)
    return (torch.stack(logits, dim=0) * weights.reshape(-1, *([1] * logits[0].dim()))).sum(dim=0)
