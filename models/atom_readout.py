"""Text-conditioned atom readout for the layer prediction heads."""

import torch
from torch import nn
from torch_geometric.utils import to_dense_batch


def unit(x):
    return x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def predict_with_direction(head, x):
    """Return the prediction and the input Jacobian for the same dropout mask."""
    if isinstance(head, nn.Linear):
        return head(x), head.weight.unsqueeze(0)
    if not (isinstance(head, nn.Sequential) and len(head) == 4
            and isinstance(head[0], nn.Linear) and isinstance(head[1], nn.ReLU)
            and isinstance(head[2], nn.Dropout) and isinstance(head[3], nn.Linear)):
        raise TypeError("Atom readout requires a linear head or Linear/ReLU/Dropout/Linear")
    pre = head[0](x)
    post = head[2](head[1](pre))
    positive = pre > 0
    divisor = torch.where(positive, pre, torch.ones_like(pre))
    multiplier = torch.where(positive, post / divisor, torch.zeros_like(pre)).detach()
    weights = torch.einsum("th,bh,hd->btd", head[3].weight, multiplier, head[0].weight)
    return head[3](post), weights


def atom_readout(head, x, text_key, nodes, batch, atom_scale):
    """Use the last text-to-graph key and the projected atoms of this layer."""
    output, weights = predict_with_direction(head, x)
    tokens, mask = to_dense_batch(nodes, batch)
    count = mask.sum(1, keepdim=True).unsqueeze(-1)
    mean = (tokens * mask.unsqueeze(-1)).sum(1, keepdim=True) / count
    centered = torch.where(mask.unsqueeze(-1), tokens - mean, torch.zeros_like(tokens))
    constant = ((tokens == tokens[:, :1]).all(-1) | ~mask).all(-1)
    centered = torch.where(constant[:, None, None], torch.zeros_like(centered), centered)
    keys, text_query = unit(centered), unit(text_key)
    scale = atom_scale * torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-6).unsqueeze(1)

    # Limit the attention tensor size for sparse multitask datasets.
    chunks = []
    for weight in weights.split(32, dim=1):
        query = unit(text_query + unit(weight))
        score = torch.einsum("btd,bnd->btn", query, keys) / 0.2
        attention = torch.softmax(score.masked_fill(~mask[:, None, :], -torch.inf), -1)
        response = torch.einsum("btn,bnd->btd", attention, centered)
        norm = torch.sqrt(response.square().mean(-1, keepdim=True) + 1e-6 + (scale / 4).square())
        delta = scale * response / norm
        delta = torch.where(constant[:, None, None], torch.zeros_like(delta), delta)
        chunks.append((delta * weight).sum(-1))
    return output + torch.cat(chunks, dim=1)
