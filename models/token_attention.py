"""Atom-to-token cross-attention control with the original pooled branches."""

import torch
from torch.nn.utils.rnn import pad_sequence


class TokenCache:
    """Unpadded, frozen final-layer SciBERT states in graph-ID order."""

    def __init__(self, folder, digest):
        path = folder / "scibert_tokens.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Prepare the dataset with --with-tokens first.")
        cache = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if cache["membership_sha256"] != digest:
            raise ValueError("SciBERT token cache belongs to a different partition")
        self.states = cache["states"]

    def project(self, graph_ids, sentence, projection):
        states = [self.states[i] for i in graph_ids.reshape(-1).tolist()]
        lengths = torch.tensor([len(row) for row in states], device=sentence.device)
        tokens = pad_sequence(states, batch_first=True).to(sentence.device)
        mask = torch.arange(tokens.size(1), device=sentence.device) < lengths[:, None]
        # A stale cache with the same molecule order can still contain different descriptions.
        pooled = torch.nn.functional.normalize(tokens.sum(1) / lengths[:, None], dim=-1)
        if not torch.allclose(pooled, sentence, atol=2e-5, rtol=0):
            raise ValueError("Token and sentence embeddings do not match")
        return projection(tokens).masked_fill(~mask.unsqueeze(-1), 0), mask


def token_attention(model, layer, graph, text, nodes, node_mask, text_inputs):
    """Update both token sets from the same round, then pool only the changes."""
    tokens, text_mask = text_inputs
    x, y = nodes, tokens
    for _ in range(model.multi_round_steps):
        g = model.graph_proj_for_text[layer](x)
        t = model.text_proj_for_graph[layer](y)
        dy, _ = model.graph_to_text_attn_layers[layer](
            y, g, g, key_padding_mask=~node_mask, need_weights=False, average_attn_weights=False)
        dx, _ = model.text_to_graph_attn_layers[layer](
            x, t, t, key_padding_mask=~text_mask, need_weights=False, average_attn_weights=False)
        x = (x + model.text_to_graph_update_scale * dx).masked_fill(~node_mask.unsqueeze(-1), 0)
        y = (y + model.graph_to_text_update_scale * dy).masked_fill(~text_mask.unsqueeze(-1), 0)

    def mean_change(delta, mask):
        weights = mask.to(delta.dtype).unsqueeze(-1)
        return (delta * weights).sum(1) / weights.sum(1)

    return graph + mean_change(x - nodes, node_mask), text + mean_change(y - tokens, text_mask)
