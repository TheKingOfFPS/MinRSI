"""Detached token counts on the same population as the frozen objective."""
import torch

EDGES = (0.5, 0.8, 0.95, 0.99, 1.01, 1.05, 1.2, 2.0)


@torch.no_grad()
def count_ratios(logp, behavior, advantage):
    ratio = (logp.float() - behavior.float()).exp()
    # Cumulative bins include their upper endpoint. Outside and active use strict bounds.
    effective = ratio.clamp(0.8,1.2) * advantage < ratio * advantage
    values = [(ratio <= e).sum() for e in EDGES]
    values.extend([ratio.new_tensor(ratio.numel(),dtype=torch.long),
                   (ratio < 0.8).sum(), (ratio > 1.2).sum(),
                   ((ratio < 0.8) & effective).sum(),
                   ((ratio > 1.2) & effective).sum()])
    return torch.stack(values)


def summarize(counts):
    c = counts.tolist()
    return dict(upper_edges=list(EDGES), cumulative_le=c[:len(EDGES)], tokens=c[-5],
                below=c[-4], above=c[-3], active_low=c[-2], active_high=c[-1])

