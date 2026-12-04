"""Token-level Dr. GRPO with a fixed completion budget per response."""
import torch


def advantages(rewards):
    return rewards - rewards.mean(dim=-1, keepdim=True)


def objective(logp, behavior_logp, advantage, denominator, mask=None, epsilon=0.2):
    if mask is not None:
        logp, behavior_logp = logp[mask], behavior_logp[mask]
        advantage = torch.broadcast_to(advantage, mask.shape)[mask]
    gap = logp.float() - behavior_logp.float().detach()
    ratios = gap.exp()
    raw = ratios * advantage
    clipped = ratios.clamp(1-epsilon, 1+epsilon) * advantage
    value = -torch.minimum(raw, clipped).sum() / denominator
    with torch.no_grad():
        metrics = torch.stack((ratios.sum(), (clipped < raw).sum().float(),
                               (ratios-1-gap).sum(), gap.abs().sum(), gap.square().sum()))
    return value, metrics
