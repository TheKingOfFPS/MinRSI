"""Full-vocabulary teacher-forced entropy kernels used in the fixed-panel text audit."""
import numpy as np
import torch
CHUNK_SIZE = 96

def compute_distribution_stats(values: np.ndarray) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"count": 0}
    total = float(arr.sum())
    s = np.sort(arr)

    def top_share(frac: float) -> float:
        k = max(1, int(round(n * frac)))
        return float(s[-k:].sum() / total) if total > 0.0 else 0.0

    qs = np.quantile(s, [0.50, 0.80, 0.90, 0.95, 0.98, 0.99, 0.999])
    return {
        "count": n,
        "mean": float(total / n),
        "std": float(arr.std()),
        "p50": float(qs[0]),
        "p80": float(qs[1]),
        "p90": float(qs[2]),
        "p95": float(qs[3]),
        "p98": float(qs[4]),
        "p99": float(qs[5]),
        "p999": float(qs[6]),
        "max": float(s[-1]),
        "top20_share": top_share(0.20),
        "top10_share": top_share(0.10),
        "top5_share": top_share(0.05),
        "top1_share": top_share(0.01),
        "frac_lt_0_01": float(np.mean(arr < 0.01)),
        "frac_lt_0_05": float(np.mean(arr < 0.05)),
        "frac_gt_0_20": float(np.mean(arr > 0.20)),
        "frac_gt_0_50": float(np.mean(arr > 0.50)),
        "frac_gt_1_00": float(np.mean(arr > 1.00)),
    }


def forward_exact_metrics(model, prompt_ids: list[int], completion_ids: list[int]):
    """Compute exact full-vocab Shannon entropy and sampled surprisal at T=1.0 and T=0.7."""
    ids = torch.tensor(prompt_ids + completion_ids, dtype=torch.long, device="cuda")[None, :]
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    start = len(prompt_ids) - 1
    selected = hidden[start : start + len(completion_ids)]
    targets = ids[0, len(prompt_ids) :]

    h_t1_chunks = []
    s_t1_chunks = []
    h_t07_chunks = []
    s_t07_chunks = []

    lm_head = model.lm_head
    for h_chunk, t_chunk in zip(selected.split(CHUNK_SIZE), targets.split(CHUNK_SIZE), strict=True):
        logits = lm_head(h_chunk).float()

        logp_1 = logits.log_softmax(-1)
        p_1 = logp_1.exp()
        h_1 = -(p_1 * logp_1).sum(-1)
        s_1 = -logp_1.gather(-1, t_chunk[:, None]).squeeze(-1)

        logp_07 = (logits / 0.7).log_softmax(-1)
        p_07 = logp_07.exp()
        h_07 = -(p_07 * logp_07).sum(-1)
        s_07 = -logp_07.gather(-1, t_chunk[:, None]).squeeze(-1)

        if not (
            torch.isfinite(h_1).all()
            and torch.isfinite(s_1).all()
            and torch.isfinite(h_07).all()
            and torch.isfinite(s_07).all()
        ):
            raise RuntimeError("Non-finite entropy or surprisal encountered")

        h_t1_chunks.append(h_1.cpu())
        s_t1_chunks.append(s_1.cpu())
        h_t07_chunks.append(h_07.cpu())
        s_t07_chunks.append(s_07.cpu())

    return (
        torch.cat(h_t1_chunks).numpy().astype(np.float32),
        torch.cat(s_t1_chunks).numpy().astype(np.float32),
        torch.cat(h_t07_chunks).numpy().astype(np.float32),
        torch.cat(s_t07_chunks).numpy().astype(np.float32),
    )
