"""Render paper comparisons from public aggregate files using a CPU backend."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(path):
    with (ROOT / "results" / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def lines(ax, rows, group, column, title, scale=1):
    series = defaultdict(list)
    for row in rows:
        if row[column] and row["generation"]:
            series[row[group]].append((int(row["generation"]), scale * float(row[column])))
    for name, points in sorted(series.items()):
        x, y = zip(*sorted(points))
        ax.plot(x, y, marker=".", label=name)
    ax.set(xlabel="Generation", title=title)
    ax.legend(fontsize=7)


def render(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
        plt.close(fig)
    native = [r for r in table("internal/strategy_evolution.csv") if r["lineage"] != "Uniform-shuffle"]
    paired = table("internal/zero_shot_R00_R15_plot_data.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, data, key, col, title, scale in (
        (axes[0,0], native, "lineage", "fence_rate", "Python fence (%)", 100),
        (axes[0,1], native, "lineage", "simulated_complete_rate", "Complete simulated output (%)", 100),
        (axes[1,0], paired, "seed", "paired_gain_pp", "Same-prefix gain (pp)", 1),
        (axes[1,1], paired, "seed", "conditional_gain_pp", "Gain on triggered items (pp)", 1)):
        lines(ax, data, key, col, title, scale)
    finish(fig, "strategy")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    scaf = [r for r in table("internal/scaf_generation_curves.csv") if r["panel"]=="audit"]
    lines(axes[0], scaf, "seed", "accuracy", "ScafRSI native Audit (%)", 100)
    lines(axes[1], native, "lineage", "accuracy", "MinRSI Unified Audit (%)", 100)
    entropy = table("internal/scaf_exact_entropy.csv")
    base = next(r for r in entropy if r["checkpoint"]=="shared-M0")
    curves = [r for r in entropy if r["seed"]!="shared"]
    for seed in sorted({r["seed"] for r in curves}):
        curves.append(dict(base,seed=seed))
    lines(axes[2], curves, "seed", "token_mean", "ScafRSI exact entropy (nats)")
    finish(fig, "learning")
    fig, axes = plt.subplots(1, 2, figsize=(9,4))
    tir=table("internal/tool_behavior.csv")
    for arm, ax in zip(("on","off"), axes):
        obs=[dict(r,acc=int(r[arm+"_correct"])/int(r["n"])) for r in tir if r[arm+"_correct"] and int(r["n"])]
        lines(ax, obs, "seed", "acc", "TIR tool-"+arm+" accuracy (%)", 100)
    finish(fig, "online")
    ext=table("external/benchmark_scores_all.csv")
    rows=[r for r in ext if r["mask"]=="Full" and r["metric"]=="Greedy Accuracy" and r["benchmark"]=="ALL unique"]
    fig, ax=plt.subplots(figsize=(7,8))
    rows.sort(key=lambda r:float(r["lower"]))
    for i,r in enumerate(rows):
        lo,hi=[100*float(r[k]) for k in ("lower","upper")]
        ax.plot([lo,hi],[i,i],color="black");ax.scatter(lo,i,s=14,color="#225999")
    ax.set(yticks=range(len(rows)),yticklabels=[r["model"] for r in rows],xlabel="Greedy accuracy (%), Full unique questions")
    finish(fig, "external")
    fig, ax=plt.subplots(figsize=(8,4))
    data=[r for r in table("external/benchmark_r14_multiseed.csv") if (r["scope"],r["benchmark"],r["mask"],r["metric"])==("external","ALL unique","Full","Greedy Accuracy")]
    for i,r in enumerate(data):
        ax.errorbar(i,float(r["confirmed_mean_pct"]),yerr=float(r["confirmed_sample_sd_pp"]),fmt="s",color="black")
        for s in (1,2,3): ax.scatter(i+(s-2)*.09,100*float(r[f"s{s}_lower"]),s=16)
    ax.set(xticks=range(len(data)),xticklabels=[r["configuration"] for r in data],ylabel="Confirmed accuracy (%)")
    finish(fig,"r14_matrix")

    paired_retention = {(r["comparison"], r["benchmark"]): r
                        for r in table("retention/family_paired.csv")}
    ppl = {r["family"]: r for r in table("retention/three_seed.csv")
           if r["metric"] == "ppl"}
    tasks = (("mmlu", "MMLU Non-Math"), ("hellaswag", "HellaSwag"),
             ("arc", "ARC-Challenge"), ("piqa", "PIQA"), ("mbpp", "MBPP"))
    fig, (acc_ax, ppl_ax) = plt.subplots(1, 2, figsize=(9, 3.6),
                                         gridspec_kw={"width_ratios": [1.7, 1]})
    for i, (family, label, color) in enumerate((("Text", "Text", "#2369a4"),
                                                ("TIR", "Online TIR", "#b45521"))):
        offset = (i - 0.5) * 0.28
        for j, (task, _) in enumerate(tasks):
            row = paired_retention[family, task]
            estimate = float(row["mean_delta_pp"])
            bounds = [[estimate - float(row["item_ci95_low_pp"])],
                      [float(row["item_ci95_high_pp"]) - estimate]]
            acc_ax.errorbar(estimate, j + offset, xerr=bounds, fmt="o", color=color,
                            capsize=2, label=label if j == 0 else None)
        for seed in (1, 2, 3):
            ppl_ax.scatter(i + (seed - 2) * 0.09, float(ppl[family][f"seed{seed}"]),
                           color=color, s=25)
    acc_ax.axvline(0, color="0.6", linewidth=1)
    acc_ax.set(yticks=range(len(tasks)), yticklabels=[label for _, label in tasks],
               xlabel="Change from Base (pp), paired 95% CI", title="Accuracy at R14")
    acc_ax.invert_yaxis()
    acc_ax.legend(fontsize=8)
    ppl_ax.axhline(float(ppl["Text"]["base"]), linestyle="--", color="0.4", label="Base")
    ppl_ax.legend(fontsize=8)
    ppl_ax.set(xticks=[0, 1], xticklabels=["Text", "Online TIR"], xlim=(-0.5, 1.5),
               ylabel="Perplexity (lower is better)", title="WikiText-103 by seed")
    finish(fig, "retention")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    render(p.parse_args().out)
