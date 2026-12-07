# Public aggregate results

The [release record](release.json) identifies the frozen mathematical outcomes and their aggregate table hashes. The non-math supplement has its own [results and protocol](retention/README.md).

| Directory | Contents |
|---|---|
| [internal](internal/) | ScafRSI candidate competition and native panels; matched Unified and nested Shadow endpoints; Text, Uniform and shuffled trajectories summarized by generation; R5 online forks, same-prefix paired effects, R17 transitions, fixed-item path counts and exact entropy coverage. |
| [efficiency](efficiency/) | External and internal action-token counts, confirmed answers per million tokens, mean lengths and budget stops. For search and training device hours see [generation costs](internal/generation_costs.csv). |
| [external](external/) | 27 inference configurations over 24 overlapping views plus the unique-question total; greedy and fixed-prefix contest metrics; eight masks; absolute seed points, sample SD, paired gains and four-cell interactions. |
| [retention](retention/) | Six non-math benchmarks for the three Text and three Online TIR R14 checkpoints, with matched Base, paired differences and subject-level MMLU scores. |

Use the recorded denominators. Empty rates and unavailable diagnostics remain missing. The `lower` and `upper` columns describe scoring uncertainty. Across-seed columns marked `pct` or `pp` use a 0–100 scale, while single-model `lower` and `upper` are fractions. Prefix Pass@K uses questions as its denominator; Avg@32 uses draws. Conditional execution gain is measured on the naturally triggered subset. The ScafRSI native panels and the Unified endpoints have separate templates/budgets and should be plotted separately. Shared M0 and R5 observations appear in more than one longitudinal view.

Figures 1–4 are reproduced directly from the [published paper](https://arxiv.org/abs/2612.07676) in the [figure directory](../figures/). The tables above supply the underlying aggregate measurements.

The overview, complexity comparison, DeepScaleR comparison and four strategy curves are the embedded figure objects on pages 2, 7, 10 and 11 of [arXiv v1](https://arxiv.org/abs/2612.07676v1). The PNGs were rendered directly from these objects. Source PDF SHA-256: `48aa63e17bc5afda2834ad9c19c7a82d36e9b72120fd6500c24aa173e43c5d4b`.
