# Public aggregate results

The [release record](release.json) identifies the frozen mathematical outcomes and their aggregate table hashes. The non-math supplement has its own [results and protocol](retention/README.md).

| Directory | Contents |
|---|---|
| [internal](internal/) | ScafRSI candidate competition and native panels; matched Unified and nested Shadow endpoints; Text, Uniform and shuffled trajectories summarized by generation; R5 online forks, same-prefix paired effects, R17 transitions, fixed-item path counts and exact entropy coverage. |
| [efficiency](efficiency/) | External and internal action-token counts, confirmed answers per million tokens, mean lengths and budget stops. For search and training device hours see [generation costs](internal/generation_costs.csv). |
| [external](external/) | 27 inference configurations over 24 overlapping views plus the unique-question total; greedy and fixed-prefix contest metrics; eight masks; absolute seed points, sample SD, paired gains and four-cell interactions. |
| [retention](retention/) | Six non-math benchmarks for the three Text and three Online TIR R14 checkpoints, with matched Base, paired differences and subject-level MMLU scores. |

Use the recorded denominators. Empty rates and unavailable diagnostics remain missing. The `lower` and `upper` columns describe scoring uncertainty. Across-seed columns marked `pct` or `pp` use a 0–100 scale, while single-model `lower` and `upper` are fractions. Prefix Pass@K uses questions as its denominator; Avg@32 uses draws. Conditional execution gain is measured on the naturally triggered subset. The ScafRSI native panels and the Unified endpoints have separate templates/budgets and should be plotted separately. Shared M0 and R5 observations appear in more than one longitudinal view.

The [figure script](../figures/render.py) renders learning curves, the four behavior measurements, online trajectories, the complete unique-question leaderboard, the R14 seed matrix and cross-domain retention. Additional panels can be plotted directly from these tables.
