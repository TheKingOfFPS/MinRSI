# ScafRSI historical comparison

ScafRSI supplies the supervised comparison in Section 3 and Appendix A of the [paper](https://arxiv.org/abs/2612.07676). Each generation sampled two responses per family from 12,000 families. Four candidate actions each required 2,000 distinct families.

| Action | Admission rule |
| --- | --- |
| SELF | A complete, verified correct response from the pair |
| BOUNDARY | Exactly one correct response in the pair |
| REF | A verified original reference after two failures |
| MIXED | At M1, 1,000 SELF and 1,000 REF. Later, 1,000 SELF, 500 REF and 500 replay examples from prior winners. |

A quota shortfall makes the candidate unavailable. Each feasible action starts from the same merged BF16 parent with a fresh rank-16 adapter and optimizer, trains for 63 steps and merges its delta in FP32 before BF16 export. The candidate with the highest integer Policy481 count becomes the next parent. Ties follow the frozen action order. ShadowAudit is held out from this selection. Native evaluations use a 2,048-token completion cap. The common terminal comparison uses the 3,000-token A100 Unified Audit.

The repository preserves the [configuration](../configs/scafrsi.json), [selection rules](../scafrsi/selection.py), [action decisions](../results/internal/scaf_action_selection.csv), [three-seed curves](../results/internal/scaf_generation_curves.csv) and [costs](../results/internal/generation_costs.csv). MinRSI starts independently from the pretrained base.
