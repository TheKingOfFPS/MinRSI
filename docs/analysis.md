# Paper analyses

All commands read operator-provided traces or compact score tables. Store outputs outside the checkout. CPU analysis accepts JSONL and gzipped JSONL. Original binary scores are 0/1 with a separate unresolved state. Each comparison needs matching question IDs and draws.

| Scientific question | Source and output |
| --- | --- |
| How does Text strategy change? | `analyze.py strategy` counts Python fences, output headers and complete adjacent simulated output blocks, with conditional and overall accuracy bounds. Plot separate curves for each seed and Uniform. |
| Which fixed items switch strategy? | `analyze.py paths` aligns R0/R5/R15 within one protocol and reports all eight paths, denominators and score transitions. Use greedy draw 0 for an item path. Sampled paths are trajectory-level. |
| Does actual execution change answers? | `analyze.py paired --same-prefix` verifies the recorded physical response and accepted prefixes before counting W→R / R→W. `src/online/stage1_metrics.py` retains the bounded paired analysis and uncertainty functions. |
| Do called programs succeed and recover? | `analyze.py tools` separates call-level successful executions, trajectory-level recovery after a visible exception and final mathematical success. A later successful execution is a candidate for semantic review. |
| What changes after R16? | `analyze.py stability` uses the original event-state logic on R16/R17, with common caller, common error, correct scalar output and terminal integer cohorts. Supply the original accepted answers. |
| How does entropy differ? | `exact_panel.py` runs the frozen all-vocabulary teacher-forced kernel on a sealed native panel in a separately scheduled A100 environment. `entropy.py` reduces existing per-question token arrays and draw summaries on CPU. |
| What did training cost? | `receipts.py` reads recorded step/rollout/evaluation wall times and controller CPU times. `ledger.py` deduplicates physical receipts within a measurement type and device family. |

```bash
python scripts/analyze.py strategy --rows "$R5_TRACE"
python scripts/analyze.py paths --r0 "$R0_TRACE" --r5 "$R5_TRACE" --r15 "$R15_TRACE"
python scripts/analyze.py paired --same-prefix --parent "$PHYSICAL_PARENT" --child "$MATCHED_TIR"
python scripts/analyze.py stability --r16 "$R16_TRACE" --r17 "$R17_TRACE" --gold "$AUDIT_GOLD"
python scripts/entropy.py --npz "$PANEL/token_entropy.npz" --trajectories "$PANEL/trajectory_entropy.jsonl.gz"
python scripts/receipts.py "$TRAIN_RUN" --device A100 --phase training > "$TABLES/intervals.csv"
python scripts/ledger.py "$TABLES/intervals.csv"
python scripts/plot.py "$TABLES/curve.csv" --x generation --y accuracy --series lineage --out "$FIGS/curve.pdf"
```

Exact entropy is Shannon entropy from the full next-token distribution at each selected action position. The T=1 primary measure is in nats. Token-weighted means pool all retained positions. The original family-equal statistic averages draw means within question, then weights questions equally. The CPU reducer also reports an equal average of question token means, a rollout-weighted mean and available token quantiles. A native Text trace has only model actions. The online evaluator feeds the observed context to the model and extracts entropy at action positions. Optimizer-batch entropy in mixed groups and sampled negative log probability have different populations and definitions. A missing exact diagnostic remains unavailable.

The multiseed reducer accepts output from aggregate.py with seed and arm columns. Run scripts/multiseed.py TABLE.csv for absolute scores or supply --left and --right for within-seed gaps. It reports the confirmed point and its across-seed sample SD separately from the unresolved bounds. The legacy resolved-only SD column is blank when the two bounds differ. Use the paired trace analysis to verify item identity and count individual transitions.

For the shuffled arm, `profiles/shuffled/reward_assignment.py` records true and optimized group labels and `ratio_diagnostics.py` counts ratios, clipping and group statistics. Full and masked external tables carry both bounds for unresolved decisions. Calculate gains per seed first, then use the arithmetic mean and sample SD (ddof=1) across the available seeds. Tool-On minus Tool-Off compares the same adapter; online-training minus zero-shot compares training paths.

Independent GPU occupancy comes from the device lease interval. Step time excludes other occupied periods. Join independently verified occupancy records to the ledger input with columns `receipt_sha256,phase,measure,resource,seconds,device_count` and measure `device_occupancy`. Shared R0–R5 prefixes contribute once to project cost. Keep A100 and RTX 4090 device-hours, CPU process time and executor wall time in separate rows. For same-prefix experiments, record shared first response, Text suffix, TIR suffix and real execution separately whenever the corresponding receipts are available.
