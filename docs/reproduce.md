# Reproducing a training lineage

Run each command in its own environment from the repository root. `ASSETS`, `RUNS`, `STUDY` and the authorized source bundle are operator-supplied directories outside the repository. Set `CUDA_VISIBLE_DEVICES` to the full UUID of a dedicated idle A100. Dataset and run locations remain local to the operator.

| Profile | Start and endpoint | Policy and sampling |
| --- | --- | --- |
| dynamic-s1, dynamic-s2, dynamic-s3 | M0 through R15 | Seeds 20261124, 20261125 and 20261126. Dynamic family state is carried across generations. |
| uniform | M0 through R15 | Uniform without replacement inside a generation. A later generation may draw the same family. |
| shuffled | M0 through R5 | The Uniform control's matched order. Every new group comes from the current shuffled arm's own policy. |
| online-s1-r6 | Seed 1 Text-R5 step 625 to TIR-R6 step 750 | Original four-slot tool executor. |
| online-s1 | Seed 1 permanent TIR-R6 to R17 | Later 16-slot, eight-active, two-standby service. R16 and R17 form the stability extension. |
| online-s2, online-s3 | Corresponding Text-R5 to R15 | Independent branch state, matched first R6 Text curriculum and accepted seed-specific trainer. |

### Text training

```bash
python scripts/prepare_study.py --profile dynamic-s2 --source "$AUTHORIZED_S2" --shared "$SHARED_INPUTS" --out "$STUDY"
python scripts/train_text.py --profile dynamic-s2 --assets "$ASSETS" --study "$STUDY" --mode smoke --steps 2
python scripts/train_text.py --profile dynamic-s2 --assets "$ASSETS" --study "$STUDY" --mode formal
# Resume an existing committed formal run
python scripts/train_text.py --profile dynamic-s2 --assets "$ASSETS" --study "$STUDY" --mode formal --resume
```

Use a separate study for every profile. The input hashes and formal acceptance identity are checked at startup. The portable launch binds the release digest into its own run identity. Original operator logs and the selected questions remain external inputs.

The optimizer uses LoRA rank 32, alpha 64 and zero dropout on the attention and MLP projections. AdamW uses learning rate 1e-5. Each step contains 16 families and eight responses per family. The frozen outcome verifier supplies binary correctness. A complete reliable group's advantages are rewards minus their group mean. Token ratios compare the current log probability with the recorded sampling policy probability. Clipping uses epsilon 0.2 and one inner update. The loss denominator is the number of reliable families in the step × 8 draws × 3,000 tokens. Reliable all-correct and all-wrong groups remain in that denominator with zero centered advantage. A family with an unresolved training reward after prescribed handling is quarantined as a group. AdamW steps require a reliable mixed group, and optimizer state crosses generation boundaries.

The dynamic sampler allocates 500 global, 1,000 boundary and 500 challenge selections per generation. The shuffled variant permutes labels after verification and before computing advantages, using a separate RNG keyed by logical group identity. Homogeneous groups retain their values. This preserves group-level success counts while randomizing response-level credit. Mathematical accuracy is measured with true outcomes in every arm. The shuffled control continues through accuracy decline and retains its engineering fault checks.

### Online TIR

Prepare the two R5 scores from the evaluated **same** Text parent. Use the corresponding study, selected seed and A100 protocol.

```bash
python scripts/evaluate_internal.py --mode native --suite unified --seed 2 --study "$STUDY" --assets "$ASSETS" --checkpoint "$R5" --out "$RUNS/r5-native"
python scripts/evaluate_internal.py --mode zero-shot --suite unified --seed 2 --study "$STUDY" --assets "$ASSETS" --checkpoint "$R5" --parents "$RUNS/r5-native" --executor-receipt "$CPU_RECEIPT" --out "$RUNS/r5-zero"
python scripts/baseline.py --text "$RUNS/r5-native" --tir "$RUNS/r5-zero" --out "$RUNS/r5-baseline.json"
# Use the same study, parent, baseline and CPU identity for both smoke processes.
online_args=(--profile online-s2 --study "$STUDY" --assets "$ASSETS" --parent "$R5" --baseline "$RUNS/r5-baseline.json" --executor-receipt "$CPU_RECEIPT")
python scripts/train_online.py "${online_args[@]}" --phase smoke --out "$RUNS/tir-s2-smoke"
python scripts/train_online.py "${online_args[@]}" --phase smoke-resume --out "$RUNS/tir-s2-smoke"
python scripts/train_online.py --profile online-s2 --phase start --smoke-run "$RUNS/tir-s2-smoke" --study "$STUDY" --assets "$ASSETS" --parent "$R5" --baseline "$RUNS/r5-baseline.json" --executor-receipt "$CPU_RECEIPT" --out "$RUNS/tir-s2"
```

The historical parent must match its seed's registered permanent checkpoint. For an independently reproduced Text study, add `--reproduced-text` to its internal Text and zero-shot evaluations. Supply `--reproduced-text-r6 "$MATCHED_TEXT_R6"` to the online launcher. This verifies the sealed sibling Text checkpoints, the formal study binding and the first R6 course order before branching. A local reproduction has its own artifact identity and sampling history.

For Seed 1, start with `online-s1-r6`, then use `online-s1 --r6-run "$RUNS/tir-s1-r6"` in a new output directory. The continuation checks step 750, adapter, optimizer/RNG state, evaluation and curriculum ancestry. The original terminal transaction and one produced by this release have distinct identities. `--phase smoke` and `--phase smoke-resume` exercise the online entry with a separate output. `--phase resume` requires matching formal run and parent identities.

The model's action log probabilities, ratios and entropy exclude observation positions. Injected observations remain in the context for subsequent actions. A tool call carries no intrinsic reward. CPU execution and infrastructure events retain their own dispositions. The trusted executor is an explicit prerequisite for a tool-enabled run.
