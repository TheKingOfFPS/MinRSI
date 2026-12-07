# Evaluation protocols

## Internal A100 evaluations

The protected Unified Audit contains 5,292 items. The internal `unified` suite decodes greedily. The `panel` suite uses a fixed 128 questions × 8 draws, temperature 1 and top-p 1. Its seeds and prompt token fingerprints are fixed. The nested `passk` diagnostic uses 48 questions with the staged draw counts and generation selection in `configs/passk48.json`. Report stochastic first draw and prefix success separately from greedy accuracy. Preserve unresolved outcomes and the effective denominators. Record the actual device receipt for any historical diagnostic used in a figure.

Use `scripts/evaluate_internal.py --help` for the four routes. `native` decodes the Text checkpoint. `zero-shot` requires a sealed matching native archive and projects the first legal tool call from its actual sampled token prefix. The continuation receives the model prefix and real observation. The parent-only suffix is held outside the child context. Untriggered draws are shared. On/off comparisons for a trained online checkpoint are same-weight comparisons and may have independently decoded outputs.

The Native TIR protocol keeps the original problem prompt and executes at a complete model-authored Python fence followed by the native output header. EOS ends a native trajectory. Up to four real executions share the 3,000-token completion budget with model actions. The context limit is 4,096. Per-question caps preserve the complete question. Persistent execution state belongs to one trajectory. Each actual model or observation span carries a source, token intervals and a scoring projection. Internal and external native TIR preserve their respective continuation seed maps. Official Instruct-TIR and ToRL use their registered model-specific semantics.

## Released adapters

The [Hub catalogue](https://huggingface.co/YuxiangLu/MinRSI-1.5B/blob/85432b8b92d000fcf034a6b68f583d4db8b72894/MODEL_MANIFEST.json) binds 97 adapters to the original Qwen2.5-Math-1.5B Base at revision `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2`. The [code registry](../manifests/checkpoints.csv) maps each permanent checkpoint to its Hub subfolder, original weight digest and two exact config digests. The Hub configs replace the training-time base path and pin the upstream revision. Formal external evaluation accepts the archived or corresponding portable configuration with the same registered weights.

For example, download the Base and the Online TIR Seed 2 R14 adapter into separate directories from the public Hub. The adapter directory passed to PEFT or the evaluator contains both `adapter_model.safetensors` and `adapter_config.json`.

```bash
hf download Qwen/Qwen2.5-Math-1.5B --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 --local-dir "$BASE"
hf download YuxiangLu/MinRSI-1.5B --revision 85432b8b92d000fcf034a6b68f583d4db8b72894 --include 'minrsi/online-tir/seed2/R14/*' --local-dir "$ADAPTERS"
export S2_TIR_ADAPTER="$ADAPTERS/minrsi/online-tir/seed2/R14"
```

Use this directory for either `seed2-tir-r14-off` or `seed2-tir-r14-on`. For `seed2-text-r14` and its same-prefix zero-shot arm, select `minrsi/text/seed2/R14`. The external CLI covers the registered formal96 arms. For single-question inference at other measured generations, see the [Hub examples](https://huggingface.co/YuxiangLu/MinRSI-1.5B/tree/85432b8b92d000fcf034a6b68f583d4db8b72894/examples). The internal historical replay CLI takes a complete checkpoint with its signed progress files and a protected study bundle. The Hub distributes inference adapters.

## Formal external evaluation on RTX 4090

| Parameter | Frozen value |
| --- | --- |
| Precision, attention | BF16, TRITON_ATTN, no quantization |
| Batch invariance and request width | BI=1, width 96 |
| Scheduler | 128 sequences, 8,192 batched tokens |
| Memory and execution | Target 0.94, eager on, CUDA Graph off, prefix caching off |
| Budgets | Context 4,096, completion at most 3,000 |
| Greedy | Temperature 0, 14,810 unique physical questions |
| Competition | 130 questions × 32 draws, temperature 1, top-p 1, 4,160 trajectories |

The archive covers 24 reporting views; overlapping views reuse their physical responses. Historical alias metadata retains disabled entries. Twelve physical IDs were excluded from the broader 14,822-item planning universe. One disabled alias points to a question still served by another view. For each registered model and arm a complete formal run contains 18,970 trajectories. Draw identity depends on question and draw, with base scope 20261127. MATH difficulty and subject and every versioned mask can be selected after inference.

```bash
python scripts/check_inputs.py "$EVAL_INPUTS"
python scripts/evaluate_external.py --model text-r14 --mode greedy --weights "$BASE" --adapter "$S1_ADAPTER" --data "$EVAL_INPUTS" --out "$RUNS/text-greedy"
python scripts/evaluate_external.py --model text-r14-zero-shot --mode greedy --weights "$BASE" --adapter "$S1_ADAPTER" --data "$EVAL_INPUTS" --parents "$RUNS/text-greedy" --executor-receipt "$CPU_RECEIPT" --out "$RUNS/zero-greedy"
python scripts/evaluate_external.py --model seed2-tir-r14-on --mode sample --weights "$BASE" --adapter "$S2_TIR_ADAPTER" --data "$EVAL_INPUTS" --executor-receipt "$CPU_RECEIPT" --out "$RUNS/online2-contest"
```

The model registry binds Base vs. Instruct, distinct third-party weights, native template, adapter, tokenizer and sampling protocol. Qwen3 uses its thinking template; DeepScaleR is distinct from the DeepSeek distill checkpoint. A DeepScaleR chat-template call binds `input_ids` and checks them against the separately rendered prompt. ToRL also requires a verified author-source checkout via `--author`. The subject and difficulty of a physical question can be reported in multiple benchmark views.

Resume by rerunning the identical command in the same output directory. The launcher checks run identity, planned draws, prompt fingerprints and the serialized shard receipt before reusing a completed shard. The worker first checks the assigned physical device and captures the effective vLLM flags. Specified source package versions and source digests are prerequisites for reproducing the original hardware configuration.

### Scoring, semantic decisions and masks

```bash
python scripts/score_external.py --run "$RUNS/text-greedy" --data "$EVAL_INPUTS" --out "$TABLES/text-greedy.csv" --adjudications "$DECISIONS" --adjudications-sha256 "$DECISION_SHA256"
python scripts/aggregate.py "$TABLES/text-greedy.csv" --scorer paper_v2 --mask Full
```

The protected mathematical verifier is frozen. External v2.1 is a second rule-based score. Final semantic decisions are a separate column supplied by digest with `--adjudications FILE --adjudications-sha256 DIGEST`. The offline interface accepts 1, 0 and -1, keeps an unprovided semantic column empty, and checks model, mode, question and draw identity. The release contains no paid judge client or raw judge responses. An omitted observation, grader fault or unresolved decision remains identifiable.

The mask columns are named in `manifests/external_membership.csv.gz`. In particular, `RL-Clean-R15`, `Strict-Clean-R15`, `Known-overlap-8631`, `Exposure-common-RL`, `Exposure-common-Strict`, `ToRL-common-RL` and `ToRL-common-Strict` refer to different recorded selections. Pass the intended column explicitly when reproducing a final table. A view with zero selected items reports zero denominator and empty rate bounds.

### Frozen paper outcome

The formal default is `paper_v2`. Canonical `model_budget` and `observation_budget` terminations score zero, including a superficially correct answer obtained before truncation. Each TIR observation spends the remaining shared completion budget. Use the official termination field from the committed run. For all other rows the sealed semantic decision is retained. A genuine -1 contributes to the fixed denominator and to the upper bound only. A missing decision file leaves non-budget paper cells empty and aggregation rejects incomplete mode tables.

Use the three [judge configurations](../configs/judging/) for the exact shared system texts and generation settings of the excerpt, full-answer and follow-up routes. The first two used Qwen3.8-Flash Batch Chat. Selected first-wave follow-ups used `qwen4-max`; a later wave used `qwen3.8-max`. The final four configurations used Flash for new API judgments, alongside exact prior-label reuse and offline adjudication. A model setting in a config does not establish that every batch or arm incurred a Max call. Judge only the endorsed final answer. Evidence falls back to a complete anonymous response if necessary. No provider client is required to reproduce the released aggregate figures.

Avg@32 pools correct draws over all 32 attempts per contest question. Fixed-prefix Pass@K credits a question if any of its first K draws is correct. A prefix with no confirmed success but at least one unresolved draw contributes to the upper bound only. The 130 contest questions overlap the greedy roster. Different benchmark aliases may share a physical question. The all-unique total counts each physical ID once within a decoding mode.
