# Non-math retention at R14

We evaluated the three Text-R14 and three Online TIR-R14 checkpoints used in the mathematical benchmarks. Each lineage is compared with the same Qwen2.5-Math-1.5B Base on A100 40 GB GPUs. The two R14 lineages had lower ARC-Challenge accuracy in all three seeds. On HellaSwag their mean scores stayed close to Base.

| Task | Base | Text R14 | Change | Online TIR R14 | Change |
|---|---:|---:|---:|---:|---:|
| MMLU Non-Math (12,738) | 43.04 | 42.18 ± 0.62 | −0.86 pp | 41.00 ± 1.63 | −2.04 pp |
| HellaSwag (10,042) | 49.76 | 49.64 ± 0.15 | −0.12 pp | 49.52 ± 0.15 | −0.24 pp |
| ARC-Challenge (1,172) | 40.87 | 37.83 ± 1.56 | −3.04 pp | 36.18 ± 2.75 | −4.69 pp |
| PIQA (1,838) | 68.23 | 66.05 ± 1.09 | −2.18 pp | 65.36 ± 1.82 | −2.87 pp |
| MBPP (500) | 40.40 | 40.13 ± 0.23 | −0.27 pp | 39.00 ± 0.87 | −1.40 pp |
| WikiText-103 PPL ↓ | 16.704 | 17.369 ± 0.123 | +3.98% | 17.424 ± 0.168 | +4.31% |

Accuracy is reported in percent. The ± values are sample standard deviations over the three seeds. The paired item-bootstrap 95% intervals for the mean ARC-Challenge change were [−4.81, −1.19] pp for Text and [−6.57, −2.84] pp for Online TIR. The CSV files retain unrounded values.

## Evaluation

- **Multiple choice.** MMLU uses the first five official dev examples per retained subject and selects the letter with the highest total log likelihood. The test set covers 50 subjects after excluding abstract algebra, college mathematics, elementary mathematics, high-school mathematics, high-school statistics, formal logic and econometrics. HellaSwag validation, ARC-Challenge test and PIQA dev use zero-shot option scores normalized by Unicode character count. Ties go to the first option. Both lineages use the same likelihood evaluation.
- **Code generation.** MBPP uses the 500-item full test split, fixed demonstrations 2, 3 and 4, the three public assertions in the prompt, and one greedy completion. The 256-token completion budget fits within a 4,096-token context and includes tool observations. Only the demonstration prefix is shortened for item 493. The scorer runs the submitted code and all three assertions in an isolated Python WASI guest. For item 367, the official setup runs after the submission defines its classes and before the assertions. Online TIR had access to Python for up to four native calls. Across its 1,500 responses the models made zero calls. Tool-enabled and native Base both scored 202/500. This measures code completion under the original MBPP prompt.
- **Language modeling.** WikiText-103 raw test uses 1,024-token windows at stride 512 and scores each of 299,078 target tokens once. PPL is the exponential of the mean token negative log likelihood. Higher values indicate worse next-token prediction.

The historical Base and ScafRSI-M22 measurements used RTX 4090s and appear as auxiliary rows. All reported R14 changes use the A100 Base with matching task settings. For a family-level interval, each bootstrap draw resamples the same items jointly across the three seeds (10,000 replicates). Across-seed SD describes variability among trained checkpoints.

Run `python figures/render.py --out ../minimalist-rsi-figures` from the repository root to generate `retention.pdf`. It plots the paired accuracy changes and displays the three WikiText-103 perplexities per lineage separately.

## Tables

| File | Contents |
|---|---|
| [Per-model scores](per_model.csv) | Correct, incorrect and unresolved counts, denominators, accuracy, PPL and token NLL for each checkpoint. |
| [Three-seed scores](three_seed.csv) | Individual seeds, mean, sample SD and change from the matched Base. |
| [Paired transitions](paired.csv) | Correct-to-incorrect and incorrect-to-correct item counts for each comparison. |
| [Family-level paired differences](family_paired.csv) | Mean differences from Base and between lineages, with uncertainty across paired items. |
| [MMLU by subject](mmlu_subject_families.csv) | All 50 subject denominators, individual seeds, means, and subject-level decline counts. |
