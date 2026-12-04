# Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits

Can a 1.5B mathematical language model sustain learning when the training design, training compute and inference budget are all constrained? We study two families of experiments starting from Qwen2.5-Math-1.5B Base. **ScafRSI** trains multiple supervised candidates and selects a winner on a fixed policy panel. **MinRSI** samples fresh solutions, verifies final answers and applies Dr. GRPO to a rank-32 LoRA adapter. Its three Text lineages start directly from Base. The separate M22-to-RL pilot is tracked independently.

### Findings

* **Minimalist self-improvement across three dimensions of complexity.** Three Text lineages complete 15 generations in 29.62, 29.42 and 29.91 A100·h. They first reach the mean ScafRSI-M22 endpoint at R5, R4 and R4 respectively, after 10.55, 8.41 and 8.49 A100·h. Each full ScafRSI search used 108.02–111.50 RTX 4090·h including shared sampling and competing candidates. These are native device-hour comparisons across different hardware and workflows. On 14,810 unique external greedy items, three-seed Text-R14 averages 67.40% confirmed accuracy; DeepScaleR-1.5B-Preview reaches 63.35% under the same 3,000-token completion and 4,096-token context limits.
* **Autonomous scaffolding dynamics.** Python fences and complete simulated code/output rise and then recede across three Text seeds and Uniform. Real execution benefit, measured on matched prefixes, also peaks and recedes across the three dynamic seeds, both globally and conditional on a natural tool request. These are four related measurements. The tools-free trajectories only simulate execution.
* **Environmental feedback and stability limits.** Online TIR forks from the corresponding Text-R5, carrying forward its adapter, optimizer and curriculum state. The three-seed R14 external four-way comparison exposes the trade-off between tool-assisted and independent reasoning. In the Seed 1 stability extension, tool use rises from 4,720 to 5,025 of 5,292 items between R16 and R17, while tool-assisted correct answers fall from 3,865 to 3,581.

### Matched internal endpoints

| A100 greedy panel | ScafRSI M22 | MinRSI Text-R15 | Difference |
|---|---:|---:|---:|
| Unified Audit (5,292) | 57.28% ± 1.02 | 67.78% ± 0.99 | +10.51 pp |
| ShadowAudit subset (3,889) | 59.39% ± 1.65 | 71.28% ± 1.04 | +11.89 pp |

Each cell gives the mean confirmed accuracy and sample SD in percentage points over three independently trained seeds. ShadowAudit excludes the policy selection panel. The [endpoint counts](results/internal/endpoint_scores.csv), [attainment costs](results/internal/first_attainment.csv) and [external scores](results/external/benchmark_scores_all.csv) preserve denominators, scope and unresolved decisions.

### Cross-domain retention at R14

Across three seeds, HellaSwag accuracy stayed within 0.25 percentage points of Base on average for both lineages. ARC-Challenge fell by 3.04 pp for Text and 4.69 pp for Online TIR. All six checkpoints scored below the matched A100 Base on ARC-Challenge. WikiText-103 perplexity rose by 3.98% and 4.31%, respectively. [Non-math benchmarks and seed-level results](results/retention/README.md)

### Install and reproduce the figures

Use Python 3.11 and the CPU requirements for local analysis. The figure renderer itself only needs Matplotlib and the standard library. The training and inference environments have separate CUDA dependencies and hardware checks. See the [environment guide](docs/environment.md).

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/cpu.txt
python -m unittest discover -s tests -v
python figures/render.py --out ../minimalist-rsi-figures
```

### Run an experiment

Run commands from the repository root. Supply independent data and run directories and assign a dedicated GPU UUID as described in the guides. Historical Text training requires a validated study bundle. The public NuminaMath download is upstream source material; the curated bundle includes family-level admission decisions and historical schedules that are kept private.

```bash
python -m pip install -r requirements/download.lock
python scripts/fetch.py numina --out "$ASSETS/numina"
python scripts/check_inputs.py "$EVAL_INPUTS"
python scripts/prepare_study.py --profile dynamic-s1 --source "$AUTHORIZED_INPUTS" --shared "$SHARED_INPUTS" --out "$STUDY"
python scripts/train_text.py --profile dynamic-s1 --assets "$ASSETS" --study "$STUDY" --mode formal
# Prepare a separate Uniform study using its own frozen bundle and profile.
python scripts/prepare_study.py --profile uniform --source "$UNIFORM_INPUTS" --shared "$SHARED_INPUTS" --out "$UNIFORM_STUDY"
python scripts/train_text.py --profile uniform --assets "$ASSETS" --study "$UNIFORM_STUDY" --mode formal
python scafrsi/run.py --study "$SCAF_STUDY" --base "$BASE" --seed 20261106
python scripts/train_online.py --profile online-s2 --phase smoke --study "$STUDY_S2" --assets "$ASSETS" --parent "$R5" --baseline "$R5_BASELINE" --executor-receipt "$CPU_RECEIPT" --out "$RUNS/tir-smoke"
python scripts/evaluate_external.py --model base --mode greedy --weights "$BASE" --data "$EVAL_INPUTS" --out "$RUNS/base-greedy"
```

| Experiment | Configuration, entry points and prerequisites |
|---|---|
| ScafRSI, M0–M22 | [Four actions, quotas, optimizer and seeds](configs/scafrsi.json) · [input contract](docs/scafrsi.md) |
| MinRSI, Uniform, shuffled rewards | [Text profiles](configs/text/) · [training and resume](docs/reproduce.md) |
| Online TIR, Native Text, zero-shot and Tool-Off/On | [Executor setup](docs/environment.md) · [fork and continuation](docs/reproduce.md) · [evaluation](docs/evaluation.md) |
| External formal96, semantic scoring and masks | [Engine config](configs/formal96/engine.json) · [judging instructions](configs/judging/) · [scoring and aggregation](docs/evaluation.md) |
| Entropy, behavior and resource use | [Analysis](docs/analysis.md) · [aggregate file guide](results/README.md) · [CPU figure renderer](figures/render.py) |

### Data, checkpoints and citation

The training pool originates predominantly from Chinese K12 mathematics in NuminaMath-1.5. See [sources, checks and family construction](docs/data.md). The code, input specifications and aggregate results support method reproduction and independent plotting. Exact historical membership, training text, ordered exposure, raw responses and optimizer states are held separately. An independent reconstruction can produce different trajectories and checkpoints.

The [MinRSI-1.5B collection](https://huggingface.co/YuxiangLu/MinRSI-1.5B) contains 97 PEFT LoRA adapters across eight runs. Load the selected subfolder on the pinned Qwen2.5-Math-1.5B Base. Native and zero-shot Text share a Text adapter. Online Tool-Off and Tool-On share an Online adapter. [Checkpoint paths and hashes](manifests/checkpoints.csv) · [Loading and evaluation](docs/evaluation.md#released-adapters)

**Paper:** arXiv identifier pending. [Citation metadata](CITATION.cff). **License:** author decision pending; see [licensing status](LICENSE_PENDING.md) and [third-party notices](docs/third-party.md).
