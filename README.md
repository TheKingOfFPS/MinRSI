# Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits

Yuxiang Lu¹ · Dongjie Wang¹\* · Yanjie Fu²\* · Yanyong Huang³\* · Dong Han¹\* · Wei Fan⁴\*

¹ Northeast Normal University · ² University of Macau · ³ Southwestern University of Finance and Economics · ⁴ University of Auckland<br>
\* Corresponding authors.

[![arXiv](https://img.shields.io/badge/arXiv-2612.07676-b31b1b)](https://arxiv.org/abs/2612.07676)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-97%20adapters-ffcf45)](https://huggingface.co/YuxiangLu/MinRSI-1.5B)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

Can a small model keep improving as we remove the machinery used to teach it? **MinRSI** starts with Qwen2.5-Math-1.5B Base. It samples its own solutions, checks only the final mathematical answer and updates a rank-32 LoRA adapter with Dr. GRPO. There is no supervised warm-up, teacher distillation or learned reward model. Three independently trained text-only lineages sustain learning for 15 generations.

![Figure 1. Experiment design, matched controls and the shared R5 checkpoint where live Python training begins.](figures/fig1-overview.png)

## What the experiments show

**1. Less complexity across training design, training compute and inference.** On the 5,292-question Unified Audit, the text-only lineages reach the mean terminal accuracy of the four-action supervised comparator, ScafRSI, in 7.78–9.47% of its reported native accelerator-hours. All three finish R15 in under 30 A100-40GB hours. Uniform sampling also sustains learning. At Seed 1, verified answers per million generated tokens rise from 385.85 to 941.74 without a length reward.

| Common greedy endpoint | ScafRSI M22 | MinRSI Text-R15 |
| --- | ---: | ---: |
| Unified Audit · 5,292 questions | 57.28% ± 1.02 | **67.78% ± 0.99** |
| ShadowAudit · 3,889 questions held out from ScafRSI action selection | 59.39% ± 1.65 | **71.28% ± 1.04** |

Values are three-seed means with sample SD in percentage points. The compute comparison includes the full ScafRSI candidate search on RTX 4090 and uses occupied A100 hours for MinRSI. Hardware and training workflows differ. [Endpoint counts](results/internal/endpoint_scores.csv) · [First-attainment costs](results/internal/first_attainment.csv)

![Figure 2. Learning curves, compute to the shared endpoint and answer efficiency over training.](figures/fig2-c1-complexity.png)

Under the same **3,000-token inference budget**, Seed 1 Text-R15 solves **10,017/14,810** unique external questions greedily. DeepScaleR-1.5B-Preview solves **9,382/14,810**. Their mean generated lengths are 625 and 1,865 tokens respectively. Reported training costs are 29.62 A100-40GB hours and 3,800 A100-80GB hours. The accuracy comparison applies to this inference budget; native device-hours do not establish an equal-FLOPs speedup.

![Figure 3. DeepScaleR and MinRSI under a shared inference budget, with training compute and the external efficiency frontier.](figures/fig3-inference-frontier.png)

**2. Programmatic reasoning is a transient scaffold.** Even without an interpreter, models increasingly write Python and simulate its output. Both behaviors subsequently decline across all three Text seeds and Uniform while accuracy continues to rise. Two further measures follow this pattern across the dynamic seeds: the accuracy gain from injecting real execution at the same generated prefix, measured across all problems and among natural tool triggers.

![Figure 4. Four inverted-U trajectories for Python generation, simulated output and the global and conditional benefits of real execution.](figures/fig4-four-inverted-u.png)

**3. Real feedback changes the trade-off.** Each seed’s Text-R5 checkpoint also starts an Online TIR branch with a live Python interpreter. On the external Full set at R14, three-seed Online TIR averages **71.53% with tools** and **65.27% without**. Text-R14 averages **67.40% natively** and **69.46% with zero-shot execution**. In the single-seed R16→R17 extension, tool use rises while accuracy falls in both inference modes. [R14 paired results](results/external/r14_interaction.csv) · [R17 transitions](results/internal/r17_transitions.csv) · [Non-math retention](results/retention/README.md)

**4 Less, 1 More.**

Less external scaffolding can still support learning.  
Less training compute can reach comparable capability.  
Less strategy utilization can accompany better reasoning.  
Less inference compute can deliver more correct answers.  
More training does not always yield more improvement.

## Quick start

From the repository root, use Python 3.11 and a separate CPU environment for the tests and statistics. The historical GPU environments have their own [version and hardware requirements](docs/environment.md).

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/cpu.txt -r requirements/download.lock
sha256sum -c SHA256SUMS --quiet
python -m unittest discover -s tests -v
```

The Hub hosts **97 generation-end LoRA adapters across eight runs**. Choose any published `hub_subfolder` in the [checkpoint registry](manifests/checkpoints.csv). This example fetches the pinned Base and Seed 1 Text-R14 and checks the model and portable adapter files against their registered SHA-256 digests. Store assets outside the checkout.

```bash
export ASSETS="$(mktemp -d)"
python scripts/fetch.py base --out "$ASSETS/base"
python scripts/fetch.py adapter --checkpoint minrsi/text/seed1/R14 --out "$ASSETS/text-r14"
```

In a [model inference environment](docs/environment.md), load those verified files with PEFT:

```python
import os
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

assets = Path(os.environ["ASSETS"])
tokenizer = AutoTokenizer.from_pretrained(assets / "base", local_files_only=True)
base = AutoModelForCausalLM.from_pretrained(assets / "base", dtype=torch.bfloat16, local_files_only=True)
model = PeftModel.from_pretrained(base, assets / "text-r14", is_trainable=False).eval()
```

Native Text and zero-shot TIR share a Text adapter. Tool-Off and Tool-On share an Online adapter. Real execution requires the [qualified Python executor](docs/environment.md#tool-execution). [Inference examples and formal evaluation](docs/evaluation.md#released-adapters)

## Reproducing the experiments

| Experiment | Entry point | What is held fixed |
| --- | --- | --- |
| Dynamic Text, Uniform, within-group reward shuffling | [Training and resume commands](docs/reproduce.md#text-training) | Base revision, family inputs, group size 8, optimizer state and seed-specific schedules |
| Online TIR | [R5 fork and smoke checks](docs/reproduce.md#online-tir) | Parent adapter, optimizer, RNG and first post-fork course; environment observations excluded from the policy loss |
| Internal and external evaluation | [Evaluation and scoring](docs/evaluation.md) | A100 for Unified Audit; RTX 4090 formal96 for external math, with separate 4,096-context and 3,000-completion limits |
| Learning behavior, exact entropy and compute | [Analysis commands](docs/analysis.md) | Trace identity, same-prefix pairing, token populations and native device-hour accounting |
| ScafRSI historical comparison | [Four actions and costs](docs/scafrsi.md) | Candidate search, action-selection panel and common terminal comparison |

**Published results.** The [aggregate tables](results/README.md) cover 27 mathematical inference configurations, 24 benchmark views and eight [evaluation masks](manifests/external_membership.csv.gz). Competition Avg@32 counts correct draws. Fixed-prefix Pass@K counts questions solved within their first K draws. Budget terminations score zero; genuinely unresolved answers retain their identity in the full denominator. The confirmed lower bound and across-seed sample SD measure different sources of uncertainty.

**Data and exact replay.** The 25,576-family pool comes from NuminaMath-1.5, predominantly from Chinese K12 source categories. The [data guide](docs/data.md) documents acquisition, cleaning, family construction and overlap review. Exact historical replay requires the checksum-bound private study inputs, ordered training exposure and checkpoint state. Cleaned training questions, raw rollouts and optimizer states are held separately. Researchers can apply the method to independently prepared data, inspect the published checkpoints and analyze the released tables. An independent training run has its own data and trajectory identity.

## Citation

```bibtex
@misc{lu2026minrsi,
  title         = {Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits},
  author        = {Yuxiang Lu and Dongjie Wang and Yanjie Fu and Yanyong Huang and Dong Han and Wei Fan},
  year          = {2026},
  eprint        = {2612.07676},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.07676}
}
```

MinRSI code is available under the [Apache License 2.0](LICENSE). See the [third-party notices](docs/third-party.md) for upstream terms.

*The most profound principles are often the simplest.*
