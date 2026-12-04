# Environments

Use a separate Python environment for training and for external inference. The study used BF16 and native vLLM adapters. Version strings alone do not establish equivalent CUDA behavior.

| Environment | Record | Validation |
| --- | --- | --- |
| A100 training and internal audits | `requirements/a100.lock` and `configs/base.json` | Direct package versions and complete Base model file hashes at entry |
| RTX 4090 formal96 | `requirements/formal96.lock` and `configs/formal96/software.json` | Versions, module files, six vLLM component digests and the effective worker witness |
| Isolated CPU execution | `executor/Dockerfile`, `executor/requirements.txt` | Immutable Python base image, individual wheel hashes, Linux cgroup and image-bound session checks |
| Analysis and tests | `requirements/cpu.txt` | CPU tests, frozen verifier control, static checks |

Install from an authorized wheel archive for the corresponding CUDA environment. Several receipts identify specific CUDA builds. Obtain the matching wheels and driver from the original provider or operator. The full RTX environment inventory is supplied for comparison. The A100 file records direct dependencies identified in the accepted run.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/cpu.txt
# In a separate hardware environment, use the matching archived wheelhouse.
python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements/a100.lock
# For a separate formal96 4090 worker
python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements/formal96.lock
python scripts/verify_runtime.py
```

The first-party inference gate checks the actual worker for active batch invariance, TRITON_ATTN dispatch, SM 8.9 and BF16. A wheel missing the archived implementation will fail the fingerprint or worker check. Provision one model per process because the frozen official and native routes each select their own termination and scoring projection.

## Tool execution

Use a dedicated x86-64 Linux CPU host with cgroup v2, a compatible Docker daemon, a local copy of the pinned base image, C compiler, binutils and the four verified Python wheels. Put the wheel directory and image identity file outside the checkout. Run these commands on the CPU host, using a new, operator-assigned socket on the inference host.

```bash
export RSI_EXECUTOR_PROFILE="$PWD/configs/executor/online.json"
export RSI_IMAGE_ID_FILE="$RUNS/cpu-image-id"
python executor/build.py "$WHEELS" "$RSI_IMAGE_ID_FILE" --profile online
python scripts/qualify_executor.py --profile online --image-id "$RSI_IMAGE_ID_FILE" --out "$RUNS/cpu-receipt.json"
python src/online/tir_bridge.py local --remote-script "$REMOTE_RELAY" --endpoint "$REMOTE_SOCKET" --cpu-receipt "$RUNS/cpu-receipt.json" -- ssh "$INFERENCE_HOST"
```

The inference host and CPU host must have the matching release and profile. Set `TIR_BRIDGE_SOCKET` to the supplied socket on the inference host. Make the same qualified receipt available by digest on each host. Use `external` with `configs/executor/external.json` for formal external evaluation. The Seed 1 R6 reproduction uses the `r6` image, its corresponding profile and `profiles/online-s1-r6/tir_bridge.py` on both ends. The R6 and later supervisors differ. The CPU qualification checks arithmetic, state continuity, session separation and cgroup controller availability on the operator's executor. Qualification of an untrusted-code environment and evaluation of deployment-specific isolation are operator responsibilities.

ScafRSI uses the direct version pins in [its environment lock](../requirements/scafrsi.lock), including the CUDA build of PyTorch. Use a separate training environment and a verified local BF16 Base. For optional upstream-source acquisition, install the Hugging Face Hub client in the download environment (`python -m pip install -r requirements/download.lock`). NuminaMath is pinned by file content; an upstream update fails hash verification.
