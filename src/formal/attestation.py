import os, hashlib
from pathlib import Path

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attest(worker):
    import torch
    from vllm import envs
    from vllm.model_executor.determinism import batch_invariant as bi
    from vllm.platforms import current_platform
    runner = worker.model_runner
    groups = [g for cache in runner.attn_groups for g in cache]
    info = dict(active=bool(bi._batch_invariant_MODE), library=bi._batch_invariant_LIB is not None,
                env=bool(envs.VLLM_BATCH_INVARIANT), sm=torch.cuda.get_device_capability(),
                ada_override=current_platform.is_device_capability_family(80),
                attention=sorted({g.backend.get_name() for g in groups}),
                attention_invariant=bool(groups) and all(g.backend.supports_batch_invariance() for g in groups),
                dispatch_mm=[x for x in torch._C._dispatch_dump_table("aten::mm").splitlines() if x.startswith("CUDA:")],
                source=sha(Path(bi.__file__)), torch_cuda=torch.version.cuda,
                dtype=str(runner.vllm_config.model_config.dtype), quantization=runner.vllm_config.model_config.quantization)
    control = os.environ.get("RSI_SLIM_CONTROL") == "1" and os.environ.get("VLLM_BATCH_INVARIANT") == "0"
    info["effective_env_value"] = os.environ.get("VLLM_BATCH_INVARIANT")
    if control:
        if any(info[k] for k in ("active","library","env")):
            raise RuntimeError("BI-off timing control did not disable the invariant path")
    elif not all(info[k] for k in ("active","library","env","ada_override","attention_invariant","dispatch_mm")):
        raise RuntimeError("worker invariant dispatch not active: " + str(info))
    if info["dtype"] != "torch.bfloat16" or info["quantization"] is not None or tuple(info["sm"]) != (8,9):
        raise RuntimeError("GPU or precision mismatch")
    return info
