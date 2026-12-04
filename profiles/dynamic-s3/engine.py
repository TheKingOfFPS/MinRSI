"""Single-GPU vLLM rollout from exact prompt IDs and uniquely identified adapters."""
import os
import subprocess
import time
from pathlib import Path

from rsi_common import CONTEXT, EOS, MAX_COMPLETION, MODEL, PROMPT, ROOT, STOP, TOKENIZER, digest, require

from training_seed import training_group_seed


def verify_gpu(uuid, idle=False):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,memory.used",
                                     "--format=csv,noheader,nounits"], text=True)
    available = {row[0]: row[1:] for row in (line.split(", ") for line in output.splitlines())}
    require(uuid in available and "A100" in available[uuid][0], "GPU UUID must identify an A100")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "CUDA_VISIBLE_DEVICES must be one physical A100 UUID")
    if idle:
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                        "--format=csv,noheader"], text=True)
        require(int(available[uuid][1]) < 100 and not any(
            line.split(",",1)[0].strip() == uuid for line in apps.splitlines()), "assigned A100 is busy")


class GenerationEngine:
    def __init__(self, gpu, *, allow_lora):
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        self.tokenizer = AutoTokenizer.from_pretrained(ROOT/TOKENIZER, local_files_only=True)
        require([self.tokenizer.convert_ids_to_tokens(i) for i in EOS] == ["<|endoftext|>", "<|im_end|>"],
                "effective tokenizer EOS mismatch")
        self.gpu = gpu
        self.LoraRequest = LoRARequest
        self.adapter = None
        tick = time.monotonic()
        self.llm = LLM(model=str(ROOT/MODEL), tokenizer=str(ROOT/TOKENIZER), dtype="bfloat16",
                       tensor_parallel_size=1, max_model_len=CONTEXT,
                       max_num_seqs=128,
                       max_num_batched_tokens=16384,
                       kv_cache_memory_bytes=12*1024**3,
                       enable_prefix_caching=False, generation_config="vllm",
                       enforce_eager=os.environ.get("RSI_FORCE_EAGER")=="1",
                       enable_lora=allow_lora, max_lora_rank=32, max_loras=1)
        self.init_seconds = time.monotonic()-tick

    def encode(self, problem, max_new_tokens):
        ids = self.tokenizer.encode(PROMPT.format(problem=problem), add_special_tokens=False)
        require(ids and len(ids)+max_new_tokens <= CONTEXT,
                f"prompt would exceed context: {len(ids)}+{max_new_tokens}")
        return ids

    def load_adapter(self, version, path):
        tick = time.monotonic()
        path = Path(path).resolve()
        if self.adapter is not None and hasattr(self.llm.llm_engine, "remove_lora"):
            self.llm.llm_engine.remove_lora(self.adapter.lora_int_id)
        self.adapter = self.LoraRequest(f"rsi-{version}", version+1, str(path))
        inserted = self.llm.llm_engine.add_lora(self.adapter)
        require(inserted is not False, f"vLLM refused adapter identity {version}")
        available = self.llm.llm_engine.list_loras()
        require(version+1 in available, "vLLM did not report the requested adapter")
        return time.monotonic()-tick

    def generate(self, prompts, samples, *, generation, step, label, max_tokens=MAX_COMPLETION,
                 temperature=1.0, top_p=1.0, logprobs=False, use_adapter=True, seed_scope=None,
                 completion_limits=None):
        from vllm import SamplingParams

        tick = time.monotonic()
        limits = [(completion_limits or {}).get(row["id"], max_tokens) for row in prompts]
        require(all(0 < limit <= max_tokens for limit in limits), "invalid explicit completion limit")
        prefix = [self.encode(row["problem"], limit) for row,limit in zip(prompts,limits,strict=True)]
        scope = [generation, step, label] if seed_scope is None else [seed_scope, label]
        if label == "train":
            require(seed_scope is None, "training uses the lineage seed")
            seeds = [training_group_seed(generation, step, row["id"]) for row in prompts]
        else:
            seeds = [int(digest([*scope, row["id"]])[:8],16) for row in prompts]
        params = [SamplingParams(n=samples, temperature=temperature, top_p=top_p, top_k=-1,
                            max_tokens=limit, stop=STOP, stop_token_ids=EOS,
                            seed=seed, logprobs=1 if logprobs else None,
                            include_stop_str_in_output=False) for seed,limit in zip(seeds,limits,strict=True)]
        request_adapter = self.adapter if use_adapter else None
        result = self.llm.generate([{"prompt_token_ids": row} for row in prefix],
                                   params, lora_request=request_adapter, use_tqdm=False)
        rows = []
        for row, question_tokens, output, seed, limit in zip(prompts, prefix, result, seeds, limits, strict=True):
            require(output.prompt_token_ids == question_tokens and len(output.outputs) == samples,
                    "vLLM request changed prompt tokens or group size")
            require(sorted(r.index for r in output.outputs)==list(range(samples)), "rollout draw identities mismatch")
            for response in sorted(output.outputs, key=lambda r:r.index):
                ids = list(response.token_ids)
                require(len(ids) <= limit, "vLLM exceeded the explicit completion budget")
                values = [step_lp[token].logprob for token,step_lp in
                          zip(ids,response.logprobs,strict=True)] if logprobs else None
                identity = f"{row['id']}::{generation}:{step}:{label}:{response.index}"
                rows.append(dict(id=identity, question_id=row["id"], draw=response.index,
                                 policy_version=request_adapter.lora_int_id-1 if request_adapter else 0,
                                 prompt_token_sha256=digest(question_tokens),
                                 prompt_tokens=len(question_tokens), max_completion_tokens=limit,
                                 generation=response.text, token_ids=ids, logprobs=values,
                                 finish_reason=response.finish_reason, stop_reason=response.stop_reason,
                                 seed=seed))
        return rows, time.monotonic()-tick
