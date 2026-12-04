"""Construct the accepted formal96 worker, preserving each model's native decoding route."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from rsi_common import require
from attestation import attest


@contextmanager
def formal_settings(cfg):
    import vllm
    original=vllm.LLM
    def make(*args,**kwargs):
        kwargs.update(max_num_seqs=cfg["max_num_seqs"],max_num_batched_tokens=cfg["max_num_batched_tokens"],
                      kv_cache_memory_bytes=None,gpu_memory_utilization=cfg["gpu_memory_utilization"],
                      enforce_eager=True,attention_config={"backend":"TRITON_ATTN"})
        return original(*args,**kwargs)
    vllm.LLM=make
    try:
        yield
    finally:
        vllm.LLM=original


def build(cfg, entry, weights, adapter, uuid, author):
    from vllm import LLM
    from transformers import AutoTokenizer
    import tir_engine
    parent=entry["parent"]
    official=None
    with formal_settings(cfg):
        if parent in {"tina","deepseek","qwen3","qwen25-7b-base","deepscaler"}:
            import batch2
            model_cfg=json.loads((weights/"generation_config.json").read_text())
            eos=model_cfg.get("eos_token_id")
            if isinstance(eos,int):
                eos=[eos]
            if parent=="deepscaler":
                from deepscaler_prompt import native_encode
                batch2.encode=native_encode
            from baseline_prompts import PROMPTS
            style = "deepseek_think" if parent=="deepscaler" else PROMPTS[parent]
            engine,_=batch2.bind(parent,dict(model_path=str(weights),tokenizer_path=str(weights),
                          eos_ids=eos,prompt=style,adapter_path=str(adapter) if adapter else None),uuid)
        elif parent.startswith("torl-"):
            from torl_inputs import upstream
            template=upstream(author)
            import vllm
            llm=vllm.LLM(model=str(weights),tokenizer=str(weights),dtype="bfloat16",max_model_len=4096,
                         enable_prefix_caching=False,tensor_parallel_size=1,generation_config="vllm")
            tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
            engine=SimpleNamespace(llm=llm,tokenizer=tok,encode=lambda q,cap:tok.encode(template.replace("[PROMPT]",q),add_special_tokens=False))
        elif parent.startswith(("r12-","r14-")):
            from online_engine import OnlineTIREngine
            engine=OnlineTIREngine(uuid,allow_lora=True,model_path=weights,tokenizer_path=weights,max_turns=4,sandbox_workers=4)
            engine.load_adapter(1500 if parent.startswith("r12-") else 1750,adapter)
        else:
            from model_prompts import encode
            key={"instruct-cot":"official_cot","instruct-tir":"official_tir","instruct-tir-off":"official_tir",
                 "oat-zero":"oat_zero"}.get(parent,"base")
            if parent in ("instruct-tir","instruct-tir-off"):
                import official
                tir_engine.project_action=official.official_project
                tir_engine.observation=official.official_observation
                tir_engine.STOP=official.STOP if parent=="instruct-tir" else [s for s in official.STOP if s!=official.OUTPUT]
            class External(tir_engine.TIRGenerationEngine):
                def encode(self, problem, max_new_tokens):
                    ids,cap=encode(key,problem,self.tokenizer)
                    require(max_new_tokens<=cap,"Prompt exceeds frozen context")
                    return ids
            engine=External(uuid,allow_lora=adapter is not None,model_path=weights,tokenizer_path=weights,
                            max_turns=4,sandbox_workers=4)
            if adapter:
                engine.load_adapter(1875 if parent=="text-r15" else 1750,adapter)
    witnesses=engine.llm.collective_rpc(attest)
    actual=engine.llm.llm_engine.vllm_config
    require(len(witnesses)==1 and witnesses[0]["active"] and witnesses[0]["attention"]==["TRITON_ATTN"],"Incorrect BI worker")
    require(actual.model_config.enforce_eager and actual.model_config.max_model_len==4096 and
            actual.scheduler_config.max_num_seqs==128 and actual.scheduler_config.max_num_batched_tokens==8192 and
            actual.cache_config.kv_cache_memory_bytes is None and actual.cache_config.gpu_memory_utilization==0.94,
            "Effective formal96 engine differs from the declared protocol")
    return engine,official,witnesses
