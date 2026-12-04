"""Bind official-tokenizer termination to the accepted first-batch decode engine."""
import json
from pathlib import Path
import time

from baseline_prompts import encode


def bind(key, model, uuid):
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    import tir_engine

    class TextEngine(tir_engine.TIRGenerationEngine):
        def encode(self, problem, max_new_tokens):
            ids, cap = encode(key, problem, self.tokenizer)
            if not 0 < max_new_tokens <= cap:
                raise ValueError('question prompt exceeds reserved context')
            return ids

        def generate(self, prompts, samples, **options):
            rows, elapsed, tool = super().generate(prompts, samples, **options)
            for row in rows:
                if row['tool_calls'] or row['observation_tokens']:
                    raise RuntimeError('text-only run emitted a tool event')
                segment = row['segments'][0]
                raw = self.tokenizer.decode(segment['emitted_ids'],skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
                row['raw_generation_including_special_tokens'] = raw
                reasoning = ('<think>' in raw or model['prompt']=='deepseek_think') and '</think>' not in raw
                row['reasoning_open_at_completion_cutoff'] = bool(
                    model['prompt']!='plain' and row['finish_reason']=='length' and reasoning)
            return rows,elapsed,tool

    engine=TextEngine.__new__(TextEngine)
    tok = AutoTokenizer.from_pretrained(model['tokenizer_path'],local_files_only=True,trust_remote_code=False)
    official = json.loads((Path(model['model_path'])/'generation_config.json').read_text())
    eos = official.get('eos_token_id',tok.eos_token_id)
    eos = eos if isinstance(eos,list) else [eos]
    if (eos != model['eos_ids'] or any(type(x)!=int for x in eos)
            or any(tok.convert_ids_to_tokens(x) in ('<think>','</think>') for x in eos)):
        raise ValueError('unexpected official termination tokens')
    if model['prompt']!='plain':
        tir_engine.EOS=eos
        tir_engine.STOP=[]
    elif not set(eos)<=set(tir_engine.EOS):
        raise ValueError('7B Base contains an unfamiliar termination token')

    engine.tokenizer=tok
    engine.gpu=uuid
    engine.LoraRequest=LoRARequest
    engine.adapter=None
    engine.max_turns=0
    engine.sandbox_workers=0
    engine.sandbox_timeout_s=0
    start=time.monotonic()
    engine.llm=LLM(model=model['model_path'],tokenizer=model['tokenizer_path'],dtype='bfloat16',
                  tensor_parallel_size=1,max_model_len=4096,max_num_seqs=128,
                  max_num_batched_tokens=16384,kv_cache_memory_bytes=12*1024**3,
                  enable_prefix_caching=False,generation_config='vllm',enforce_eager=False,
                  enable_lora=model['adapter_path'] is not None,max_lora_rank=32,max_loras=1,
                  trust_remote_code=False)
    engine.init_seconds=time.monotonic()-start
    config=engine.llm.llm_engine.vllm_config.model_config
    if str(config.dtype)!='torch.bfloat16' or config.quantization is not None:
        raise RuntimeError('BF16/quantization gate failed')
    if model['adapter_path']:
        engine.load_adapter(1000,model['adapter_path'])
    return engine,None
