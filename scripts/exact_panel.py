"""Teacher-force a committed native fixed-panel Text trajectory archive for full-vocabulary entropy."""
import argparse
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from layout import ROOT,check_gpu,configure,data_path,read,require,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for x in ("run","weights","out","prompts"):parser.add_argument("--"+x,required=True,type=Path)
    parser.add_argument("--checkpoint",type=Path)
    a=parser.parse_args();out=data_path(a.out); require(not out.exists(),"Choose a fresh output")
    import os
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES");check_gpu(gpu,"A100")
    conf=read(a.run/"COMPLETE.json");cfg=conf["config"]
    require(cfg["mode"]=="native" and cfg["suite"]=="panel" and cfg["draws"]==8,"Native fixed panel required")
    for name,h in read(ROOT/"configs/base.json")["model_files"].items():require(sha(a.weights/name)==h,"Base differs: "+name)
    if a.checkpoint:
        require(sha(a.checkpoint/"SHA256.json")==cfg["checkpoint"],"Wrong checkpoint")
        cp=read(a.checkpoint/"SHA256.json")
        for name in ("adapter/adapter_model.safetensors","adapter/adapter_config.json"):
            require(sha(a.checkpoint/name)==cp[name],"Adapter differs")
    else:require(cfg["generation"]==0 and cfg["checkpoint"] is None,"Missing Text adapter")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    configure(f"dynamic-s{cfg['seed']}")
    from rsi_common import jsonl, digest, write, write_rows, PROMPT
    from panel_kernel import entropy
    tab={r["id"]:r for r in read(ROOT/"configs/panel128.json")["rows"]}
    tok=AutoTokenizer.from_pretrained(a.weights,local_files_only=True)
    questions={r["id"]:r["problem"] for r in jsonl(a.prompts) if r["id"] in tab}
    require(questions.keys()==tab.keys(),"Missing fixed panel input")
    inputs={};rows=[]
    for name,h in conf["files"].items():
        path=a.run/name;require(sha(path)==h,"Changed panel shard")
        for r in jsonl(path):
            q=r["question_id"]
            ids=tok.encode(PROMPT.format(problem=questions[q]),add_special_tokens=False)
            require(digest(ids)==tab[q]["prompt_token_sha256"]==r["prompt_token_sha256"] and
                    not r.get("tool_calls") and not r.get("observation_tokens"),"Nonmatching panel prompt or tool observation")
            inputs[q]=ids;rows.append(r)
    require(len(rows)==1024 and {(r["question_id"],r["draw"]) for r in rows}=={(q,d) for q in tab for d in range(8)},"Panel draws changed")
    base=AutoModelForCausalLM.from_pretrained(a.weights,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).to("cuda")
    model=PeftModel.from_pretrained(base,a.checkpoint/"adapter",is_trainable=False) if a.checkpoint else base
    model.eval();overall,qs,trajs,arrays=entropy(base,rows,inputs)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest=Path(tmp)/"exact";dest.mkdir()
        np.savez_compressed(dest/"token_entropy.npz",**{f"f{i:03d}":np.concatenate(arrays[k]) for i,k in enumerate(tab) if k in arrays})
        write_rows(dest/"trajectory_entropy.jsonl.gz",trajs)
        write(dest/"summary.json",dict(source=sha(a.run/"COMPLETE.json"),overall=overall,by_question=qs))
        os.rename(dest,out)


if __name__=="__main__":main()
