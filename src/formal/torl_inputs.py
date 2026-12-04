"""Resolve the author's template and parser from a user-supplied, pinned upstream checkout."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import types


def upstream(checkout):
    if not checkout:
        raise ValueError("Supply the published ToRL checkout with --author")
    cfg=json.loads((Path(__file__).resolve().parents[2]/"configs/formal96/torl.json").read_text())
    src=checkout/"verl/utils/dataset/rl_dataset.py"
    rollout=checkout/"verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py"
    for path,key in [(src,"template_source_sha256"),(rollout,"tool_source_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key]:
            raise ValueError("ToRL upstream source digest mismatch")
    template=next(n.value.value for n in ast.parse(src.read_text()).body if isinstance(n,ast.Assign)
                  and getattr(n.targets[0],"id","")=="tir_base_0309")
    text=rollout.read_text()
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=="extract_program")
    parser=ast.get_source_segment(text,node)+"\n"
    if hashlib.sha256(parser.encode()).hexdigest()!=cfg["extract_program_sha256"]:
        raise ValueError("Incorrect ToRL program extractor")
    module=types.ModuleType("author_parser")
    exec(compile(parser,"<pinned-author-parser>","exec"),module.__dict__)
    sys.modules[module.__name__]=module
    return template
