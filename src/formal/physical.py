import time
from rsi_common import require

def generate_physical(engine,official,items,draws,options,parent_scope):
    if official is None:
        raw,seconds,tool=engine.generate(items,draws,**options)
        return raw,seconds,tool,{}
    # A frozen full first decode is preserved for every (question, draw), then
    # the official native runner manages the bounded execution sessions.
    import tir_engine
    started=time.monotonic()
    parents,_,tool=engine.generate(items,draws,**dict(options,enable_tir=False,parent_scope=parent_scope))
    require(tool==0,"unexpected executor during physical first decode")
    first_s=engine.last_vllm_wall_s
    project=tir_engine.project_action
    try:
        def first_action(tokenizer,ids,text,finish,reason,*,tool):
            return project(tokenizer,ids,text,finish,reason,tool=tool,at_cap=False)
        tir_engine.project_action=first_action
        cached=engine.shared_first_responses(parents,parent_scope=parent_scope)
    finally:tir_engine.project_action=project
    raw,_,tool=engine.generate(items,draws,**dict(options,enable_tir=True,parent_scope=parent_scope,first_responses=cached))
    engine.last_vllm_wall_s+=first_s
    parent_by_draw={(r["question_id"],r["draw"]):r for r in parents}
    require(len(parent_by_draw)==len(parents)==len(raw),"official output membership mismatch")
    return raw,time.monotonic()-started,tool,parent_by_draw
