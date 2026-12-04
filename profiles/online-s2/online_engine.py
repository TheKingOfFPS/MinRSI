"""Direct on-policy Native TIR. vLLM 0.32.0 V1 engine, V2 GPU runner, real per-token DELTA outputs."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
import math
import os
from pathlib import Path
import time
import uuid

from training_seed import training_group_seed
from rsi_common import CONTEXT, EOS, MAX_COMPLETION, STOP, digest, require, sha
import sandbox
from tir_engine import TIRGenerationEngine, TOOL_STOP, REAL_STATUSES, decode_ids, execution_cost, marker_boundary, native_requests, observation, validate_tool_dispositions

GPU = os.environ.get("CUDA_VISIBLE_DEVICES")


def validate_online_trace(row, *, policy_version, require_logprobs=True):
    validate_tool_dispositions(row["tool_calls"])
    ids, mask, prompt = row["token_ids"], row["loss_mask"], row["prompt_ids"]
    probs, pos = row["logprobs"], 0
    require(row["protocol"]=="online_native_v1" and row["policy_version"]==policy_version and prompt
            and digest(prompt)==row["prompt_token_sha256"] and len(ids)==len(mask)<=row["max_completion_tokens"]<=MAX_COMPLETION
            and len(prompt)+len(ids)<=CONTEXT, "invalid online trace identity or budget")
    require(not require_logprobs or probs is not None, "missing on-policy behavior log probabilities")
    if probs is not None:
        require(len(probs)==len(ids) and row["temperature"]==row["top_p"]==1., "old probabilities require frozen T=1 p=1")
    handles=set(); observations=0; prior=None; physical=0; projected=[]
    require(row["segments"],"online rollout missing first response")
    session_id=None
    for s in row["segments"]:
        n=s["end"]; action=s["role"]=="model"
        require(s["role"] in ("observation","model") and s["start"]==pos<=n<=len(ids)
                and ids[pos:n]==s["accepted_ids"] and mask[pos:n]==[int(action)]*(n-pos),
                "invalid action/observation attribution")
        require(s["remaining_before"]==row["max_completion_tokens"]-pos and
                s["remaining_after"]==row["max_completion_tokens"]-n and
                s["context_remaining_after"]==CONTEXT-len(prompt)-n, "per-segment budget differs")
        if action:
            require(prior is None or prior["role"]=="observation" and prior["event"]=="injected" and prior["accepted_ids"],
                    "continuation request missing delivered environment observation")
            expected_seed = row["seed"] if not observations else int(digest([row["seed"],"continuation",observations])[:8],16)
            require(s["policy_version"]==policy_version and s["adapter_sha256"]==row["adapter_sha256"]
                    and s["seed"]==expected_seed and s["request_id"] not in handles and
                    s["input_ids"]==prompt+ids[:pos] and s["emitted_ids"][:n-pos]==ids[pos:n],
                    "model version, actual request prefix, or sampled tokens differ")
            handles.add(s["request_id"])
            require(s["physical_sampled_tokens"]==len(s["emitted_ids"]),"incorrect physical sample count")
            physical+=len(s["emitted_ids"]);projected.append(s["accepted_text"])
            if probs is not None:
                actual=s["emitted_logprobs"]
                require(len(actual)==len(s["emitted_ids"]) and actual[:n-pos]==probs[pos:n]
                        and all(math.isfinite(p) and p<=1e-5 for p in actual),"old probabilities differ from sampled actions")
        else:
            require(prior and prior["event"]=="native_tool" and observations<len(row["tool_calls"]),
                    "observation without a native tool request")
            call=row["tool_calls"][observations]
            require(call["turn"]==observations+1 and call["obs_tokens"]==n-pos
                    and call["status"] in REAL_STATUSES and call["session_id"] and
                    (session_id is None or session_id==call["session_id"])
                    and (s["event"]=="injected")==bool(n-pos),"tool call delivery differs")
            session_id=call["session_id"]
            if n>pos:projected.append("\n[tool_output_omitted]\n"+"`"*3+"\n")
            if probs is not None:
                require(probs[pos:n]==[0.]*(n-pos),"action probability present for environment observation")
            observations+=1
        prior=s
        pos=n
    require(pos==len(ids) and row["action_tokens"]==sum(mask) and row["observation_tokens"]==len(ids)-sum(mask),
            "incomplete segment coverage")
    require(physical==row["sampled_tokens"] and physical-row["action_tokens"]==row["discarded_tokens"]
            and observations==len(row["tool_calls"]) and "".join(projected)==row["scoring_generation"],
            "token ledger or frozen-scoring projection mismatch")


@dataclass
class Stream:
    row_index: int
    key: str
    inputs: list
    seed: int
    remaining: int
    ids: list = field(default_factory=list)
    probs: list = field(default_factory=list)
    text_pieces: list = field(default_factory=list)
    seen_output: bool = False


class OnlineTIREngine(TIRGenerationEngine):
    def __init__(self,gpu,*,allow_lora,**kwargs):
        require(gpu==GPU and os.environ.get("CUDA_VISIBLE_DEVICES")==GPU,"online generation requires the assigned A100")
        super().__init__(gpu,allow_lora=allow_lora,**kwargs)
        cfg=self.llm.llm_engine.vllm_config
        require(cfg.speculative_config is None and cfg.scheduler_config.stream_interval==1
                and cfg.model_config.logprobs_mode=="raw_logprobs",
                "online actions require native one-token streaming and raw policy log probabilities")
        from tir_bridge import prepare_standby
        self.prepare_standby=prepare_standby
        self.session_limit=sandbox.PROFILE.slots
        self.adapter_sha256=None
        self._busy=False

    def load_adapter(self,version,path):
        require(not getattr(self,"_busy",False) and not self.llm.llm_engine.has_unfinished_requests(),
                "cannot switch policy with active online trajectories")
        path=Path(path).resolve()
        proof=digest({n:sha(path/n) for n in ("adapter_config.json","adapter_model.safetensors")})
        elapsed=super().load_adapter(version,path)
        self.adapter_sha256=proof
        return elapsed

    def close_tool_sessions(self,sessions):
        return sandbox.close_sessions(sessions)

    def generate(self,prompts,samples,*,generation,step,label,max_tokens=MAX_COMPLETION,temperature=1.,top_p=1.,
                 logprobs=False,use_adapter=True,seed_scope=None,completion_limits=None,enable_tir=True,draw_start=0):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        require(not getattr(self,"_busy",False) and self.max_turns==4 and
                0<max_tokens<=MAX_COMPLETION and samples>0 and draw_start>=0 and
                0<=temperature<=1. and top_p==1. and (not logprobs or temperature==1.),
                "invalid concurrent online batch or sampling protocol")
        if enable_tir:
            require(getattr(sandbox,"R5_EXECUTOR_PROTOCOL",None)==3,"persistent executor not admitted")
        adapter=self.adapter if use_adapter else None
        require(not use_adapter or adapter is not None and self.adapter_sha256, "no attested current adapter")
        runner=self.llm.llm_engine
        require(not runner.has_unfinished_requests(),"decoder has unrelated requests")
        started=time.monotonic()
        phase=Counter()
        rows=[]
        base_scope=[generation,step,label] if seed_scope is None else [seed_scope,label]
        for q in prompts:
            qid=q["id"]; limit=(completion_limits or {}).get(qid,max_tokens)
            require(0<limit<=max_tokens,"invalid completion cap")
            prompt=self.encode(q["problem"],limit)
            group_seed=(training_group_seed(generation,step,qid) if label=='train' and seed_scope is None
                        else int(digest([*base_scope,qid])[:8],16))
            for draw in range(draw_start,draw_start+samples):
                rows.append(dict(id=f"{qid}::{generation}:{step}:{label}:{draw}",question_id=qid,draw=draw,
                    seed=group_seed+draw,group_seed=group_seed,policy_version=adapter.lora_int_id-1 if adapter else 0,
                    adapter_sha256=self.adapter_sha256 if adapter else None,protocol="online_native_v1",
                    prompt_ids=prompt,prompt_tokens=len(prompt),prompt_token_sha256=digest(prompt),temperature=temperature,
                    sampling_config=dict(n=1,top_k=-1,top_p=top_p,temperature=temperature,stop=STOP,
                        stop_token_ids=EOS,include_stop_str_in_output=False,logprobs_mode="raw_logprobs"),
                    top_p=top_p,max_completion_tokens=limit,token_ids=[],loss_mask=[],logprobs=[] if logprobs else None,
                    generation="",scoring_generation="",post_tool_scoring_text=None,segments=[],tool_calls=[],infra_fault=None,
                    finish_reason=None,stop_reason=None,termination=None,sampled_tokens=0,discarded_tokens=0,
                    invalid_output_markers=0,round_limit_requests=0,eos_after_pyblock_untriggered=False))
        require(len({r["id"] for r in rows})==len(rows),"duplicate rollout identity")
        streams={}; held={}; waiting=deque(); resuming=deque(); to_close=set()
        slot_cap=min(getattr(self,"session_limit",self.sandbox_workers),sandbox.MAX_LIVE_SESSIONS)
        prefix=uuid.uuid4().hex
        serial=0

        @lru_cache(maxsize=8192)
        def token_has_newline(tok):
            return "\n" in decode_ids(self.tokenizer,[tok],True)

        def submit(idx):
            nonlocal serial
            r=rows[idx]; n=len(r["token_ids"]); rem=r["max_completion_tokens"]-n
            require(rem>0 and len(r["prompt_ids"])+n+rem<=CONTEXT,"invalid next online request")
            seed=r["seed"] if not r["tool_calls"] else int(digest([r["seed"],"continuation",len(r["tool_calls"])])[:8],16)
            key=f"tir-{prefix}-{serial}"; serial+=1
            inputs=r["prompt_ids"]+r["token_ids"]
            params=SamplingParams(n=1,temperature=temperature,top_p=top_p,top_k=-1,max_tokens=rem,
                                  stop=STOP,stop_token_ids=EOS,include_stop_str_in_output=False,seed=seed,
                                  logprobs=1 if logprobs else None,output_kind=RequestOutputKind.DELTA)
            runner.add_request(key,{"prompt_token_ids":inputs},params,lora_request=adapter)
            streams[key]=Stream(idx,key,inputs,seed,rem)

        def finish(idx,kind,reason,stop=None):
            r=rows[idx]; r.update(termination=kind,finish_reason=reason,stop_reason=stop)
            if idx in held:
                to_close.add(idx)

        def request_done(out):
            s=streams[out.request_id]; idx=s.row_index; r=rows[idx]
            require(len(out.outputs)==1 and out.outputs[0].index==0,"incomplete DELTA request")
            if not s.seen_output:
                require(list(out.prompt_token_ids)==s.inputs and
                        getattr(out.lora_request,"lora_int_id",None)==getattr(adapter,"lora_int_id",None),
                        "vLLM returned a different prompt or adapter")
                s.seen_output=True
            d=out.outputs[0]; before=len(s.ids); delta=list(d.token_ids)
            s.ids.extend(delta);s.text_pieces.append(d.text)
            require(len(s.ids)<=s.remaining,"stream exceeded remaining budget")
            if logprobs:
                require(len(d.logprobs or [])==len(delta),"unaligned DELTA logprobs")
                s.probs.extend(v[t].logprob for t,v in zip(delta,d.logprobs or [],strict=True))
            native=enable_tir and len(r["tool_calls"])<self.max_turns
            code=None; event=None; visible=None; count=len(s.ids); eos_after=False
            # Detection uses sampled tokens, independent of the detokenizer's stop-string text buffer.
            # Qwen's byte-level vocabulary preserves ASCII newlines. Decode at most 16 tokens
            # for candidates; only a complete output-header suffix warrants a full parse.
            eos=d.finish_reason=="stop" and (d.stop_reason in EOS or d.stop_reason is None and bool(s.ids) and s.ids[-1] in EOS)
            if native and not eos and any(token_has_newline(t) for t in delta):
                tail=decode_ids(self.tokenizer,s.ids[max(0,before-16):],True)
                if TOOL_STOP+"\n" in tail or TOOL_STOP+"\r\n" in tail:
                    decoded=decode_ids(self.tokenizer,s.ids,True)
                    content="".join(s.text_pieces) if out.finished else decoded
                    calls,_=native_requests(content,first_only=True)
                    if calls:
                        code,end=calls[0]
                        try:
                            count,visible=marker_boundary(self.tokenizer,s.ids,decoded,end)
                            require(count>before,"tool marker arrived in a previously committed DELTA")
                            event="native_tool"
                        except ValueError as exc:
                            r["infra_fault"]=dict(status="infra_token_alignment",detail=str(exc))
                            event="infra_token_alignment"; code=None; visible=""; count=0
            if event is None and not out.finished:
                return
            del streams[s.key]
            if event and not out.finished:
                runner.abort_request([s.key])
            if event is None:
                visible="".join(s.text_pieces)
                event="eos" if eos else {"stop":"ordinary_stop","length":"model_budget"}.get(d.finish_reason,"infra_engine_finish")
                calls,eos_candidate=native_requests(visible)
                eos_after=bool(eos and eos_candidate)
                if event=="infra_engine_finish":
                    r["infra_fault"]=dict(status=event,detail=str(d.finish_reason))
                if enable_tir and len(r["tool_calls"])>=self.max_turns:
                    r["round_limit_requests"]+=len(calls)
            frm=len(r["token_ids"]); accepted=s.ids[:count]
            # Every token emitted by the backend is auditable; uncommitted trailing DELTA tokens never enter policy context.
            r["segments"].append(dict(role="model",event=event,request_id=s.key,policy_version=r["policy_version"],
                adapter_sha256=r["adapter_sha256"],seed=s.seed,input_ids=s.inputs,emitted_ids=s.ids,
                emitted_logprobs=s.probs if logprobs else None,accepted_ids=accepted,sampled_text=visible,
                accepted_text=visible,engine_finish=d.finish_reason,engine_stop=d.stop_reason,
                start=frm,end=frm+count,remaining_before=s.remaining,remaining_after=s.remaining-count,
                context_remaining_after=CONTEXT-len(s.inputs)-count,physical_sampled_tokens=len(s.ids)))
            r["token_ids"].extend(accepted); r["loss_mask"].extend([1]*count)
            if logprobs:r["logprobs"].extend(s.probs[:count])
            r["sampled_tokens"]+=len(s.ids); r["discarded_tokens"]+=len(s.ids)-count
            r["generation"]+=visible;r["scoring_generation"]+=visible
            if r["post_tool_scoring_text"] is not None:r["post_tool_scoring_text"]+=visible
            r["invalid_output_markers"]+=max(0,visible.count(TOOL_STOP)-len(native_requests(visible)[0]))
            if code is not None:
                queue=resuming if idx in held else waiting
                queue.append((idx,code))
            else:
                r["eos_after_pyblock_untriggered"]=eos_after
                finish(idx,event,"error" if r["infra_fault"] else d.finish_reason,d.stop_reason)

        def perform(jobs):
            tick=time.monotonic()
            pending=list(range(len(jobs))); results=[None]*len(jobs); failures=[[] for _ in jobs]
            widths=[]
            for attempt in range(2):
                items=[(held[jobs[j][0]],jobs[j][1]) for j in pending]
                widths.append(len(items))
                try:
                    reply=self.execute_batch(items)
                    require(len(reply)==len(items),"incomplete CPU reply")
                except (OSError,RuntimeError,TimeoutError,ValueError) as exc:
                    reply=[None]*len(items); detail=type(exc).__name__+": "+str(exc)[:160]
                retry=[]
                for j,v in zip(pending,reply,strict=True):
                    if v is not None and v.status in REAL_STATUSES:results[j]=v
                    else:
                        failures[j].append(dict(status=v.status if v is not None else "infra_batch",
                            detail=str(v.error)[:240] if v is not None else detail,**execution_cost(v)))
                        retry.append(j)
                pending=retry
                if not pending:break
            return list(zip(jobs,results,failures)),(tick,time.monotonic()),widths

        batch_intervals=[]
        def receive(result):
            completed,interval,widths=result
            batch_intervals.append(interval)
            phase["sandbox_worker_sum_s"]+=interval[1]-interval[0]
            for width in widths:
                phase[f"tool_batch_width_{width}_calls"]+=1
            for (idx,code),v,failures in completed:
                r=rows[idx]
                if v is None:
                    r["infra_fault"]=dict(failures[-1],attempts=failures,code=code)
                    finish(idx,"infrastructure_fault","error"); continue
                frm=len(r["token_ids"]); remaining=r["max_completion_tokens"]-frm
                try:text,obs=observation(self.tokenizer,v.output,r["generation"])
                except ValueError as exc:
                    fault=dict(status="infra_observation_encoding",detail=str(exc),**execution_cost(v))
                    r["infra_fault"]=dict(fault,code=code,attempts=failures+[fault])
                    finish(idx,"infrastructure_fault","error"); continue
                fits=len(obs)<=remaining; accepted=obs if fits else []
                r["tool_calls"].append(dict(turn=len(r["tool_calls"])+1,code=code,status=v.status,session_id=held[idx].session_id,
                    output=v.output,error=v.error,attempts=failures,output_truncated=v.output_truncated,
                    code_executed=v.status!="session_closed",
                    obs_tokens=len(accepted),planned_obs_tokens=len(obs),budget_exhausted=len(obs)>=remaining,**execution_cost(v)))
                r["segments"].append(dict(role="observation",event="injected" if fits else "observation_does_not_fit",
                    start=frm,end=frm+len(accepted),accepted_ids=accepted,remaining_before=remaining,
                    remaining_after=remaining-len(accepted),context_remaining_after=CONTEXT-len(r["prompt_ids"])-frm-len(accepted)))
                if fits:
                    r["generation"]+=text;r["scoring_generation"]+="\n[tool_output_omitted]\n"+"`"*3+"\n"
                    r["post_tool_scoring_text"]="";r["token_ids"].extend(obs);r["loss_mask"].extend([0]*len(obs))
                    if logprobs:r["logprobs"].extend([0.]*len(obs))
                if len(obs)>=remaining:finish(idx,"observation_budget","length")
                else:
                    if len(r["tool_calls"])==self.max_turns:to_close.add(idx)
                    submit(idx)

        def release(sessions):
            tick=time.monotonic()
            self.close_tool_sessions(sessions)
            return time.monotonic()-tick

        running={}
        closing=set()
        phase["session_close_exposed_wait_s"]=0.
        self._busy=True
        try:
            with ThreadPoolExecutor(max_workers=self.sandbox_workers+1,thread_name_prefix="tir-dispatch") as pool:
                # Warm immutable spare containers during prefill, even after a
                # long optimizer/evaluation interval. This issues no model action.
                warm=getattr(self,"prepare_standby",None)
                hint=pool.submit(warm) if enable_tir and warm else None
                for i in range(len(rows)):submit(i)
                while streams or waiting or resuming or running or to_close:
                    for job in tuple(running):
                        if not job.done():continue
                        op,indices=running.pop(job)
                        result=job.result()
                        if op=="batch":
                            receive(result)
                        else:
                            phase["session_close_wall_s"]+=result
                            phase["session_close_batches"]+=1
                            phase["session_close_count"]+=len(indices)
                            for idx in indices:
                                del held[idx]
                                to_close.remove(idx)
                            closing.clear()
                    if to_close and not closing:
                        indices=tuple(sorted(to_close))
                        closing.update(indices)
                        running[pool.submit(release,[held[i] for i in indices])]=("close",indices)
                    free=self.sandbox_workers-sum(len(ids) for op,ids in running.values() if op=="batch")
                    while free and (resuming or (waiting and len(held)<slot_cap)):
                        jobs=[]
                        while len(jobs)<min(4,free):
                            if resuming:
                                jobs.append(resuming.popleft())
                            elif waiting and len(held)<slot_cap:
                                idx,code=waiting.popleft()
                                held[idx]=sandbox.TrajectorySession()
                                jobs.append((idx,code))
                            else:break
                        phase["lease_reservations_peak"]=max(phase["lease_reservations_peak"],len(held))
                        running[pool.submit(perform,jobs)]=("batch",[idx for idx,_ in jobs])
                        free-=len(jobs)
                    if streams:
                        classes={bool(rows[s.row_index]["tool_calls"]) for s in streams.values()}
                        key="mixed" if len(classes)>1 else "continuation" if True in classes else "first"
                        outstanding=len(streams)
                        tick=time.monotonic(); outlist=runner.step(); elapsed=time.monotonic()-tick
                        # Outstanding includes queued or prefilling requests. Emitting counts only
                        # distinct requests for which the public V1 API delivered sampled tokens.
                        emitting=sum(any(chunk.token_ids for chunk in out.outputs) for out in outlist)
                        phase[key+"_engine_s"]+=elapsed
                        phase["decode_step_wall_s"]+=elapsed
                        phase["outstanding_request_wall_s"]+=elapsed*outstanding
                        phase["emitting_request_wall_s"]+=elapsed*emitting
                        phase["outstanding_requests_peak"]=max(phase["outstanding_requests_peak"],outstanding)
                        phase["emitting_requests_peak"]=max(phase["emitting_requests_peak"],emitting)
                        phase[key+"_engine_steps"]+=1
                        require(outlist or runner.has_unfinished_requests(),"vLLM lost active requests")
                        for out in outlist:request_done(out)
                    elif running:
                        tick=time.monotonic()
                        key="session_close_exposed_wait_s" if all(op=="close" for op,_ in running.values()) else "gpu_waiting_for_tool_s"
                        wait(running,return_when=FIRST_COMPLETED)
                        phase[key]+=time.monotonic()-tick
                    else:
                        require(not (waiting or resuming) or bool(to_close),"persistent session scheduler cannot make progress")
                if hint is not None:
                    try:phase["standby_hint_ack"]=int(hint.result())
                    except (OSError,RuntimeError,EOFError,ValueError):phase["standby_hint_ack"]=0
        finally:
            try:
                if streams:runner.abort_request(list(streams))
            finally:
                try:
                    if held:release(list(held.values()))
                finally:self._busy=False
        for r in rows:
            r["action_tokens"]=sum(r["loss_mask"]);r["observation_tokens"]=len(r["loss_mask"])-r["action_tokens"]
            validate_online_trace(r,policy_version=r["policy_version"],require_logprobs=logprobs)
        if phase["decode_step_wall_s"]:
            phase["outstanding_requests_time_mean"]=phase["outstanding_request_wall_s"]/phase["decode_step_wall_s"]
            phase["emitting_requests_time_mean"]=phase["emitting_request_wall_s"]/phase["decode_step_wall_s"]
        end=0.
        for start,stop in sorted(batch_intervals):
            phase["sandbox_batch_wall_s"]+=max(0.,stop-max(start,end))
            end=max(end,stop)
        self.last_schedule=dict(phase)
        return rows,time.monotonic()-started,phase["sandbox_batch_wall_s"]
