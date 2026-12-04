"""Native TIR over exact sampled action prefixes and separately attributed observations."""
from __future__ import annotations

import copy
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from rsi_common import CONTEXT, EOS, MAX_COMPLETION, MODEL, PROMPT, ROOT, STOP, TOKENIZER, digest, require
import sandbox
from sandbox import DEFAULT_MAX_WORKERS, DEFAULT_TIMEOUT_S, TrajectorySession

TOOL_STOP = "`" * 3 + "output"
FENCE_LINE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)$", re.ASCII)
REAL_STATUSES = frozenset(("ok", "error", "timeout", "limit", "session_closed"))
AFTER_LIMIT_PROTOCOL = "verified_resource_closure_v1"

def validate_tool_dispositions(calls):
    closed_by = None
    for call in calls:
        closed = call["status"] == "session_closed"
        require(closed == (closed_by is not None) and call.get("code_executed", True) == (not closed),
                "tool execution disposition disagrees with the trusted prior resource receipt")
        if closed:
            require(call["error"] == closed_by, "incorrect session closure cause")
        elif call["status"] in ("timeout", "limit"):
            closed_by = call["status"]


def execution_cost(result):
    return {name: getattr(result, name, None) for name in (
        "elapsed_ms", "cpu_seconds", "peak_rss_kib",
        "container_cpu_seconds", "container_memory_peak_bytes", "container_wall_ms",
    )}


def native_requests(text, *, first_only=False):
    """Recognise complete Python fences followed by a separate output header in one action."""
    opened = None
    candidate = None
    offset = 0
    calls = []
    for match in re.finditer(r"[^\n]*(?:\n|$)", text):
        line = match[0]
        if not line:
            break
        body = line.rstrip("\r\n")
        header = FENCE_LINE.fullmatch(body)
        if opened is not None:
            mark, language, start = opened
            if header and header[1][0] == mark[0] and len(header[1]) >= len(mark) and not header[2].strip():
                candidate = text[start:offset] if mark == "`" * 3 and language == "python" else None
                opened = None
        elif header:
            mark, tag = header.groups()
            tag = tag.strip()
            # Commit the header terminator as a model action. Its language tag is
            # known without inspecting any subsequently predicted tool output.
            if (candidate and candidate.strip() and mark == "`" * 3 and tag == "output"
                    and body.lstrip(" ") == TOOL_STOP and line.endswith("\n")):
                calls.append((candidate, offset + len(line)))
                if first_only:
                    return calls, False
            candidate = None
            opened = (mark, tag if body.lstrip(" ").rstrip(" \t") == mark+tag else "", offset + len(line))
        elif body.strip():
            candidate = None
        offset += len(line)
    return calls, bool(candidate and candidate.strip())


def observation(tokenizer, result, action_suffix):
    """Protect transcript structure, retaining original bounded output separately in the receipt."""
    body = re.sub(r"`{3,}", lambda m: r"\u0060" * len(m[0]), result)
    for value in sorted(tokenizer.all_special_tokens, key=len, reverse=True):
        if value and value in body:
            escaped = "\\u%04x" % ord(value[0])
            body = body.replace(value, escaped + value[1:])
    body = "".join(c if c in "\n\t" or c.isprintable() else "\\u%04x" % ord(c) for c in body)
    prefix = "" if action_suffix.endswith("\n") else "\n"
    text = prefix + body + "\n" + "`" * 3 + "\n"
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if set(ids).intersection(tokenizer.all_special_ids) or decode_ids(tokenizer, ids, False) != text:
        raise ValueError("observation token encoding is not literal")
    return text, ids


def decode_ids(tokenizer, ids, skip_special):
    return tokenizer.decode(ids, skip_special_tokens=skip_special, clean_up_tokenization_spaces=False)


def marker_boundary(tokenizer, ids, text, end):
    """Keep whole sampled tokens. Only horizontal spacing or a single newline may straddle a header."""
    lo, hi = 1, len(ids)
    while lo < hi:
        k = (lo + hi) // 2
        if len(decode_ids(tokenizer, ids[:k], True)) < end:
            lo = k + 1
        else:
            hi = k
    prefix = decode_ids(tokenizer, ids[:lo], True)
    if (not prefix.startswith(text[:end]) or not text.startswith(prefix)
            or not re.fullmatch(r"[ \t]*(?:\r?\n)?", prefix[end:])
            or any(i in tokenizer.all_special_ids for i in ids[:lo])):
        raise ValueError("tool boundary crosses substantive or special model token")
    return lo, prefix


@dataclass(frozen=True)
class ModelAction:
    ids: tuple
    text: str
    event: str
    code: str | None
    error: str | None
    eos_after_code: bool
    invalid_markers: int
    suppressed: int


def project_action(tokenizer, ids, text, finish, reason, *, tool, at_cap=False):
    eos = finish == "stop" and (reason in EOS or (reason is None and bool(ids) and ids[-1] in EOS))
    event = "eos" if eos else {"length":"model_budget", "stop":"ordinary_stop"}.get(finish,"unexpected_engine_finish")
    requests, pending = native_requests(text, first_only=tool and not at_cap)
    if event == "unexpected_engine_finish":
        return ModelAction(tuple() if tool else tuple(ids), "" if tool else text, event, None, str(finish), False, 0, 0)
    if tool and not at_cap and requests:
        code,end = requests[0]
        try:
            count, visible = marker_boundary(tokenizer, ids, text, end)
        except ValueError as exc:
            return ModelAction(tuple(), "", "infra_token_alignment", None, str(exc), False, 0, 0)
        return ModelAction(tuple(ids[:count]), visible, "native_tool", code, None, False,
                           max(0, visible.count(TOOL_STOP)-1), 0)
    return ModelAction(tuple(ids), text, event, None, None, eos and pending,
                       max(0, text.count(TOOL_STOP)-len(requests)), len(requests) if at_cap else 0)


@dataclass(frozen=True)
class SharedFirstResponse:
    request_identity: str
    response_sha256: str
    request_id: str
    action: ModelAction
    finish: str
    stop: str | int | None
    logprobs: tuple | None


def request_identity(row, scope, temperature, top_p, logprobs):
    return digest([scope, row["id"], row["question_id"], row["draw"], row["policy_version"],
                   row["seed"], digest(row["prompt_ids"]), row["max_completion_tokens"],
                   1, float(temperature), float(top_p), -1, STOP, EOS, False, bool(logprobs)])


def response_digest(identity, request_id, ids, text, finish, stop, logprobs):
    return digest([identity, request_id, ids, text, finish, stop, logprobs])


class TIRGenerationEngine:
    def __init__(
        self,
        gpu: str,
        *,
        allow_lora: bool,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        max_turns: int = 4,
        sandbox_workers: int = DEFAULT_MAX_WORKERS,
        sandbox_timeout_s: float = DEFAULT_TIMEOUT_S,
    ):
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        mpath = str(Path(model_path)) if model_path is not None else str(ROOT / MODEL)
        tpath = str(Path(tokenizer_path)) if tokenizer_path is not None else str(ROOT / TOKENIZER)
        self.tokenizer = AutoTokenizer.from_pretrained(tpath, local_files_only=True)
        require(
            [self.tokenizer.convert_ids_to_tokens(i) for i in EOS] == ["<|endoftext|>", "<|im_end|>"],
            "effective tokenizer EOS mismatch",
        )
        self.gpu = gpu
        self.LoraRequest = LoRARequest
        self.adapter = None
        self.max_turns = max_turns
        self.sandbox_workers = sandbox_workers
        self.sandbox_timeout_s = sandbox_timeout_s

        tick = time.monotonic()
        self.llm = LLM(
            model=mpath,
            tokenizer=tpath,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=CONTEXT,
            max_num_seqs=128,
            max_num_batched_tokens=16384,
            kv_cache_memory_bytes=12 * 1024**3,
            enable_prefix_caching=False,
            generation_config="vllm",
            enforce_eager=os.environ.get("RSI_FORCE_EAGER") == "1",
            enable_lora=allow_lora,
            max_lora_rank=32,
            max_loras=1,
        )
        self.init_seconds = time.monotonic() - tick

    def encode(self, problem: str, max_new_tokens: int) -> list[int]:
        ids = self.tokenizer.encode(PROMPT.format(problem=problem), add_special_tokens=False)
        require(
            ids and len(ids) + max_new_tokens <= CONTEXT,
            f"prompt would exceed context: {len(ids)}+{max_new_tokens}",
        )
        return ids

    def load_adapter(self, version: int, path: str | Path) -> float:
        tick = time.monotonic()
        path = Path(path).resolve()
        if self.adapter is not None and hasattr(self.llm.llm_engine, "remove_lora"):
            self.llm.llm_engine.remove_lora(self.adapter.lora_int_id)
        self.adapter = self.LoraRequest(f"rsi-tir-{version}", version + 1, str(path))
        inserted = self.llm.llm_engine.add_lora(self.adapter)
        require(inserted is not False, f"vLLM refused adapter identity {version}")
        available = self.llm.llm_engine.list_loras()
        require(version + 1 in available, "vLLM did not report the requested adapter")
        return time.monotonic() - tick

    def execute_batch(self, items):
        if getattr(sandbox, "R5_EXECUTOR_PROTOCOL", None) != 3:
            raise RuntimeError("qualified persistent execution backend required")
        # Only successful, authenticated broker receipts enter session.calls. The
        # broker has already destroyed the interpreter on either of these results.
        pending = []
        results = [None] * len(items)
        for index, (session, code) in enumerate(items):
            cause = session.calls[-1] if session.calls else None
            if cause in ("timeout", "limit"):
                limit = "time limit" if cause == "timeout" else "output limit"
                results[index] = sandbox.ExecutionResult("session_closed",
                    f"SessionClosedError: this Python session ended after the previous {limit}.",
                    cause, 0)
            else:
                pending.append((index, (session, code)))
        if pending:
            replies = sandbox.run_batch([item for _, item in pending],
                max_workers=self.sandbox_workers, timeout_s=self.sandbox_timeout_s)
            for (index, _), reply in zip(pending, replies, strict=True):
                results[index] = reply
        return results

    def close_tool_sessions(self, sessions):
        sandbox.close_sessions(sessions)

    def shared_first_responses(self, text_rows, *, parent_scope):
        """Verify the committed text response and return only the admissible branch actions."""
        result = {}
        for row in text_rows:
            key = (row["question_id"], row["draw"])
            require(key not in result and len(row["segments"]) == 1 and not row["tool_calls"],
                    "ambiguous parent row")
            seg, ids, text = row["segments"][0], row["token_ids"], row["generation"]
            require(row["parent_scope"] == parent_scope and seg["source"] == "vllm_shared_parent"
                    and seg["start"] == 0 and seg["end"] == len(ids)
                    and seg["input_ids"] == row["prompt_ids"] and seg["seed"] == row["seed"]
                    and seg["remaining_before"] == row["max_completion_tokens"]
                    and seg["sampled_text"] == seg["accepted_text"] == text
                    and seg["emitted_ids"] == seg["accepted_ids"] == ids and row["loss_mask"] == [1]*len(ids)
                    and ("error" if row["infra_fault"] else seg["engine_finish"]) == row["finish_reason"]
                    and seg["engine_stop"] == row["stop_reason"],
                    "parent is not the full original text response")
            cfg = row["sampling_config"]
            identity = request_identity(row, parent_scope, cfg["temperature"], cfg["top_p"], row["logprobs"] is not None)
            fingerprint = response_digest(identity, seg["request_id"], ids, text, seg["engine_finish"],
                                          seg["engine_stop"], row["logprobs"])
            require(fingerprint == row["parent_response_sha256"] == seg["parent_response_sha256"],
                    "parent response identity mismatch")
            action = project_action(self.tokenizer, ids, text, seg["engine_finish"], seg["engine_stop"], tool=True)
            branched = action.code is not None or action.error is not None
            values = row["logprobs"]
            result[key] = SharedFirstResponse(identity, fingerprint, seg["request_id"], action,
                "native_boundary" if branched else seg["engine_finish"], None if branched else seg["engine_stop"],
                tuple(values[:len(action.ids)]) if values is not None else None)
        return MappingProxyType(result)

    def generate(self, prompts, samples, **options):
        """Preserve the physical shared first batch. Bound only trajectories requiring interpreters."""
        prompts=list(prompts)
        first=options.get("first_responses")
        start=options.get("draw_start",0)
        keys=[(q["id"],d) for q in prompts for d in range(start,start+samples)]
        require(len(keys)==len(set(keys)), "duplicate TIR rollout")
        if first is not None:
            require(set(first)==set(keys),"invalid shared first-response batch")
        cap=getattr(sandbox,"MAX_LIVE_SESSIONS",4)
        if not options.get("enable_tir",True):
            waves=[keys]
        else:
            called=[k for k in keys if first is None or first[k].action.code is not None]
            idle=[k for k in keys if first is not None and first[k].action.code is None]
            waves=([idle] if idle else [])+[called[j:j+cap] for j in range(0,len(called),cap)]
        by_key={}; gpu_seconds=cpu_seconds=0.; gpu_calls=0
        tick=time.monotonic()
        for wave in waves:
            selected=set(wave); requested={q for q,_ in selected}
            group=[q for q in prompts if q["id"] in requested]
            opts=dict(options)
            if first is not None:opts["first_responses"]={k:first[k] for k in wave}
            owned={}
            try:
                batch,_,cpu=self._generate_wave(group,samples,selected=selected,owned=owned,**opts)
            finally:
                if owned:self.close_tool_sessions(list(owned.values()))
            by_key.update({(r["question_id"],r["draw"]):r for r in batch})
            gpu_seconds+=self.last_vllm_wall_s;gpu_calls+=self.last_vllm_calls;cpu_seconds+=cpu
        self.last_vllm_wall_s=gpu_seconds;self.last_vllm_calls=gpu_calls
        return [by_key[k] for k in keys],time.monotonic()-tick,cpu_seconds

    def _generate_wave(
        self, prompts, samples, *, generation, step, label, max_tokens=MAX_COMPLETION,
        temperature=1.0, top_p=1.0, logprobs=False, use_adapter=True, seed_scope=None,
        completion_limits=None, enable_tir=True, draw_start=0, parent_scope=None, first_responses=None,selected,owned,archive_bindings=None,
    ):
        from vllm import SamplingParams

        started = time.monotonic()
        sandbox_seconds = 0.0
        adapter = self.adapter if use_adapter else None
        require(0 < max_tokens <= MAX_COMPLETION and samples > 0 and draw_start >= 0, "invalid decode limits")
        if parent_scope is not None or first_responses is not None:
            require(isinstance(parent_scope,str) and bool(re.fullmatch(r"[0-9a-f]{64}",parent_scope))
                    and (first_responses is not None) == enable_tir and self.max_turns > 0,
                    "shared generation requires a scoped ordinary parent or a validated TIR projection")
        self.last_vllm_wall_s = 0.0
        self.last_vllm_calls = 0
        rows, sessions = [], []
        for prompt in prompts:
            qid = prompt["id"]
            limit = (completion_limits or {}).get(qid, max_tokens)
            require(0 < limit <= max_tokens, "invalid question completion limit")
            prefix = self.encode(prompt["problem"], limit)
            for draw in range(draw_start, draw_start + samples):
                if (qid,draw) not in selected:continue
                seed = int(digest([20261124 if seed_scope is None else seed_scope, qid, draw])[:8], 16)
                identifier = f"{qid}::{generation}:{step}:{label}:{draw}"
                if archive_bindings is not None:
                    binding = archive_bindings[(qid, draw)]
                    require(binding["prompt_ids"] == prefix and binding["limit"] == limit,
                            "archived parent context changed")
                    seed, identifier = binding["seed"], binding["id"]
                rows.append(dict(
                    id=identifier, question_id=qid, draw=draw, seed=seed,
                    policy_version=adapter.lora_int_id - 1 if adapter else 0,
                    prompt_ids=prefix, prompt_tokens=len(prefix), prompt_token_sha256=digest(prefix),
                    max_completion_tokens=limit, token_ids=[], loss_mask=[], logprobs=[] if logprobs else None,
                    generation="", scoring_generation="", post_tool_scoring_text=None, tool_calls=[],
                    segments=[], finish_reason=None, stop_reason=None, termination=None, infra_fault=None,
                    eos_after_pyblock_untriggered=False, sampled_tokens=0, discarded_tokens=0,
                    invalid_output_markers=0, round_limit_requests=0,
                    parent_scope=parent_scope, parent_response_sha256=None,
                    sampling_config=dict(temperature=temperature, top_p=top_p),
                ))
                sessions.append(TrajectorySession())

        active = list(range(len(rows)))
        if first_responses is not None:
            require(set(first_responses)=={(r["question_id"],r["draw"]) for r in rows},
                    "shared response batch identities differ")
        reuse = first_responses is not None
        while active:
            inputs, params = [], []
            for i in active:
                r = rows[i]
                ids = r["prompt_ids"] + r["token_ids"]
                rem = r["max_completion_tokens"] - len(r["token_ids"])
                require(rem > 0 and len(ids) + rem <= CONTEXT, "invalid continuation budget")
                turn = len(r["tool_calls"])
                seed = r["seed"] if turn == 0 else int(digest([r["seed"], "continuation", turn])[:8], 16)
                inputs.append({"prompt_token_ids": ids})
                # Use the identical native text decoder in both arms. Discard uncommitted suffix
                # tokens after the first tool request; these are useful pure-text counterfactuals.
                params.append(SamplingParams(n=1, temperature=temperature, top_p=top_p, top_k=-1,
                    max_tokens=rem, stop=STOP, stop_token_ids=EOS, seed=seed,
                    include_stop_str_in_output=False, logprobs=1 if logprobs else None))
            if reuse:
                outputs = [first_responses[(rows[i]["question_id"], rows[i]["draw"])] for i in active]
            else:
                tick = time.monotonic()
                outputs = self.llm.generate(inputs, params, lora_request=adapter, use_tqdm=False)
                self.last_vllm_wall_s += time.monotonic() - tick
                self.last_vllm_calls += 1
            pending = []
            for i, inp, par, out in zip(active, inputs, params, outputs, strict=True):
                r = rows[i]
                if reuse:
                    require(isinstance(out, SharedFirstResponse) and
                            out.request_identity == request_identity(r,parent_scope,temperature,top_p,logprobs),
                            "shared response request differs from this generation")
                    action = out.action
                    ids, sampled_text = list(action.ids), action.text
                    engine_finish, reason = out.finish, out.stop
                    req_id, values = out.request_id, out.logprobs
                    source, physical = "shared_parent_projection", 0
                    r["parent_response_sha256"] = out.response_sha256
                else:
                    require(list(out.prompt_token_ids) == inp["prompt_token_ids"] and len(out.outputs) == 1,
                            "vLLM input identity changed")
                    resp = out.outputs[0]
                    ids = list(resp.token_ids)
                    require(len(ids) <= par.max_tokens and resp.index == 0, "vLLM draw mismatch")
                    sampled_text, engine_finish, reason = resp.text, resp.finish_reason, resp.stop_reason
                    req_id = getattr(out, "request_id", None)
                    values = ([lp[tok].logprob for lp,tok in zip(resp.logprobs, ids, strict=True)]
                              if logprobs else None)
                    action = project_action(self.tokenizer, ids, sampled_text, engine_finish, reason, tool=enable_tir,
                                            at_cap=enable_tir and len(r["tool_calls"]) >= self.max_turns)
                    source, physical = "vllm", len(ids)
                    if parent_scope is not None and not enable_tir:
                        require(isinstance(req_id,str) and req_id, "missing actual vLLM parent request ID")
                        identity = request_identity(r, parent_scope, temperature, top_p, logprobs)
                        r["parent_response_sha256"] = response_digest(
                            identity,req_id,ids,sampled_text,engine_finish,reason,values)
                        source = "vllm_shared_parent"
                count, visible, code = len(action.ids), action.text, action.code
                if action.error is not None:
                    status = "infra_engine_finish" if action.event=="unexpected_engine_finish" else action.event
                    r["infra_fault"] = dict(status=status, detail=action.error)
                r["round_limit_requests"] += action.suppressed
                r["invalid_output_markers"] += action.invalid_markers
                offset = len(r["token_ids"])
                r["segments"].append(dict(role="model", start=offset, end=offset+count,
                    input_ids=inp["prompt_token_ids"], emitted_ids=ids, accepted_ids=list(action.ids),
                    engine_finish=engine_finish, engine_stop=reason, event=action.event,
                    request_id=req_id, source=source, physical_sampled_tokens=physical,
                    parent_response_sha256=r["parent_response_sha256"] if offset==0 else None,
                    seed=par.seed, remaining_before=par.max_tokens, remaining_after=par.max_tokens-count,
                    context_remaining_after=CONTEXT-len(inp["prompt_token_ids"])-count,
                    invalid_output_markers=action.invalid_markers, limit_suppressed=bool(action.suppressed),
                    sampled_text=sampled_text, accepted_text=visible))
                r["token_ids"].extend(action.ids)
                r["loss_mask"].extend([1] * count)
                if logprobs:
                    require(len(values) >= count, "log probability length mismatch")
                    r["logprobs"].extend(values[:count])
                r["sampled_tokens"] += physical
                r["discarded_tokens"] += (len(ids)-count) if not reuse else 0
                r["generation"] += visible
                r["scoring_generation"] += visible
                if r["post_tool_scoring_text"] is not None:
                    r["post_tool_scoring_text"] += visible
                if code is None:
                    r["finish_reason"] = "error" if r["infra_fault"] else engine_finish
                    r["stop_reason"] = reason
                    r["termination"] = action.event
                    r["eos_after_pyblock_untriggered"] = action.eos_after_code
                    if i in owned:
                        self.close_tool_sessions([owned[i]])
                        del owned[i]
                else:
                    pending.append((i, code))
                    owned[i]=sessions[i]
            reuse = False

            active = []
            if not pending:
                continue
            begun = time.monotonic()
            # Retries share the persistent session UUID and prior turn number. The
            # executor returns the cached response when the first transaction committed.
            attempts = {i: [] for i, _ in pending}
            for attempt in range(2):
                items = [(copy.deepcopy(sessions[i]), code) for i, code in pending]
                try:
                    results = self.execute_batch(items)
                    require(len(results) == len(items), "tool result count mismatch")
                except (OSError, RuntimeError, ValueError, TimeoutError) as error:
                    results = [None] * len(items)
                    batch_error = type(error).__name__ + ": " + str(error)[:160]
                retry = []
                for (i, code), (session, _), res in zip(pending, items, results, strict=True):
                    r = rows[i]
                    status = res.status if res is not None else "infra_batch"
                    if status not in REAL_STATUSES:
                        failure = {"status": status if status.startswith("infra_") else "infra_protocol",
                                   "detail": batch_error if res is None else str(res.error)[:240],
                                   **execution_cost(res)}
                        attempts[i].append(failure)
                        if attempt == 0:
                            retry.append((i, code))
                        else:
                            r["infra_fault"] = dict(failure, attempts=attempts[i], code=code)
                            r["termination"] = "infrastructure_fault"
                            r["finish_reason"] = "error"
                        continue

                    sessions[i] = session
                    try:
                        rendered, obs_ids = observation(self.tokenizer, res.output, r["generation"])
                    except ValueError as error:
                        failure = dict(status="infra_observation_encoding", detail=str(error),
                                       executor_status=status, **execution_cost(res))
                        r["infra_fault"] = dict(failure, code=code, attempts=attempts[i]+[failure])
                        r["finish_reason"], r["termination"] = "error", "infrastructure_fault"
                        continue
                    remaining = r["max_completion_tokens"] - len(r["token_ids"])
                    # Never leave an incomplete environment frame in the next context.
                    fits = len(obs_ids) <= remaining
                    accepted = obs_ids if fits else []
                    r["tool_calls"].append(dict(turn=len(r["tool_calls"])+1, code=code, status=status,
                        session_id=session.session_id, code_executed=status!="session_closed",
                        output=res.output, error=res.error,
                        obs_tokens=len(accepted), planned_obs_tokens=len(obs_ids),
                        attempts=attempts[i], budget_exhausted=len(obs_ids) >= remaining,
                        output_truncated=getattr(res, "output_truncated", None),
                        **execution_cost(res)))
                    begin = len(r["token_ids"])
                    r["segments"].append(dict(role="observation", start=begin, end=begin+len(accepted),
                        event="injected" if fits else "observation_does_not_fit", accepted_ids=accepted,
                        remaining_before=remaining, remaining_after=remaining-len(accepted),
                        context_remaining_after=CONTEXT-r["prompt_tokens"]-begin-len(accepted)))
                    if fits:
                        r["token_ids"].extend(accepted)
                        r["loss_mask"].extend([0]*len(accepted))
                        if logprobs:
                            r["logprobs"].extend([0.0]*len(accepted))
                        r["generation"] += rendered
                        r["scoring_generation"] += "\n[tool_output_omitted]\n" + "`"*3 + "\n"
                        r["post_tool_scoring_text"] = ""
                    if len(obs_ids) >= remaining:
                        r["finish_reason"] = "length"
                        r["termination"] = "observation_budget"
                    else:
                        active.append(i)
                pending = retry
                if not pending:
                    break
            sandbox_seconds += time.monotonic() - begun
        for r in rows:
            n = len(r["token_ids"])
            require(n == len(r["loss_mask"]) and (not logprobs or len(r["logprobs"]) == n),
                    "token/source lengths disagree")
            r["action_tokens"] = sum(r["loss_mask"])
            r["observation_tokens"] = n - r["action_tokens"]
        return rows, time.monotonic() - started, sandbox_seconds
