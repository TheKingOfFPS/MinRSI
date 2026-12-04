from rsi_common import digest, require

def score_rows(rows, prompts, golds, verifier=None):
    """Never put observations into the scorer, including a truncated final observation."""
    if verifier is None:
        from score_isolation import evaluate as verifier
    requests=[]
    slots=[]
    for i,row in enumerate(rows):
        if row["infra_fault"] is not None:
            row["score"]={"id":row["id"],"reward":None,"status":"system_fault","reason":"tool_infrastructure_fault"}
            row["post_tool_score"]=None
            row["model_submitted_after_feedback"]=None
            continue
        qid=row["question_id"]
        item=prompts[qid]
        gold=golds[qid]
        require(gold["problem_sha"]==digest(item["problem"]),"Gold/prompt identity mismatch")
        row["post_tool_score"]=None
        row["model_submitted_after_feedback"]=None
        for key,generation in (("score",row["scoring_generation"]),("post_tool_score",row["post_tool_scoring_text"])):
            if generation is None:
                continue
            sid=row["id"] if key=="score" else row["id"]+"::post"
            slots.append((i,key,sid))
            requests.append(dict(gold,problem=item["problem"],id=sid,generation=generation,finish_reason=row["finish_reason"]))
    if not requests:
        return []
    scores,events=verifier(requests)
    for (i,key,sid),score in zip(slots,scores,strict=True):
        require(score["id"]==sid,"verifier response identity mismatch")
        rows[i][key]=score
        if key=="post_tool_score" and score["status"] not in ("truncated","system_fault","ambiguous_output"):
            extraction=score.get("extraction") or {}
            rows[i]["model_submitted_after_feedback"]=bool(str(extraction.get("answer") or "").strip())
    return events


def inspect_batch(rows, qids, k, limits):
    from tir_engine import validate_tool_dispositions
    seen=set()
    for row in rows:
        validate_tool_dispositions(row["tool_calls"])
        key=(row["question_id"],row["draw"])
        require(key not in seen and row["policy_version"]==625,"policy version or duplicate rollout")
        require(len(row["token_ids"])==len(row["loss_mask"])<=limits.get(key[0],3000),"completion budget mismatch")
        require(len(row["prompt_ids"])+len(row["token_ids"])<=4096,"context budget mismatch")
        require(row["prompt_token_sha256"]==digest(row["prompt_ids"]),"prompt identity mismatch")
        require(all(x in (0,1) for x in row["loss_mask"]),"bad action mask")
        seen.add(key)
    require(seen=={(q,d) for q in qids for d in range(k)},"missing or unexpected draw")


def verify_shared_pair(text,tir):
    left,right=text["segments"][0],tir["segments"][0]
    for field in ("id","question_id","draw","seed","policy_version","prompt_ids","max_completion_tokens",
                  "parent_response_sha256","parent_scope"):
        require(text[field]==tir[field], "shared response identity mismatch: "+field)
    require(left["source"]=="vllm_shared_parent" and right["source"]=="shared_parent_projection"
            and left["request_id"]==right["request_id"]
            and left["parent_response_sha256"]==right["parent_response_sha256"]==text["parent_response_sha256"],
            "shared parent source mismatch")
    complete=left["emitted_ids"]
    prefix=right["accepted_ids"]
    require(len(text["segments"])==1 and complete==left["accepted_ids"]==text["token_ids"]
            and text["loss_mask"]==[1]*len(complete) and left["sampled_text"]==left["accepted_text"]==text["generation"]
            and left["physical_sampled_tokens"]==len(complete), "text arm does not preserve the physical full response")
    require(right["emitted_ids"]==prefix==complete[:len(prefix)] and right["sampled_text"]==right["accepted_text"]
            and left["sampled_text"].startswith(right["accepted_text"])
            and right["physical_sampled_tokens"]==0, "TIR parent projection contains a foreign token or suffix")
    require(left["input_ids"]==right["input_ids"]==text["prompt_ids"],"first decoder inputs differ")
    if right["event"]!="native_tool" and tir["infra_fault"] is None:
        require(len(tir["segments"])==1 and not tir["tool_calls"] and text["token_ids"]==tir["token_ids"]
                and text["scoring_generation"]==tir["scoring_generation"],"no-tool projection differs from physical text")
    return len(prefix),len(complete)-len(prefix)


def inspect_segments(row, special_ids):
    ids, mask, prompt = row["token_ids"], row["loss_mask"], row["prompt_ids"]
    limit = row["max_completion_tokens"]
    offset = 0
    for segment in row["segments"]:
        end = segment["end"]
        accepted = segment["accepted_ids"]
        require(segment["start"] == offset and offset <= end <= len(ids)
                and ids[offset:end] == accepted, "trace token attribution differs from committed sequence")
        role = segment["role"]
        require(role in ("model", "observation") and mask[offset:end] == [int(role == "model")] * len(accepted),
                "trace mask differs from token source")
        require(segment["remaining_before"] == limit - offset and segment["remaining_after"] == limit - end
                and segment["context_remaining_after"] == 4096 - len(prompt) - end, "trace budget drift")
        if role == "model":
            require(segment["input_ids"] == prompt + ids[:offset] and segment["emitted_ids"][:len(accepted)] == accepted,
                    "trace continuation differs from actual vLLM input or output")
        else:
            require(special_ids.isdisjoint(accepted), "environment supplied a tokenizer control token")
        offset = end
    require(offset == len(ids), "trace has unattributed completion tokens")


def common_executor_outage(rows):
    requests = [r for r in rows if any(s["event"] == "native_tool" for s in r["segments"])]
    if not requests:
        return None
    identities = set()
    for row in requests:
        fault = row["infra_fault"]
        if not fault:
            return None
        status, detail = fault["status"], fault.get("detail","")
        transport_errors = {"EOFError","ConnectionRefusedError","ConnectionResetError","ConnectionAbortedError",
                            "FileNotFoundError","TimeoutError","BrokenPipeError","PermissionError"}
        if not (status=="infra_startup" or status=="infra_failure" and
                (detail.removeprefix("executor transport ") in transport_errors or detail=="unsafe lock directory")
                or status=="infra_batch" and detail=="RuntimeError: qualified R5 execution backend required"):
            return None
        identities.add((status,detail))
    if len(identities) == 1:
        status,detail = identities.pop()
        return {"status":status,"detail":detail,"affected_requests":len(requests)}
    return None
