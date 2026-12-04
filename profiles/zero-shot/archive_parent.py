from rsi_common import CONTEXT, digest, require
from tir_engine import request_identity,response_digest

def parent_row(r, prompt_ids, scope, cert, temperature, limit, base_seed):
    n, d = len(r["token_ids"]), r["draw"]
    require(r["prompt_tokens"] == len(prompt_ids) and r["prompt_token_sha256"] == digest(prompt_ids)
            and r["max_completion_tokens"] == limit and n <= limit and n+len(prompt_ids) <= CONTEXT,
            "physical archived prompt or budget changed")
    require(r["seed"] == base_seed and r["finish_reason"] in ("stop","length") 
            and (r["logprobs"] is None or len(r["logprobs"]) == n), "unverified stored sampling metadata")
    # vLLM V1 Fan-out clones the group seed plus each child's draw index.
    seed = base_seed + d
    stable_response_id = "archived:" + digest([cert["sha256"], r["id"]])
    p = {**r, "seed": seed, "prompt_ids": prompt_ids, "loss_mask": [1]*n, "sampling_config": {"temperature":temperature,"top_p":1.},
         "scoring_generation":r["generation"], "post_tool_scoring_text":None, "post_tool_score":None,
         "model_submitted_after_feedback":None, "tool_calls":[], "infra_fault":None, "parent_scope":scope,
         "sampled_tokens":n, "discarded_tokens":0, "action_tokens":n, "observation_tokens":0,
         "archive": {"sha256":cert["sha256"], "source_row":r["id"], "recorded_group_seed":r["seed"],
                     "response_id_kind":"content-bound archive identifier; runtime request ID was not persisted"},
         "termination":"model_budget" if r["finish_reason"]=="length" else "archived_text_stop"}
    req = request_identity(p,scope,temperature,1.,r["logprobs"] is not None)
    h = response_digest(req,stable_response_id,r["token_ids"],r["generation"],r["finish_reason"],r["stop_reason"],r["logprobs"])
    p["parent_response_sha256"] = h
    p["segments"] = [dict(role="model", start=0, end=n, source="vllm_shared_parent", seed=seed,
        request_id=stable_response_id, parent_response_sha256=h, input_ids=prompt_ids, emitted_ids=r["token_ids"],
        accepted_ids=r["token_ids"], sampled_text=r["generation"], accepted_text=r["generation"],
        engine_finish=r["finish_reason"], engine_stop=r["stop_reason"], event="archived_text",
        remaining_before=limit, remaining_after=limit-n, context_remaining_after=CONTEXT-len(prompt_ids)-n,
        physical_sampled_tokens=n)]
    return p


def effective_seed(row, q, g, suite, diag, entropy):
    family_scopes={"unified5292":[g,g*125,"unified"],"passk48":[diag["sample_seed"],"diagnostic"],
                   "panel128":[entropy["shared_seed"],"rsi-entropy-v1-k8"]}
    expected=int(digest([*family_scopes[suite],q])[:8],16)
    require(row["seed"] == expected, f"archived group seed protocol differs for {suite} generation {g}")
    return expected
