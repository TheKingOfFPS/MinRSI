import re
import tir_engine
from rsi_common import CONTEXT, EOS, MAX_COMPLETION, digest, require
from tir_engine import ModelAction, TIRGenerationEngine, decode_ids, marker_boundary, native_requests, validate_tool_dispositions
SYSTEM = r"Please integrate natural language reasoning with programs to solve the problem above, and put your final answer within \boxed{}."
FENCE = chr(96) * 3
OUTPUT = FENCE + "output"
STOP = ["</s>", "<|im_end|>", "<|endoftext|>", "\n\n---", OUTPUT]
ORIGINAL_PROJECTION = tir_engine.project_action
ORIGINAL_OBSERVATION = tir_engine.observation
MASKED_OUTPUT = "\n[tool_output_omitted]\n" + FENCE + "\n"

def apply_template(tokenizer, problem):
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem}],
        tokenize=False, add_generation_prompt=True,
    )
    expected = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + problem + "<|im_end|>\n<|im_start|>assistant\n"
    require(rendered == expected, "official chat template differs")
    return tokenizer.encode(rendered, add_special_tokens=False)


def program_at_end(text):
    prefix = text.rstrip()
    calls, _ = native_requests(prefix + "\n" + OUTPUT + "\n", first_only=False)
    if calls and calls[-1][1] == len(prefix) + len(OUTPUT) + 2:
        return calls[-1][0]
    return None


def official_project(tokenizer, ids, text, finish, reason, *, tool, at_cap):
    plain = ORIGINAL_PROJECTION(tokenizer, ids, text, finish, reason, tool=False)
    if not tool or finish != "stop":
        return plain
    code = program_at_end(text)
    if not code or (reason != OUTPUT and r"\boxed{" in text):
        return plain
    if at_cap:
        return ModelAction(plain.ids, plain.text, plain.event, None, None, False, plain.invalid_markers, 1)

    decoded = decode_ids(tokenizer, ids, True)
    if reason == OUTPUT and decoded.startswith(text):
        i = decoded.find(OUTPUT, len(text))
        if i >= 0 and not decoded[len(text):i].strip():
            try:
                count, accepted = marker_boundary(tokenizer, ids, decoded, i + len(OUTPUT))
            except ValueError as exc:
                return ModelAction((), "", "infra_token_alignment", None, str(exc), False, 0, 0)
            return ModelAction(tuple(ids[:count]), accepted, "native_tool", code, None, False, 0, 0)

    end = len(ids)
    if reason in EOS or reason is None:
        while end and ids[end - 1] in EOS:
            end -= 1
    visible = decode_ids(tokenizer, ids[:end], True)
    if visible.rstrip() != text.rstrip():
        return ModelAction((), "", "infra_token_alignment", None, "official tool stop could not align", False, 0, 0)
    return ModelAction(tuple(ids[:end]), visible, "native_tool", code, None, False, 0, 0)


def header_in_action(text):
    return text.rstrip().endswith(OUTPUT)


def official_observation(tokenizer, result, action_suffix):
    if header_in_action(action_suffix):
        return ORIGINAL_OBSERVATION(tokenizer, result.strip(), action_suffix)
    body, _ = ORIGINAL_OBSERVATION(tokenizer, result.strip(), "\n")
    rendered = ("" if action_suffix.endswith("\n") else "\n") + OUTPUT + "\n" + body
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    require(not set(ids).intersection(tokenizer.all_special_ids) and decode_ids(tokenizer, ids, False) == rendered,
            "unsafe tool output frame")
    return rendered, ids


def project_for_scorer(row):
    previous = ""
    pieces = []
    final_after_tool = None
    for s in row["segments"]:
        if s["role"] == "model":
            previous = s["accepted_text"]
            pieces.append(previous)
            if final_after_tool is not None:
                final_after_tool += previous
        elif s["event"] == "injected":
            pieces.append(("" if header_in_action(previous) else "\n" + OUTPUT) + MASKED_OUTPUT)
            final_after_tool = ""
    row["scoring_generation"] = "".join(pieces)
    row["post_tool_scoring_text"] = final_after_tool


def validate_row(r, ids_hash, limit, entropy):
    validate_tool_dispositions(r["tool_calls"])
    total = len(r["token_ids"])
    require(r["policy_version"] == 0 and r["prompt_token_sha256"] == ids_hash and len(r["prompt_ids"]) + total <= CONTEXT
            and total == len(r["loss_mask"]) <= r["max_completion_tokens"] == limit <= MAX_COMPLETION
            and len(r["tool_calls"]) <= 4 and set(r["loss_mask"]) <= {0, 1}
            and (not entropy or len(r["logprobs"]) == total), "response attribution or budget differs")
    prefix = list(r["prompt_ids"])
    index = 0
    for s in r["segments"]:
        end = s["end"]
        require(s["start"] == index and s["accepted_ids"] == r["token_ids"][index:end], "segment coverage differs")
        if s["role"] == "model":
            require(s["input_ids"] == prefix and r["loss_mask"][index:end] == [1] * (end - index),
                    "model context/source attribution differs")
        else:
            require(r["loss_mask"][index:end] == [0] * (end - index), "tool output credited to policy")
        prefix.extend(s["accepted_ids"])
        index = end
    require(index == total, "unaccounted response tokens")
