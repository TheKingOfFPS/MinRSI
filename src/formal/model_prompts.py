"""Exact historically evaluated renderers. This module never loads a model."""
COT_SYSTEM = r"Please reason step by step, and put your final answer within \boxed{}."
TIR_SYSTEM = r"Please integrate natural language reasoning with programs to solve the problem above, and put your final answer within \boxed{}."
PROMPTS = {
    "base": "plain", "official_cot": "chat_cot", "official_tir": "chat_tir",
    "oat_zero": "chat_cot", "text_r14": "plain",
}


def render(model_id, question, tokenizer=None):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("empty problem")
    style = PROMPTS[model_id]
    if style == "plain":
        return "Question: " + question + "\nAnswer:"
    system = TIR_SYSTEM if style == "chat_tir" else COT_SYSTEM
    expected = ("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n"
                + question + "<|im_end|>\n<|im_start|>assistant\n")
    if tokenizer is not None:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        if tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) != expected:
            raise ValueError("loaded tokenizer rendered a different system or user template")
    return expected


def encode(model_id, question, tokenizer):
    rendered = render(model_id, question, tokenizer)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    cap = min(3000, 4096 - len(ids))
    if cap <= 0:
        raise ValueError("complete prompt leaves no generation context")
    return ids, cap
