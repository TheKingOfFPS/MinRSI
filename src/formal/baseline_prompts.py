"""Native, offline templates for the second batch's frozen math questions."""

FORMAT = r"Please reason step by step, and put your final answer within \boxed{}."
PROMPTS = {'tina':'deepseek_think','deepseek':'deepseek_think',
           'qwen3':'qwen3_thinking','qwen25-7b-base':'plain'}


def render(model_id, question, tokenizer=None):
    if not isinstance(question,str) or not question.strip():
        raise ValueError('empty question')
    style=PROMPTS[model_id]
    if style=='plain':
        return 'Question: '+question+'\nAnswer:'
    messages=[dict(role='user',content=question+'\n\n'+FORMAT)]
    extra={'enable_thinking':True} if style=='qwen3_thinking' else {}
    prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**extra)
    if style=='deepseek_think':
        if not prompt.endswith('<think>\n'):
            if prompt.rstrip().endswith('<think>'):
                prompt=prompt.rstrip()+'\n'
            else:
                prompt+='<think>\n'
    elif '</think>' in prompt[prompt.rfind('<|im_start|>assistant'):]:
        raise ValueError('Qwen3 thinking template prepends a completed reasoning block')
    if question not in prompt:
        raise ValueError('native rendering changed the question')
    return prompt


def encode(model_id, question, tokenizer):
    ids=tokenizer.encode(render(model_id,question,tokenizer),add_special_tokens=False)
    cap=min(3000,4096-len(ids))
    if not ids or cap<=0:
        raise ValueError('native prompt cannot fit the frozen context')
    return ids,cap
