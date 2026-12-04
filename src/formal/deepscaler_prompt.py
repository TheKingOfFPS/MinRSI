def native_encode(key,problem,tok):
    body=problem+" "+r"Let's think step by step and output the final answer within \boxed{}."
    messages=[{'role':'user','content':body}]
    ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True).input_ids
    rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    assert body in rendered and ids==tok.encode(rendered,add_special_tokens=False)
    return ids,min(3000,4096-len(ids))
