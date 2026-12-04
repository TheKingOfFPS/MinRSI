import json, hashlib, math
from rsi_common import require

def pdigest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def row_key(row):return row['canonical_id'],row['mode'],row['draw']


def check(r,j,identity,run):
    require(row_key(r)==row_key(j) and r['model_id']==j['model'] and r['run_id']==run and r['batch_identity']==identity,'wrong trajectory identity')
    require(r['seed']==j['seed'] and r['max_completion_tokens']==j['max_tokens'] and r['question_id']==j['canonical_id'],'wrong seed, question or budget')
    require(r['prompt_token_sha256']==pdigest(r['prompt_ids'])==j['expected_prompt_token_sha256'] and len(r['prompt_ids'])==j['input_tokens'],'wrong actual input')
    require(len(r['token_ids'])==len(r['loss_mask'])<=j['max_tokens'] and r['sampling_config']['temperature']==j['temperature'] and r['sampling_config']['top_p']==j['top_p'],'wrong output mask, sampler or budget')
    require(r['infra_fault'] is None and r['action_tokens']==sum(r['loss_mask']) and r['observation_tokens']==len(r['loss_mask'])-r['action_tokens'],'infrastructure fault or wrong usage attribution')
