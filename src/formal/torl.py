import dataclasses, time
from formal_check import pdigest, check
RUN='torl-formal17-v1'
MARK=chr(96)*3+'output'

def display(result):
 raw=result.output if result.status=='ok' or result.output and result.status=='error' else result.error or result.output
 if 'Error' in raw:raw=raw.strip().split('\n')[-1]
 raw=raw.strip() or "timeout_decorator.timeout_decorator.TimeoutError: 'Timed Out'"
 return raw if len(raw)<256 else raw[:128]+'...'+raw[-128:]


def call_group(items):
 import sandbox
 replies=[]
 # The published service starts a fresh Python run for each code cell.
 for start in range(0,len(items),2):
  piece=items[start:start+2];sessions=[sandbox.TrajectorySession() for _ in piece]
  try:
   results=sandbox.run_batch(list(zip(sessions,[c for _,c in piece])))
   for (i,c),s,r in zip(piece,sessions,results,strict=True):
    if r.status.startswith('infra'):raise RuntimeError('Tool infrastructure '+r.status+' '+r.error)
    replies.append((i,c,s.session_id,r))
  finally:sandbox.close_sessions(sessions)
 return replies


def render(t,ids,skip=False):return t.decode(ids,skip_special_tokens=skip,clean_up_tokenization_spaces=False)


def generate(llm,tok,on,js,prompts,identity,scope):
 from author_parser import extract_program
 from vllm import SamplingParams
 out=[];params0=[]
 for j in js:
  q=j['canonical_id'];ids=prompts[q]
  assert pdigest(ids)==j['expected_prompt_token_sha256'] and len(ids)==j['input_tokens']
  out.append(dict(id=f"{q}::{j['mode']}:{j['draw']}",canonical_id=q,question_id=q,draw=j['draw'],mode=j['mode'],model_id=j['model'],run_id=RUN,batch_identity=identity,protocol='ToRL-tir_base_0309',prompt_ids=ids,prompt_tokens=len(ids),prompt_token_sha256=pdigest(ids),seed=j['seed'],max_completion_tokens=j['max_tokens'],temperature=j['temperature'],top_p=j['top_p'],sampling_config=dict(temperature=j['temperature'],top_p=j['top_p'],top_k=-1,n=1),token_ids=[],loss_mask=[],tool_calls=[],segments=[],infra_fault=None,termination=None,finish_reason=None,stop_reason=None,invalid_output_markers=0,sampled_tokens=0,discarded_tokens=0,model_submitted_after_feedback=None,policy_version=0))
 def append(r,tokens,model,seg):
  start=len(r['token_ids']);r['token_ids'].extend(tokens);r['loss_mask'].extend([int(model)]*len(tokens));r['segments'].append(dict(**seg,start=start,end=start+len(tokens),accepted_ids=tokens))
 def stop(r,reason,term,source=None):
  r.update(finish_reason=reason,termination=term,stop_reason=source)
 llm_s=tool_s=0
 for turn in range(5):
  active=[i for i,r in enumerate(out) if r['termination'] is None]
  if not active:break
  command=[];params=[]
  for i in active:
   r=out[i];left=r['max_completion_tokens']-len(r['token_ids']);assert left>0
   seed=r['seed'] if not turn else int(pdigest([r['seed'],'continuation',turn])[:8],16)
   command.append({'prompt_token_ids':r['prompt_ids']+r['token_ids']})
   params.append(SamplingParams(n=1,temperature=r['temperature'],top_p=r['top_p'],top_k=-1,seed=seed,max_tokens=left,stop=[MARK] if on and turn<4 else None,include_stop_str_in_output=True,skip_special_tokens=True))
  tick=time.monotonic();results=llm.generate(command,sampling_params=params,use_tqdm=False);llm_s+=time.monotonic()-tick
  pending=[]
  for i,res,p,cmd in zip(active,results,params,command,strict=True):
   r=out[i];d=res.outputs[0];assert list(res.prompt_token_ids)==cmd['prompt_token_ids']
   ids=list(d.token_ids);r['sampled_tokens']+=len(ids);is_marker=d.finish_reason=='stop' and d.stop_reason==MARK
   action=d.text;code=extract_program(action[:-len(MARK)]) if is_marker and action.endswith(MARK) else ''
   rendered=render(tok,ids,True)
   if is_marker:
    assert action.endswith(MARK) and rendered.startswith(action) and rendered[len(action):] in ('','\n','\r\n',' '),(r['id'],'stop alignment',rendered[-60:],action[-60:])
   append(r,ids,True,dict(role='model',event='native_tool' if code else 'invalid_marker' if is_marker else 'model_budget' if d.finish_reason=='length' else 'eos',sampled_text=d.text,accepted_text=rendered,input_ids=cmd['prompt_token_ids'],emitted_ids=ids,seed=p.seed,engine_finish=d.finish_reason,engine_stop=d.stop_reason,request_id=str(res.request_id)))
   if not is_marker:
    stop(r,d.finish_reason,'model_budget' if d.finish_reason=='length' else 'eos' if d.finish_reason=='stop' else 'unrecognized',d.stop_reason)
    assert r['termination']!='unrecognized'
   elif code:pending.append((i,code))
   else:
    r['invalid_output_markers']+=1
    if len(r['token_ids'])==r['max_completion_tokens']:stop(r,'length','model_budget')
  tick=time.monotonic()
  for i,code,sid,value in call_group(pending) if pending else ():
   r=out[i];rendered=display(value);last=r['segments'][-1]['accepted_text']
   obs=('' if last.endswith('\n') else '\n')+rendered+'\n```\n'
   # Use ordinary text encoding for tool evidence; an observation cannot insert protocol-control tokens.
   from tir_engine import observation
   safe,oid=observation(tok,rendered,last)
   assert safe==obs or any(t in rendered for t in tok.all_special_tokens) or '```' in rendered or any(not (c.isprintable() or c in '\n\t') for c in rendered)
   left=r['max_completion_tokens']-len(r['token_ids']);kept=oid[:left]
   r['tool_calls'].append(dict(**dataclasses.asdict(value),turn=len(r['tool_calls'])+1,session_id=sid,code=code,code_executed=True,obs_tokens=len(kept),planned_obs_tokens=len(oid),budget_exhausted=len(kept)<len(oid),native_observation=obs,accepted_observation=render(tok,kept),attempts=[]))
   append(r,kept,False,dict(role='observation',event='injected'))
   if len(r['token_ids'])==r['max_completion_tokens']:stop(r,'length','observation_budget')
  tool_s+=time.monotonic()-tick if pending else 0
 for r,j in zip(out,js):
  assert r['termination'] and len(r['tool_calls'])<=4 and (on or not r['tool_calls'])
  r['generation']=render(tok,r['token_ids'],True)
  r['scoring_generation']='\n'.join(s['accepted_text'] for s in r['segments'] if s['role']=='model')
  r['post_tool_scoring_text']=r['segments'][-1].get('accepted_text','') if r['tool_calls'] else r['scoring_generation']
  r['model_submitted_after_feedback']=bool(r['post_tool_scoring_text'].strip()) if r['tool_calls'] else None
  r['action_tokens']=sum(r['loss_mask']);r['observation_tokens']=len(r['token_ids'])-r['action_tokens']
  check(r,j,identity,RUN)
 return out,llm_s,tool_s
