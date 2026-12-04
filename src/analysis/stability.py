import re
from decimal import Decimal

def intval(s):
 t=str(s).strip()
 if re.fullmatch(r'[+-]?\d{1,18}(?:\.0+)?',t):return int(Decimal(t))

term=re.compile(r'\\boxed\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}(?:\s|\\[)\]]|\$|[.!。])*\Z')

def event_state(a, b):
    calls=a['tool_calls'];execs=[x for x in calls if x['code_executed']];sc=a['score']['reward']
    errors=[];changed=False;pending=None;recovered=False
    for e in execs:
     if e['status']=='error' and e.get('obs_tokens',0)>0:
      errors.append((e.get('code',''),e.get('error','')));pending=pending or e
     if pending and e['status']=='ok':
      recovered=True;changed|=e['code']!=pending['code'];pending=None
    truth=intval(b['answer'])
    last=calls[-1] if calls else {};sent=last.get('obs_tokens',0)>0
    scalar=truth is not None and all(intval(v)==truth for v in b['accepted_answers']) and last.get('code_executed') and last.get('status')=='ok' and sent and intval(last['output'])==truth
    t=term.search(a.get('post_tool_scoring_text') or '');literal=bool(re.fullmatch(r'[+-]?\d+',b['answer'].strip()) and b['accepted_answers']==[b['answer']] and t)
    return {'score':sc,'called':bool(calls),'scalar':bool(scalar),'post':(a.get('post_tool_score') or {}).get('reward')==1,'literal':literal,'literal_correct':bool(literal and Decimal(t[1])==truth),'errors':errors,'changed':changed,'last_code':last.get('code'),'call_codes':tuple(x['code'] for x in execs),'first_inputs':a['segments'][0].get('accepted_text','') if a['segments'] else ''}
