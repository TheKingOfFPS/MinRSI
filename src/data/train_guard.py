"""Fail-closed admission guard for V0.2 eligible prompts. No model results are accepted as prompt data."""
import json
from pathlib import Path
try:
 from .algorithms import normalize,sha
except ImportError:
 from algorithms import normalize,sha
class TrainingGuard:
 def __init__(self,root,require_frozen=True):
  root=Path(root);self.root=root;self.base=root/'datasets/processed/clean_v02'
  if require_frozen:
   marker=json.loads((self.base/'FROZEN.json').read_text())
   assert marker['structural_acceptance_passed']
   for name in ['train_allowlist.jsonl','permanent_protection.jsonl']:
    assert __import__('hashlib').sha256((self.base/name).read_bytes()).hexdigest()==marker['guard_file_sha256'][name], 'Frozen guard file changed'
  self.allowed={r['id']:r for r in self.read('train_allowlist.jsonl')}
  protected=list(self.read('permanent_protection.jsonl'));self.protected_ids={r['id'] for r in protected};self.protected_families={r['problem_family_id'] for r in protected};self.protected_hashes={r['normalized_prompt_sha256'] for r in protected};self.protected_locators={json.dumps(r['locator'],sort_keys=True) for r in protected if r.get('locator')}
  assert not self.protected_ids&self.allowed.keys()
 def read(self,name):
  with (self.base/name).open() as f:
   for line in f:yield json.loads(line)
 def assert_allowed(self,row):
  identity=row.get('id');family=row.get('problem_family_id');locator=row.get('locator')
  if identity in self.protected_ids or family in self.protected_families or (locator and json.dumps(locator,sort_keys=True) in self.protected_locators):raise ValueError('PERMANENT_HOLDOUT')
  if identity not in self.allowed:raise ValueError('NOT_IN_FROZEN_TRAIN_ALLOWLIST')
  expected=self.allowed[identity]
  for key in ['problem_family_id','source','locator']:
   if row.get(key)!=expected[key]:raise ValueError('TRAIN_PROVENANCE_MISMATCH:'+key)
  text=row.get('problem',row.get('question'))
  if not isinstance(text,str) or sha(text)!=expected['raw_prompt_sha256'] or sha(normalize(text))!=expected['normalized_prompt_sha256']:raise ValueError('PROMPT_IDENTITY_MISMATCH')
  if sha(normalize(text)) in self.protected_hashes:raise ValueError('PROTECTED_NORMALIZED_TEXT')
  if row.get('split')!='train' or row.get('eligible_prompt') is not True:raise ValueError('NOT_AN_ELIGIBLE_TRAIN_PROMPT')
  if row.get('generation') is not None or row.get('selected_for_sft') is True:raise ValueError('THIS_GUARD_ACCEPTS_PROMPT_POOL_ONLY')
  return True

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--input',type=Path,required=True);args=parser.parse_args();guard=TrainingGuard(args.root);count=0
 with args.input.open() as f:
  for line in f:guard.assert_allowed(json.loads(line));count+=1
 print('APPROVED_FROZEN_TRAIN_PROMPTS',count)
