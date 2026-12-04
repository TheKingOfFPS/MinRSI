import re, json, functools
from pathlib import Path
from algorithms import normalize, tokens
C = json.loads((Path(__file__).resolve().parents[2] / 'configs/data_cleaning.json').read_text())

@functools.lru_cache(maxsize=120000)
def parse_answer(answer):
 # Math Verify executes its parser, never dataset programs. Unicode/length controls reject arbitrary prose.
 from common import parse_math
 from math_verify.errors import TimeoutException
 try:
  parsed=parse_math(answer)
  return bool(parsed),[str(x) for x in parsed]
 except (Exception,TimeoutException) as e:return False,[type(e).__name__]


def math_quality(r):
 q=r.get('problem') or '';a=(r.get('answer') or '').strip();sol=r.get('solution') or ''
 if not q.strip() or not a:return 'INELIGIBLE','missing_problem_or_answer','unknown',{}
 if r.get('question_type')=='proof' or a.lower() in {'proof','notfound','not found','none','nan'}:return 'INELIGIBLE','proof_or_unverifiable_answer','proof_or_missing',{}
 if r.get('problem_is_valid')!='Yes' or r.get('solution_is_valid')!='Yes':return 'QUARANTINE','dataset_quality_flag','unknown',{}
 if len(q)>C['math']['max_question_characters'] or len(a)>C['math']['max_answer_characters']:return 'QUARANTINE','text_or_answer_budget','unknown',{}
 if re.search(r'<img|!\[|\[asy\]|(?:figure|diagram)\s+(?:below|above)|如图|见图',q,re.I):return 'QUARANTINE','image_or_diagram_dependency','unknown',{}
 if re.search(r'\(i\).*\(ii\)|\(1\).*\(2\)|（1）.*（2）',q,re.S):return 'QUARANTINE','possible_multiple_questions','unknown',{}
 if not sol.strip():return 'QUARANTINE','missing_reference_solution','unknown',{}
 if r.get('question_type')=='MCQ':
  label=a.strip(' $().{}')
  if label not in C['math']['mcq_labels']:return 'QUARANTINE','ambiguous_choice_gold','mcq',{}
  marks=re.findall(r'(?:^|\s)\(?([A-E])[).:：]\s*',q)
  if label not in marks or len(set(marks))<3:return 'QUARANTINE','incomplete_choice_options','mcq',{}
  return 'ELIGIBLE','flags_and_complete_choice_label','mcq',{'gold_consistency':'dataset_flags_only'}
 if re.fullmatch(r'[A-Za-z]',a) or re.search(r'\b(?:or|and|if|where)\b|\\(?:begin|text|in|iff)|[=<>]|\.{3}',a):return 'QUARANTINE','conditional_or_ambiguous_gold','other',{}
 ok,parsed=parse_answer(a)
 if not ok:return 'QUARANTINE','gold_parser_unsupported_not_incorrect','other',{'parse_detail':parsed}
 kind='number' if re.fullmatch(r'[+\-]?\d+(?:\.\d+)?',a) else 'set_or_tuple' if any(c in a for c in [',','\\{','(']) else 'expression'
 from common import boxed
 final,_=boxed(sol)
 evidence={'gold_parse':parsed,'gold_consistency':'dataset_flags_only'}
 if final:
  final_ok,final_parsed=parse_answer(final)
  # Only canonical parser equality is an automatic consistency check. Unequal forms quarantine, not incorrect.
  if not final_ok or parsed!=final_parsed:return 'QUARANTINE','reference_final_gold_disagreement_or_unresolved',kind,dict(evidence,reference_final=final[:200])
  evidence['gold_consistency']='canonical_parsed_final_box_agreement'
 elif r.get('synthetic'):return 'QUARANTINE','synthetic_gold_without_explicit_final_box',kind,evidence
 return 'ELIGIBLE','flags_and_parseable_closed_answer',kind,evidence
