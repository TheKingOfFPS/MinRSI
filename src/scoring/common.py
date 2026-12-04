import re

def boxed(text):
 starts=list(re.finditer(r'\\boxed\s*\{',text));vals=[]
 for m in starts:
  depth=1;i=m.end();start=i
  while i<len(text) and depth:
   if text[i]=='{':depth+=1
   elif text[i]=='}':depth-=1
   i+=1
  if depth==0:vals.append(text[start:i-1])
 if vals:return vals[-1].strip(),'boxed'
 m=list(re.finditer(r'(?im)^\s*final\s+answer\s*:\s*(.+)$',text))
 return (m[-1].group(1).strip(),'final_marker') if m else (None,'missing')


def parse_math(s):
 from math_verify import parse,LatexExtractionConfig,ExprExtractionConfig
 return parse('$'+str(s).strip('$')+'$',extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],fallback_mode='no_fallback',parsing_timeout=2,raise_on_error=True)
