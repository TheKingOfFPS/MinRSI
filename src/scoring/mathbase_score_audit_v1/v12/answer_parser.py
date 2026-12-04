import dataclasses
import re

@dataclasses.dataclass
class Candidate:
    text: str
    method: str
    start: int
    end: int
    confidence: str = 'TRUSTED'


def boxes(text):
    result=[]; malformed=False
    for m in re.finditer(r'\\(?:boxed|fbox)\s*\{',text):
        depth=1;i=m.end()
        while i<len(text) and depth:
            if text[i]=='{' and (i==0 or text[i-1]!='\\'):depth+=1
            elif text[i]=='}' and (i==0 or text[i-1]!='\\'):depth-=1
            i+=1
        if depth:malformed=True;continue
        result.append(Candidate(text[m.end():i-1].strip(),'boxed',m.start(),i))
    return result,malformed
