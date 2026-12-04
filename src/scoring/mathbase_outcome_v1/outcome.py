"""Outcome-only final-answer extraction and structural guards around MathVerify.
No reasoning quality, model calls, last-number fallback, or Gold-guided extraction.
"""
import re, functools, unicodedata
from mathbase_score_audit_v1.v12.answer_parser import boxes

MARK=re.compile(r'(?i)(?:\b(?:final\s+(?:answers?|results?)|(?:the\s+)?(?:correct\s+)?answers?|(?:the\s+)?correct\s+(?:option|choice))\s*(?:is|are|:|=)|最终(?:答案|结果)\s*[是为:：]|答案\s*[是为:：])\s*')
CONCLUDE=re.compile(r'(?i)\b(?:therefore|thus|hence|consequently|in conclusion)\b\s*[,;:]?\s*|因此|所以')
class Invalid(ValueError):pass

def first_sentence(s):
    # Sentence stops outside math/brackets; do not split decimal points or option labels.
    depth=0;dollar=False;i=0
    while i<len(s):
        c=s[i]
        if c=='$' and (i==0 or s[i-1]!='\\'):dollar=not dollar
        if not dollar:
            if c in '{[(':depth+=1
            elif c in '}])':depth=max(0,depth-1)
            if depth==0 and c in '.。!?' and (i+1==len(s) or s[i+1].isspace()):
                if c=='.' and re.fullmatch(r'\s*\(?[A-E]\)?',s[:i]):i+=1;continue
                return s[:i],i
        i+=1
    return s,len(s)

def unbox_all(s):
    for _ in range(6):
        bb,bad=boxes(s)
        if bad:raise Invalid('malformed_box')
        outer=[b for b in bb if not any(c.start<b.start and c.end>=b.end for c in bb)]
        if not outer:return s
        for b in reversed(outer):s=s[:b.start]+b.text+s[b.end:]
    raise Invalid('excessive_box_nesting')

def extract(text,kind='math'):
    """Extract last explicit complete assertion, without receiving the Gold."""
    text=unicodedata.normalize('NFC',text)
    code=[(m.start(),m.end()) for m in re.finditer(r'```.*?(?:```|$)',text,re.S)]
    def inside(i):return any(a<=i<b for a,b in code)
    candidates=[]
    for mode,pattern in [('final_marker',MARK),('conclusion',CONCLUDE)]:
        for m in pattern.finditer(text):
            if inside(m.start()):continue
            raw=text[m.end():].split('\n\n')[0]
            # One asserted sentence; preserve all math spans and all conjuncts within it.
            val,n=first_sentence(raw.strip());start=m.end()+len(raw)-len(raw.lstrip())
            if val.strip():candidates.append(dict(text=val.strip(),start=start,end=start+n,method=mode,anchor=m.start()))
    bb,bad=boxes(text)
    for b in bb:
        if inside(b.start):continue
        # A marker/conclusion owns every box in its complete sentence: never override it with a fragment.
        if any(z['start']<=b.start<z['end'] for z in candidates):continue
        # Consecutive final boxes/values joined by conjunctions are ONE complete answer.
        a=b.start;end=b.end
        while True:
            nxt=next((v for v in bb if v.start>=end and re.fullmatch(r'\s*(?:\$|\\[()]|\\[,;!]|[,;]|\band\b|\bor\b|\\(?:quad|qquad|text)\s*\{?(?:and|or)?\}?|和|或|与|\s)*',text[end:v.start],re.I)),None)
            if nxt is None:break
            end=nxt.end
        # Retain unboxed parallel answers following this box until sentence end.
        tail=text[end:].split('\n\n')[0];t,n=first_sentence(tail)
        if len(t)<1200 and re.match(r'^\s*(?:\$|\\[)])?\s*(?:and|or|[,;]|和|或|与)\s*',t,re.I):end+=n
        if not any(z['method']=='boxed' and z['start']<=a<z['end'] for z in candidates):
            candidates.append(dict(text=text[a:end],start=a,end=end,method='boxed',anchor=a))
    if not candidates:
        s=text.strip();val,n=first_sentence(s)
        # Only an entire math answer or an answer preceding an explicit explanation header.
        head=re.match(r'(?is)^(.+?)\n\s*\n\s*(?:Explanation|Reasoning|Solution)\s*:',s)
        if head:s=head.group(1).strip()
        if '\n\n' not in s and len(s)<1200 and not re.search(r'\b(?:calculate|then|we|because|let|if|using|step)\b|```',s,re.I):
            candidates.append(dict(text=s.rstrip('.。'),start=0,end=len(s),method='whole_answer',anchor=0))
    if not candidates:return dict(answer=None,reason='no_final_answer',method=None)
    # Last final assertion replaces earlier assertions. A later incomplete explicit marker invalidates it.
    z=max(candidates,key=lambda c:(c['anchor'],c['method']=='final_marker'))
    # A conclusion inside a final assertion must not narrow that assertion to a sub-fragment.
    owners=[v for v in candidates if v['method']=='final_marker' and v['start']<=z['anchor']<v['end']]
    if owners:z=max(owners,key=lambda c:c['anchor'])
    later=text[z['end']:]
    if MARK.search(later) or re.search(r'(?i)\b(?:correction|actually|instead)\b[^.!?]*$',later) or (bad and text.rfind('\\boxed')>z['start']):
        return dict(answer=None,reason='incomplete_last_conclusion',method=z['method'],span=z)
    return dict(answer=z['text'],reason=None,method=z['method'],span=z)

UNITS={'cm':'cm','centimeter':'cm','centimeters':'cm','mm':'mm','millimeters':'mm','m':'m','meter':'m','meters':'m','km':'km','kilometers':'km','kg':'kg','kilograms':'kg','g':'g','grams':'g','feet':'ft','foot':'ft','ft':'ft','inches':'in','inch':'in','seconds':'s','second':'s','minutes':'min','hours':'h','dollars':'usd','dollar':'usd','yuan':'yuan','degrees':'deg','degree':'deg','°':'deg','numbers':'count','number':'count','ways':'count','dan':'dan','units':'unit','°c':'celsius'}

def clean(value):
    s=unicodedata.normalize('NFC',str(value)).replace('−','-').replace('π',r'\pi').replace('×',r'\times ').replace('÷',r'\div ').replace('≤',r'\le ').replace('≥',r'\ge ').replace('≠',r'\neq ').replace('＞','>').replace('＜','<').strip().strip('*').strip().rstrip('。.')
    s=unbox_all(s)
    s=re.sub(r'\\(?:left|right|displaystyle)\b','',s)
    s=re.sub(r'\^\s*\\circ\s*(?:\\text\s*\{C\}|C)', '°C',s)
    s=re.sub(r'\\+(?=[()[\]])',r'\\',s)
    s=re.sub(r'_\{([A-Za-z0-9]+)\}',r'_\1',s)
    s=s.replace('\\[','').replace('\\]','').replace('\\(','').replace('\\)','').replace('$','')
    s=re.sub(r'\\(?:quad|qquad)\b',' ',s)
    s=re.sub(r'\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}',r' \1 ',s)
    s=re.sub(r'\\[,;! ]',' ',s).strip()
    s=re.sub(r'(?i)^(?:(?:the\s+)?(?:value(?:s)?|solutions?|roots?|result|probability|ratio|area|volume|length|total|sum|number(?:\s+of\s+\w+){0,3})\s*(?:of\s+\w+\s*)?(?:is|are|equals)\s*)','',s)
    s=re.sub(r'(?i)^(?:option|choice)\s*','',s)
    s=s.strip().lstrip(':：').rstrip('.。').strip()
    # Strip the grammatical subject of a conclusion, never one of its parallel result values.
    subject=re.match(r'(?is)^(?:the\b|there\b|we\b|it\b|our\b)[^;\n]*?\b(?:is|are|equals)\b\s*[:：]?\s*',s)
    if subject:
        all_links=list(re.finditer(r'\b(?:is|are|equals)\b\s*[:：]?\s*',s,re.I))
        last=all_links[-1] if all_links else None
        cut=last.end() if last and not re.search(r'[0-9=]',s[subject.end():last.start()]) else subject.end()
        s=s[cut:].strip()
    s=re.sub(r'(?i)^([a-z])\s+(?:is|equals)\s+',r'\1=',s)
    return s

def split_top(s):
    parts=[];start=0;depth=0;i=0
    while i<len(s):
        c=s[i]
        if c in '([{':depth+=1
        elif c in ')]}':depth-=1
        if depth<0:raise Invalid('unbalanced_answer')
        if depth==0:
            m=re.match(r'\s*(?:,|;|\band\b|\bor\b|和|或|与|\\land\b|\\lor\b)\s*',s[i:],re.I)
            if m:
                parts.append(s[start:i].strip());i+=m.end();start=i;continue
        i+=1
    if depth:raise Invalid('unbalanced_answer')
    parts.append(s[start:].strip())
    if any(not x for x in parts):raise Invalid('incomplete_answer_list')
    return parts

def unwrap_unit(s,question):
    m=re.search(r'\s*(?<![A-Za-z])('+ '|'.join(sorted(map(re.escape,UNITS),key=len,reverse=True))+r')(\s*\^\s*\{?[23]\}?)?\s*$',s,re.I)
    if not m:return s,None
    u=UNITS[m.group(1).lower()];pow=re.search('[23]',m.group(2) or '');u+=('^'+pow.group()) if pow else ''
    # Units are metadata on complete answers, not free text globally erased.
    return s[:m.start()].strip(),u

@functools.lru_cache(maxsize=32768)
def atom(s):
    from common import parse_math
    # Reject prose, labels or unknown characters BEFORE MathVerify can silently pick a subexpression.
    stripped=re.sub(r'\\[A-Za-z]+','',s)
    if re.search(r'[A-Za-z]{3,}|[\u4e00-\u9fff]|[?:!]',stripped):raise Invalid('unparsed_answer_text')
    if re.search(r'\d\s+\d',s):raise Invalid('unseparated_numeric_answers')
    if not s or re.search(r'[^\w\s\\{}()\[\].,+*/^=<>|%:!\-∞]',s):raise Invalid('unsupported_answer_characters')
    pp=parse_math(s)
    if len(pp)!=1 or isinstance(pp[0],str):raise Invalid('math_parse_failed')
    return pp[0]

def outer_container(s):
    depth=0
    for i,c in enumerate(s):
        if c in '([{':depth+=1
        elif c in ')]}':depth-=1
        if depth==0 and i!=len(s)-1:return False
    return depth==0

def node(value,question='',gold=False):
    s=clean(value)
    # Text answers must remain text, never symbolic products of letters.
    if re.fullmatch(r'[A-Za-z]+(?:[ -]+[A-Za-z]+)*(?:\s+\d+)?',s) and len(s)>1 and not re.fullmatch(r'[A-Z]{1,2}',s):return ('text',s.casefold())
    s,u=unwrap_unit(s,question)
    s=s.replace(r'\{','{').replace(r'\}','}')
    # Named subanswers are ordered/mapped, not interchangeable mathematical set values.
    pieces=split_top(s)
    union=re.split(r'\\cup\b',s)
    if len(union)>1:
        import sympy as sp
        def convert(v):
            if v[0]=='set':return sp.FiniteSet(*(x[1] for x in v[1] if x[0]=='atom')) if all(x[0]=='atom' for x in v[1]) else None
            if v[0]=='interval':return sp.Interval(v[1][2][0][1],v[1][2][1][1],left_open=v[1][0]=='(',right_open=v[1][1]==')')
            if v[0]=='atom' and isinstance(v[1],sp.Set):return v[1]
            return None
        sets=[convert(node(v,question,gold)) for v in union]
        if any(v is None for v in sets):raise Invalid('union_operand_unparsed')
        result=from_expression(sp.Union(*sets))
    elif len(pieces)>1:
        assignments=[re.fullmatch(r'\s*([A-Za-z](?:_\{?\w+\}?)?)\s*=\s*(.+)',v,re.S) for v in pieces]
        if all(assignments) and len({v.group(1) for v in assignments})>1:
            result=('mapping',tuple((v.group(1),node(v.group(2),question,gold)) for v in assignments))
        else:result=('set',tuple(node(v,question,gold) for v in pieces))
    elif s.startswith('{') and s.endswith('}') and outer_container(s):
        inner=s[1:-1].strip();result=('set',tuple(node(v,question,gold) for v in split_top(inner))) if inner else ('set',())
    elif len(s)>=3 and s[0] in '[(' and s[-1] in '])' and outer_container(s) and len(split_top(s[1:-1]))>1:
        values=split_top(s[1:-1]);interval=(s[0]=='[' or s[-1]==']' or r'\infty' in s or bool(re.search(r'(?i)\binterval|区间',question)))
        result=('interval',(s[0],s[-1],tuple(node(v,question,gold) for v in values))) if interval else ('tuple',tuple(node(v,question,gold) for v in values))
    else:
        pm=re.fullmatch(r'(.*?)\\pm\s*(.+)',s)
        assign=re.fullmatch(r'\s*([A-Za-z](?:_\{?\w+\}?)?)\s*=\s*(.+)',s,re.S)
        if pm:
            base=pm.group(1).strip() or '0';v=pm.group(2)
            result=('set',(node('('+base+')+('+v+')',question,gold),node('('+base+')-('+v+')',question,gold)))
        elif assign and (not re.search(r'(?i)\b(?:equation|function|line|circle|directrix)\b',question) or (re.search(r'(?i)\b(?:root|solution|solve|value)\b',question) and not re.search(r'(?i)\b(?:equation of|equation for|directrix|line|function)\b',question))):result=node(assign.group(2),question,gold)
        else:
            ratio=s.split(':')
            if len(ratio)==2 and all(v.strip() for v in ratio):result=from_expression(atom('('+ratio[0]+')/('+ratio[1]+')'))
            else:result=from_expression(atom(s))
    return ('unit',(u,result)) if u else result

def from_expression(expr):
    import sympy as sp
    if isinstance(expr,sp.FiniteSet):return ('set',tuple(from_expression(x) for x in expr))
    if isinstance(expr,sp.Interval):return ('interval',('(' if expr.left_open else '[',')' if expr.right_open else ']',(from_expression(expr.start),from_expression(expr.end))))
    return ('atom',expr)

def scalar_equal(a,b):
    if a==b:return True
    import sympy as sp
    if isinstance(a,sp.core.relational.Relational)!=isinstance(b,sp.core.relational.Relational):return False
    from math_verify import verify
    if getattr(a,'is_number',False) and getattr(b,'is_number',False):
        d=sp.simplify(a-b)
        if d==0:return True
        if a.has(sp.Float) or b.has(sp.Float):
            scale=max(abs(complex(a.evalf(30))),abs(complex(b.evalf(30))))
            return scale>0 and abs(complex(d.evalf(30)))<=1e-8*scale
        return False
    return bool(verify([a],[b],timeout_seconds=2,raise_on_error=True))

def equal(a,b,question=''):
    if a[0]=='unit' or b[0]=='unit':
        au,av=a[1] if a[0]=='unit' else (None,a);bu,bv=b[1] if b[0]=='unit' else (None,b)
        if au and bu and au!=bu:return False
        unit=au or bu
        if not (au and bu):
            names=[k for k,v in UNITS.items() if v==unit.split('^')[0]]
            if not any(re.search(r'(?i)(?<![A-Za-z])'+re.escape(x)+r'(?![A-Za-z])',question) for x in names):raise Invalid('unit_context_unresolved')
            if '^' in unit:
                expected='3' if re.search(r'(?i)\bvolume\b',question) else '2' if re.search(r'(?i)\barea\b',question) else None
                if expected and unit[-1]!=expected:return False
        return equal(av,bv,question)
    # A scalar and its singleton solution set have the same one-answer content.
    if a[0]=='set' and len(a[1])==1 and b[0]!='set':return equal(a[1][0],b,question)
    if b[0]=='set' and len(b[1])==1 and a[0]!='set':return equal(a,b[1][0],question)
    if a[0]!=b[0]:
        # A one-variable inequality and its real interval denote the same answer set.
        import sympy as sp
        def as_set(v):
            if v[0]=='interval' and len(v[1][2])==2 and all(x[0]=='atom' for x in v[1][2]):
                return sp.Interval(v[1][2][0][1],v[1][2][1][1],left_open=v[1][0]=='(',right_open=v[1][1]==')')
            if v[0]=='atom' and isinstance(v[1],sp.core.relational.Relational) and len(v[1].free_symbols)==1:return v[1].as_set()
            return None
        aa,bb=as_set(a),as_set(b)
        return bool(aa==bb) if aa is not None and bb is not None else False
    if a[0]=='atom':return scalar_equal(a[1],b[1])
    if a[0]=='text':return a[1]==b[1]
    if a[0]=='interval':return a[1][:2]==b[1][:2] and len(a[1][2])==len(b[1][2]) and all(equal(x,y,question) for x,y in zip(a[1][2],b[1][2]))
    if a[0]=='mapping':return len(a[1])==len(b[1]) and dict(a[1]).keys()==dict(b[1]).keys() and all(equal(v,dict(b[1])[k],question) for k,v in a[1])
    if a[0]=='tuple':return len(a[1])==len(b[1]) and all(equal(x,y,question) for x,y in zip(a[1],b[1]))
    if a[0]=='set':
        def unique(v):
            out=[]
            for x in v:
                if not any(equal(x,y,question) for y in out):out.append(x)
            return out
        av,bv=unique(a[1]),unique(b[1])
        return len(av)==len(bv) and all(any(equal(x,y,question) for y in bv) for x in av)
    raise Invalid('unsupported_structure')

def compare(gold,pred,question=''):
    a=node(gold,question,True);b=node(pred,question)
    ok=equal(a,b,question)
    reason=None if ok else 'answer_mismatch'
    if not ok and a[0] in ('set','tuple','mapping') and b[0] in ('set','tuple','mapping','atom'):
        na=len(a[1]);nb=len(b[1]) if b[0]!='atom' else 1
        reason='missing_answer_items' if nb<na else 'extra_answer_items' if nb>na else 'answer_items_mismatch'
    return dict(equal=bool(ok),reason=reason,gold_structure=str(a),prediction_structure=str(b))

def parse_options(question):
    # Prefer actual option lines; inline fallback starts at the last complete A,B,... sequence.
    pattern=r'(?m)^\s*\(?([A-E])\s*[).:：]\s*'
    matches=list(re.finditer(pattern,question))
    if len(matches)<2:matches=list(re.finditer(r'(?:^|\s)\(?([A-E])\s*[).:：]\s*',question))
    for start in reversed([i for i,m in enumerate(matches) if m.group(1)=='A']):
        mm=matches[start:];labels=[m.group(1) for m in mm]
        if len(labels)>=2 and labels==list('ABCDE')[:len(labels)]:
            return {m.group(1):question[m.end():mm[i+1].start() if i+1<len(mm) else len(question)].strip() for i,m in enumerate(mm)}
    return {}

def literal(s):return re.sub(r'\s+','',clean(s)).casefold()

def choice(value,question):
    s=clean(value);options=parse_options(question)
    suffix=re.fullmatch(r'(.+?)[,;]?\s*(?:which\s+)?(?:corresponds?\s+to|matches|is)\s+(?:option|choice)\s+\(?([A-E])\)?',s,re.I|re.S)
    if suffix:
        label=suffix.group(2).upper();value=suffix.group(1).rstrip(',; ').strip()
        if label not in options or not compare(options[label],value,question)['equal']:raise Invalid('choice_label_value_conflict')
        return label
    # Explicit labels are valid without successfully parsing all unrelated options.
    m=re.fullmatch(r'\(?([A-E])\)?(?:\s*[:.)-]?\s+(.+))?',s,re.S)
    if m:
        letter=m.group(1);content=(m.group(2) or '').strip()
        if not content:return letter
        try:
            if letter in options and literal(options[letter])==literal(content):return letter
            n=node(content,question)
        except Exception:
            # Free prose is explanation only if introduced explicitly, never a second choice/value.
            if re.match(r'(?i)(?:because|since|which|as|this|the correct)\b',content):return letter
            raise Invalid('choice_content_unparsed')
        if letter not in options or not equal(node(options[letter],question),n,question):raise Invalid('choice_label_value_conflict')
        return letter
    hits=[]
    for label,opt in options.items():
        try:
            if literal(opt)==literal(s) or compare(opt,s,question)['equal']:hits.append(label)
        except Exception:continue
    if len(hits)==1:return hits[0]
    raise Invalid('ambiguous_option_value' if hits else 'no_matching_option')

def score(row):
    result=dict(id=row['id'],correct=False,verdict='INCORRECT',reason=None,extraction_failed=False,grading_exception=None,answer_correct_for_SELF=False)
    ev=extract(row['generation'],row.get('kind','math'));result['extraction']=ev
    try:
        if row.get('finish_reason')!='stop':raise Invalid('truncated_or_incomplete_generation')
        if ev['answer'] is None:result['extraction_failed']=True;raise Invalid(ev['reason'])
        if row.get('kind')=='mcq':
            label=choice(ev['answer'],row['problem']);result['choice']=label
            result['correct']=label==str(row['answer']).strip().upper();result['reason']=None if result['correct'] else 'wrong_choice'
        else:
            result['comparison']=compare(str(row['answer']),ev['answer'],row['problem']);result['correct']=result['comparison']['equal'];result['reason']=result['comparison']['reason']
    except BaseException as e:
        result['reason']=str(e) if isinstance(e,Invalid) else 'grading_exception';result['grading_exception']=None if isinstance(e,Invalid) else type(e).__name__+': '+str(e)[:250]
    result['verdict']='CORRECT' if result['correct'] else 'INCORRECT'
    result['answer_correct_for_SELF']=result['correct']
    return result

def self_eligible(row,partition_manifest):
    """Exact same outcome predicate; caller must supply verified frozen Train family set."""
    return row.get('problem_family_id') in partition_manifest['train_families'] and row.get('problem_family_id') not in partition_manifest['protected_families'] and score(row)['correct']
