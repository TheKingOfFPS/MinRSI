"""Conservative, deterministic lexical deduplication. No model calls or all-pairs comparisons."""
import functools
import ast, collections, hashlib, json, re, unicodedata
from urllib.parse import urlsplit
import numpy as np

MATH_COMPAT=re.compile('[\u00b2\u00b3\u00b9\u00bc-\u00be\u2070-\u209f\u2100-\u214f\U0001d400-\U0001d7ff]')
def fold_unicode(s):
    if not MATH_COMPAT.search(s):return unicodedata.normalize('NFKC',s)
    # Preserve superscripts, subscripts, number-set letters and mathematical alphabet glyphs.
    return ''.join(c if MATH_COMPAT.fullmatch(c) else unicodedata.normalize('NFKC',c) for c in unicodedata.normalize('NFC',s))
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def h64(s): return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little')
def normalize(s):
    s=fold_unicode(s or '').replace('\r','')
    s=re.sub(r'\\(?:left|right|displaystyle)\b','',s)
    s=re.sub(r'\\(?:dfrac|tfrac)\b',r'\\frac',s)
    s=re.sub(r'\\[,;!]|\\quad\b|\\qquad\b',' ',s)
    # Token boundaries retain punctuation, letter case and every numeric value.
    return ' '.join(tokens(s))
def tokens(s):
    return re.findall(r'\\[A-Za-z]+|\d+(?:\.\d+)?|[A-Za-z_]+|[\u3400-\u9fff]|[^\s]',fold_unicode(s or ''))
def grams(t,n):return {' '.join(t[i:i+n]) for i in range(len(t)-n+1)}
def source_key(url):
    if not isinstance(url,str) or not url.startswith(('http://','https://')):return ''
    p=urlsplit(url);host=p.netloc.lower().removeprefix('www.');path=p.path.rstrip('/')
    if host in ['codeforces.com','m1.codeforces.com']:
        m=re.search(r'/(?:problemset/problem/(\d+)/([A-Za-z]\d*)|contest/(\d+)/problem/([A-Za-z]\d*))$',path)
        if m:return 'codeforces:'+':'.join(x for x in m.groups() if x)
    if host=='atcoder.jp':
        m=re.search(r'/tasks/([A-Za-z0-9_]+)$',path)
        if m:return 'atcoder:'+m[1]
    if host in ['leetcode.com','leetcode.cn']:
        m=re.search(r'/problems/([a-z0-9-]+)',path)
        if m:return 'leetcode:'+m[1]
    # Only a specific problem path, never a homepage/shared collection URL.
    if len(path.split('/'))>=3 and re.search(r'(?:problem|task|exercise|challenge)',path,re.I):return host+path
    return ''
def alpha_normalize(prompt,starter):
    mapping={}
    try:
        tree=ast.parse(starter or '')
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                mapping.setdefault(node.name,'FUNC'+str(len(mapping)))
                for a in node.args.posonlyargs+node.args.args+node.args.kwonlyargs:
                    if a.arg not in ['self','cls']:mapping.setdefault(a.arg,'ARG'+str(len(mapping)))
    except (SyntaxError,ValueError):pass
    return normalize(re.sub(r'\b[A-Za-z_]\w*\b',lambda m:mapping.get(m[0],m[0]),prompt or '')) if mapping else ''
def structure(t):
    # Exact mathematical/code structure is recall evidence only, never semantic confirmation.
    s=[x for x in t if re.fullmatch(r'\d+(?:\.\d+)?|\\[A-Za-z]+|[=<>+*/^{}()\[\]_-]',x)]
    return ' '.join(s) if len(s)>=10 and any(x in s for x in ['=','+','^','\\frac','\\sqrt']) else ''
class MinHasher:
    def __init__(self,seed=20261031):
        rng=np.random.default_rng(seed);self.a=rng.integers(1,2**32,size=128,dtype=np.uint64);self.b=rng.integers(0,2**32,size=128,dtype=np.uint64)
    def signature(self,t):
        ss=grams(t,5) or {' '.join(t)}
        hs=np.fromiter((h64(s)&0xffffffff for s in ss),dtype=np.uint64)
        out=np.full(128,2**64-1,dtype=np.uint64)
        for j in range(0,len(hs),512):
            # Modulo 2^61-1 after uint64 wrap is the frozen hash family (not ideal random permutations).
            v=((hs[j:j+512,None]*self.a+self.b) % np.uint64(2305843009213693951)).min(axis=0);out=np.minimum(out,v)
        return out
    def bands(self,t):
        sig=self.signature(t)
        return [hashlib.blake2b(sig[j:j+8].tobytes(),digest_size=8).digest() for j in range(0,128,8)]
def lcs_length(a,b):
    positions={}
    for i,x in enumerate(b):positions[x]=positions.get(x,0)|(1<<i)
    state=0
    for x in a:
        mask=positions.get(x,0)|state;state=mask & ~(mask-((state<<1)|1))
    return state.bit_count()
def edit_distance(a,b):
    # Myers bit-vector Levenshtein, arbitrary-width Python integer; O(len(a)) bit steps.
    if not b:return len(a)
    eq={}
    for i,x in enumerate(b):eq[x]=eq.get(x,0)|(1<<i)
    pv=(1<<len(b))-1;mv=0;score=len(b);high=1<<(len(b)-1);mask=(1<<len(b))-1
    for x in a:
        e=eq.get(x,0);xv=e|mv;xh=(((e&pv)+pv)^pv)|e;ph=mv|~(xh|pv);mh=pv&xh
        score+=bool(ph&high)-bool(mh&high);ph=(ph<<1)|1;mh<<=1;pv=(mh|~(xv|ph))&mask;mv=ph&xv
    return score

@functools.lru_cache(maxsize=20000)
def token_features(s):
 t=tuple(tokens(s));return t,frozenset(grams(t,5))

def decide(a,b,reasons,config):
    na,nb=a['norm'],b['norm'];(ta,ga),(tb,gb)=token_features(na),token_features(nb)
    if na and na==nb:return 'EXACT_DUPLICATE',{'reason':'normalized_exact','lcs_coverage':1.0,'jaccard':1.0}
    numbers_a=[t for t in ta if re.fullmatch(r'\d+(?:\.\d+)?',t)];numbers_b=[t for t in tb if re.fullmatch(r'\d+(?:\.\d+)?',t)]
    if 'platform_id' in reasons:
        # Stable platform task IDs are strong evidence; grossly contradictory statements quarantine.
        if min(len(ta),len(tb))>=8 and (set(ta)&set(tb)):
            return 'CONFIRMED_NEAR_DUPLICATE',{'reason':'same_validated_platform_id','numbers_changed':numbers_a!=numbers_b}
        return 'REVIEW_REQUIRED',{'reason':'platform_id_with_contradictory_or_empty_text'}
    if 'alpha_exact' in reasons and a.get('alpha') and a.get('alpha')==b.get('alpha') and a.get('tests_sha') and a.get('tests_sha')==b.get('tests_sha'):
        return 'CONFIRMED_NEAR_DUPLICATE',{'reason':'identifier_rename_with_identical_tests'}
    jac=len(ga&gb)/max(1,len(ga|gb))
    if max(len(ta),len(tb))>config['review']['max_lcs_tokens']:
        return 'REVIEW_REQUIRED' if jac>=.8 else 'DISTINCT',{'reason':'long_text_lcs_budget','jaccard':jac}
    lcs=lcs_length(ta,tb);coverage=lcs/max(1,min(len(ta),len(tb)));ratio=lcs/max(1,max(len(ta),len(tb)))
    evidence={'jaccard':jac,'lcs_coverage':coverage,'lcs_full_coverage':ratio,'edit_similarity':1-edit_distance(ta,tb)/max(1,len(ta),len(tb)),'numbers_changed':numbers_a!=numbers_b}
    constraints=lambda t:[x.lower() for x in t if x.lower() in {'not','nonnegative','positive','negative','integer','integers','real','distinct','minimum','maximum','smallest','largest','sum','product','count','length','<','>','≤','≥','!='}]
    changed=constraints(ta)!=constraints(tb)
    if (numbers_a!=numbers_b or changed) and ratio>=.65:
        return 'REVIEW_REQUIRED',{**evidence,'reason':'numeric_or_constraint_change_may_be_distinct'}
    if jac>=config['review']['jaccard'] or (coverage>=.6 and ratio>=.6) or ('structure' in reasons):
        return 'REVIEW_REQUIRED',{**evidence,'reason':'lexical_or_structural_similarity_not_semantic_proof'}
    if min(len(ta),len(tb))<=40 and (jac>=.5 or ratio>=.65):return 'REVIEW_REQUIRED',{**evidence,'reason':'short_problem_similarity'}
    return 'DISTINCT',{**evidence,'reason':'overlap_insufficient_for_same_task'}

class UnionFind:
    def __init__(self,n):self.parent=list(range(n))
    def find(self,x):
        while self.parent[x]!=x:self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)
