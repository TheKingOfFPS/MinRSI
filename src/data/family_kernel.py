import collections, concurrent.futures, gc, json, multiprocessing, os, pickle, resource, shutil, sqlite3, time
from pathlib import Path
from algorithms_recall_v021 import MinHasher, UnionFind, decide, grams, h64, sha, structure, tokens
CONFIG=Path(__file__).resolve().parents[2]/'configs/data_cleaning.json'
C=json.loads(CONFIG.read_bytes())
FINE_DOCS=None
OUT=REP=CACHE=None

def dump(p,x):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str));tmp.replace(p)


def emit(f,x):f.write(json.dumps(x,ensure_ascii=False,default=str)+'\n')


def database():
 db=sqlite3.connect(CACHE/'catalog.sqlite');db.execute('pragma journal_mode=WAL');db.execute('pragma synchronous=NORMAL');db.execute('pragma temp_store=MEMORY');return db


def measure(stage,start,extra):
 dump(REP/(stage+'_metrics.json'),dict(stage=stage,wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,child_cpu_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,largest_child_peak_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,config_sha256=sha(CONFIG.read_text()),**extra))


def load_docs(db):
 db.row_factory=sqlite3.Row
 return [dict(r) for r in db.execute('SELECT * FROM docs ORDER BY n')]


def fine_batch(batch):
 out=[]
 for k,i,j,algos in batch:
  status,ev=decide(FINE_DOCS[i],FINE_DOCS[j],algos,C);out.append((k,i,j,algos,status,ev))
 return out


def dedup():
 global FINE_DOCS
 start=time.monotonic();db=database();docs=load_docs(db);N=len(docs);uf=UnionFind(N);hist=collections.Counter();exact={};platform={};alpha={};structure_index=collections.defaultdict(list);representatives=[];mh=MinHasher(C['seed'])
 # Compact per-representative signatures. Inverted index is restricted to 32 deterministic anchors internally;
 # every n-gram from every protected prompt is present and every training prompt is queried in full against it.
 inv=collections.defaultdict(list);protected_inv=collections.defaultdict(list);lsh=[collections.defaultdict(list) for _ in range(16)];pairs=collections.defaultdict(set)
 E=open(OUT/'pair_evidence.jsonl','w');exact_count=0
 def edge(a,b,why):
  nonlocal exact_count
  status,ev=decide(docs[a],docs[b],{why},C)
  emit(E,dict(a=docs[a]['id'],b=docs[b]['id'],a_n=a,b_n=b,algorithms=[why],classification=status,evidence=ev,protected_a=json.loads(docs[a]['protected']),protected_b=json.loads(docs[b]['protected'])))
  if status in ['EXACT_DUPLICATE','CONFIRMED_NEAR_DUPLICATE']:uf.union(a,b);exact_count+=1
  else:pairs[(min(a,b),max(a,b))].add(why)
 for d in docs:
  i=d['n'];key=d['normsha']
  if d['norm'] and key in exact:edge(i,exact[key],'normalized_exact')
  else:
   exact[key]=i;representatives.append(i)
  if d['urlkey']:
   if d['urlkey'] in platform and uf.find(platform[d['urlkey']])!=uf.find(i):edge(i,platform[d['urlkey']],'platform_id')
   else:platform[d['urlkey']]=i
  if d['alpha']:
   k=sha(d['alpha'])
   if k in alpha and uf.find(alpha[k])!=uf.find(i):pairs[(min(i,alpha[k]),max(i,alpha[k]))].add('alpha_exact')
   else:alpha[k]=i
 print('EXACT',exact_count,'representatives',len(representatives),flush=True)
 # Build protected lexical indices before candidates, including historical exclusion prompts recovered from raw rows.
 protected_reps=set(exact[d['normsha']] for d in docs if json.loads(d['protected']))
 for i in sorted(protected_reps):
  t=tokens(docs[i]['norm'])
  for ng in [10,13]+([3] if len(t)<=40 else []):
   for g in grams(t,ng):protected_inv[(ng,h64(g))].append(i)
 for k,i in enumerate(representatives):
  d=docs[i];t=tokens(d['norm']);votes=collections.defaultdict(collections.Counter)
  for ng in [10,13]+([3] if len(t)<=40 else []):
   gs=sorted({h64(g) for g in grams(t,ng)})
   # Exhaustive query to protection index; document-frequency filter avoids boilerplate blow-up.
   for g in gs:
    posting=protected_inv.get((ng,g),())
    if len(posting)<=C['inverted']['max_document_frequency']:
     for j in posting:
      if j!=i:votes[j]['protected_ngram'+str(ng)]+=1
   anchors=gs[:C['inverted']['internal_anchor_count_per_n']]
   for g in anchors:
    posting=inv.get((ng,g),())
    if len(posting)<=C['inverted']['max_document_frequency']:
     for j in posting:votes[j]['ngram'+str(ng)]+=1
   for g in anchors:
    post=inv[(ng,g)]
    if len(post)<=C['inverted']['max_document_frequency']:post.append(i)
  for j,vs in votes.items():
   if uf.find(i)==uf.find(j):continue
   hits=[algo for algo,v in vs.items() if v>=2]
   if hits:pairs[(min(i,j),max(i,j))].update(hits)
  for band,key in enumerate(mh.bands(t)):
   post=lsh[band][key]
   if len(post)<=C['inverted']['lsh_bucket_limit']:
    for j in post:
     if uf.find(i)!=uf.find(j):pairs[(min(i,j),max(i,j))].add('minhash_lsh')
   if len(post)<=C['inverted']['lsh_bucket_limit']:post.append(i)
  s=structure(t)
  if s:
   sk=sha(s);post=structure_index[sk]
   if len(post)<=16:
    for j in post:
     if uf.find(i)!=uf.find(j):pairs[(min(i,j),max(i,j))].add('structure')
   if len(post)<=16:post.append(i)
  if k%10000==0:print('RECALL',k,'pairs',len(pairs),'RSSGiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,2),flush=True)
 # Free bulky indices before fine comparisons. No low-confidence edge enters union-find.
 overflow={'protected_common_postings':sum(len(v)>32 for v in protected_inv.values()),'internal_common_postings':sum(len(v)>32 for v in inv.values()),'saturated_lsh_buckets':sum(len(v)>64 for b in lsh for v in b.values()),'internal_anchor_limit':32}
 del inv,protected_inv,lsh,structure_index;gc.collect()
 dump(REP/'recall_counts.json',{'unique_candidate_pairs':len(pairs),'exact_and_source_edges':exact_count,**overflow})
 masks=collections.Counter();review=set();near_count=0
 # Save recall state before fine comparisons so failures never require another full index build.
 with (CACHE/'recall_checkpoint.pkl').open('wb') as f:pickle.dump({'pairs':pairs,'parent':uf.parent,'overflow':overflow,'exact_count':exact_count},f,protocol=5)
 E.flush();shutil.copyfile(OUT/'pair_evidence.jsonl',CACHE/'exact_edges.jsonl')
 for d in docs:d['tests_sha']=json.loads(d['meta']).get('tests_sha')
 FINE_DOCS=docs
 def batches():
  chunk=[]
  for k,((i,j),algos) in enumerate(sorted(pairs.items())):
   if uf.find(i)==uf.find(j):continue
   chunk.append((k,i,j,sorted(algos)))
   if len(chunk)==256:yield chunk;chunk=[]
  if chunk:yield chunk
 ctx=multiprocessing.get_context('fork')
 with concurrent.futures.ProcessPoolExecutor(max_workers=C['workers'],mp_context=ctx) as pool:
  it=iter(batches());pending=collections.deque()
  for _ in range(C['workers']*2):
   chunk=next(it,None)
   if chunk:pending.append(pool.submit(fine_batch,chunk))
  while pending:
   for k,i,j,algos,status,ev in pending.popleft().result():
    if uf.find(i)==uf.find(j):continue
    a,b=docs[i],docs[j]
    emit(E,dict(a=a['id'],b=b['id'],a_n=i,b_n=j,algorithms=algos,classification=status,evidence=ev,protected_a=json.loads(a['protected']),protected_b=json.loads(b['protected'])))
    hist[status]+=1;masks[tuple(algos)]+=1
    if status=='CONFIRMED_NEAR_DUPLICATE':uf.union(i,j);near_count+=1
    elif status=='REVIEW_REQUIRED':review.update([i,j])
    if k%20000==0:print('DECIDE',k,dict(hist),flush=True)
   chunk=next(it,None)
   if chunk:pending.append(pool.submit(fine_batch,chunk))
 E.close()
 families=collections.defaultdict(list)
 for i in range(N):families[uf.find(i)].append(i)
 db.execute('CREATE TABLE families (n INTEGER PRIMARY KEY,family TEXT, review INTEGER, protection TEXT)')
 with open(OUT/'problem_family_map.jsonl','w') as f:
  for root,ids in sorted(families.items()):
   fid='pf_v02_'+sha(min(docs[i]['id'] for i in ids))[:24];protection=sorted({label for i in ids for label in json.loads(docs[i]['protected'])});rv=any(i in review for i in ids)
   for i in ids:
    db.execute('INSERT INTO families VALUES (?,?,?,?)',(i,fid,int(rv),json.dumps(protection)))
    emit(f,dict(id=docs[i]['id'],problem_family_id=fid,source=docs[i]['source'],locator=json.loads(docs[i]['locator']),review_required=rv,protection=protection))
 db.execute('CREATE INDEX family_idx ON families(family)');db.commit();measure('G1_G2_dedup',start,dict(records=N,families=len(families),exact_or_source_confirmed_edges=exact_count,near_confirmed_edges=near_count,candidate_classifications=dict(hist),algorithm_overlap=[{'algorithms':list(k),'pairs':v} for k,v in masks.items()],**overflow))
