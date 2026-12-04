import os, sys
def worker(conn):
 from outcome import score
 conn.send(('READY',os.getpid()))
 while True:
  item=conn.recv()
  if item is None:return
  i,row=item
  try:z=score(row)
  except BaseException as e:z=dict(id=row['id'],correct=False,verdict='INCORRECT',reason='worker_exception',grading_exception=repr(e),extraction_failed=False,answer_correct_for_SELF=False)
  z['cpu_only']=not any(m in sys.modules for m in ['torch','vllm','transformers','peft']);conn.send(('RESULT',i,z))

def evaluate(rr):
 import runner
 runner.worker=worker;events=[];results={}
 for i,z in runner.guarded(rr,events):
  if 'correct' not in z:z=dict(id=rr[i]['id'],correct=False,verdict='INCORRECT',reason=z.get('reason','worker_failure'),grading_exception=z.get('grading_exception'),extraction_failed=False,answer_correct_for_SELF=False)
  results[i]=z
 return [results[i] for i in range(len(rr))],events
