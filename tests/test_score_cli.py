"""Offline regression for the public scoring entry point with synthetic submissions."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class ScoreCli(unittest.TestCase):
    def test_final_budget_and_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            def lines(name, items):
                path=work/name
                path.write_text("".join(json.dumps(r)+"\n" for r in items))
                return hashlib.sha256(path.read_bytes()).hexdigest()
            questions=[{"id":"q","problem":"What is 2 plus 2?"}]
            h=lines("prompts.jsonl",questions)
            g=lines("grading.jsonl",[{"id":"q","kind":"math","answer":"4"}])
            (work/"receipt.json").write_text(json.dumps({"files":{"prompts.jsonl":h,"grading.jsonl":g}}))
            batch=[]
            for i,t in enumerate(("eos","model_budget","observation_budget","eos")):
                batch.append(dict(id=f"q-{i}",question_id="q",draw=i,model_id="base",mode="sample",
                                  generation=r"The final answer is \boxed{4}.",termination=t,
                                  finish_reason="stop" if t=="eos" else "length",action_tokens=8,
                                  observation_tokens=0))
            bh=lines("batch.jsonl",batch)
            (work/"COMPLETE.json").write_text(json.dumps(dict(model="base",mode="sample",count=4,files={"batch.jsonl":bh})))
            decisions=work/"decisions.csv"
            decisions.write_text("model,mode,question_id,draw,score\n"+"".join(f"base,sample,q,{i},{s}\n" for i,s in enumerate([1,1,-1,-1])))
            dst=work/"scores.csv"
            subprocess.run([sys.executable,"-B",str(ROOT/"scripts/score_external.py"),"--run",tmp,"--data",tmp,"--out",str(dst),
                            "--adjudications",str(decisions),"--adjudications-sha256",hashlib.sha256(decisions.read_bytes()).hexdigest()],
                           check=True,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1"))
            with dst.open() as f:result=list(csv.DictReader(f))
            self.assertEqual([r["paper_v2"] for r in result],["1","0","0","-1"])
            self.assertEqual(result[0]["frozen"],"1")
