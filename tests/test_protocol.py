import csv
import gzip
import json
from pathlib import Path
import random
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from layout import configure,read,sha
configure()
sys.path.append(str(ROOT/"profiles/shuffled"))
from reward_assignment import assign
from prepare import course
from stage1_zeroshot_tir import score_rows
from rsi_common import digest
from tir_engine import native_requests
from score_external import scoring_text
from batching import batches
from seeds import sampler_seed


def group(q,truth):
    result=[]
    for d,x in enumerate(truth):
        uid=f"{q}::1:7:train:{d}"
        result.append(dict(id=uid,question_id=q,draw=d,family=q,policy_version=7,problem="synthetic",
                           score=dict(id=uid,reward=x),token_ids=[d],prompt_token_sha256="synthetic",logprobs=[-.5]))
    return result


class ProtocolTest(unittest.TestCase):
    def test_shuffling(self):
        groups=[group("a",[0,0,0,1,0,1,0,1]),group("b",[1]*8),group("c",[0]*8)]
        mode=dict(mode="within_group_shuffle",shuffle_seed=20261130)
        state=random.getstate()
        opts,audit=assign(groups,1,7,7,mode)
        self.assertEqual(random.getstate(),state)
        self.assertEqual((opts,audit),assign(groups,1,7,7,mode))
        self.assertEqual(len(set(a["permutation_seed_hex"] for a in audit)),3)
        for g,a in zip(opts,audit):
            self.assertCountEqual(a["true_rewards"],a["optimization_rewards"])
            self.assertEqual([r["score"]["reward"] for r in g],a["optimization_rewards"])
            self.assertTrue(all(set(x["score"])=={"reward"} for x in g))
        same,_=assign(groups,1,7,7,dict(mode="true",shuffle_seed=20261130))
        self.assertEqual([v["score"]["reward"] for v in same[0]],audit[0]["true_rewards"])
        bad=group("a",[0,0,None,1,1,1,0,1])
        self.assertTrue(all(v["score"]["reward"] is None for v in assign([bad],1,7,7,mode)[0][0]))
        with self.assertRaises(RuntimeError):assign([groups[0][:-1]],1,7,7,mode)

    def test_course(self):
        state={str(i):{"eligible":("challenge" if i%3 else "boundary")} for i in range(48)}
        quotas={"global":3,"boundary":6,"challenge":3}
        a=course(state,1,quotas);b=course(dict(reversed(list(state.items()))),1,quotas)
        self.assertEqual(a,b);self.assertEqual(len({r["family"] for r in a}),12)

    def test_masked_objective(self):
        import torch
        from loss import advantages,objective
        a=advantages(torch.tensor([[0.0]*4+[1.0]*4]))
        self.assertEqual(a.sum().item(),0)
        lp=torch.tensor([0.,0.,0.],requires_grad=True);mask=torch.tensor([True,False,True])
        loss,_=objective(lp,torch.zeros(3),torch.ones(3),3000,mask)
        loss.backward()
        self.assertAlmostEqual(loss.item(),-2/3000)
        self.assertEqual(lp.grad[1].item(),0)
        self.assertLess(lp.grad[-1].item(),0)

    def test_native_trigger(self):
        mark=chr(96)*3;code=mark+"python\nprint(2)\n"+mark+"\n"
        for bad in (code,"a "+mark+"output",mark+"python\n"+mark+"output\n",code+"explanation\n"+mark+"output\n"):
            self.assertEqual(native_requests(bad)[0],[])
        self.assertEqual(native_requests(code+mark+"output\n")[0][0][0].strip(),"print(2)")

    def test_projection(self):
        inp="six times seven?"; gold={"q":dict(id="q",kind="math",answer="42",problem_sha=digest(inp))}
        r=dict(id="r",question_id="q",infra_fault=None,generation="42",tool_calls=[{"status":"ok"}],
               scoring_generation="I will calculate.",post_tool_scoring_text="",finish_reason="stop")
        captured=[]
        def spy(rows):
            captured.extend(rows)
            return [dict(id=a["id"],reward=0,status="incorrect") for a in rows],[]
        self.assertNotIn("42",scoring_text(r))
        score_rows([r],{"q":{"problem":inp}},gold,spy)
        self.assertTrue(all("42" not in x["generation"] for x in captured))
        with self.assertRaises(ValueError):scoring_text({k:v for k,v in r.items() if k!="scoring_generation"})

    def test_external_scope(self):
        with gzip.open(ROOT/"manifests/formal96.csv.gz","rt") as f:list_all=[r["id"] for r in csv.DictReader(f)]
        contest=read(ROOT/"configs/formal96/contest.json")
        self.assertEqual(len(set(list_all)),14810);self.assertEqual(len(set(contest)),130)
        self.assertLessEqual(set(contest),set(list_all))
        for ids,mode,total in [(list_all,"greedy",14810),(contest,"sample",4160)]:
            bs=list(batches(ids,mode,96));self.assertEqual(sum(len(q)*k for q,_,k in bs),total)
            self.assertTrue(all(len(q)*k<=96 for q,_,k in bs))
        self.assertEqual(sampler_seed("q",4),int(digest([20261127,"q",4])[:8],16))
        with gzip.open(ROOT/"manifests/external_membership.csv.gz","rt") as f:aliases=list(csv.DictReader(f))
        self.assertEqual(len({r["benchmark"] for r in aliases}),24)
        self.assertEqual({r["question_id"] for r in aliases if r["Full"]=="1"},set(list_all))
        self.assertEqual(len({r["question_id"] for r in aliases}-set(list_all)),12)
        self.assertTrue(all(not any(r[k]=="1" for k in list(r)[5:]) for r in aliases if r["Full"]=="0"))

    def test_config(self):
        c=read(ROOT/"configs/formal96/engine.json")
        self.assertEqual((c["batch_invariant"],c["request_width"],c["max_num_seqs"],c["max_num_batched_tokens"],c["gpu_memory_utilization"],c["enforce_eager"],c["cuda_graph"],c["attention"]),(True,96,128,8192,.94,True,False,"TRITON_ATTN"))
        seeds=[read(ROOT/f"configs/text/dynamic-s{i}.json")["seed"] for i in (1,2,3)]
        self.assertEqual(len(set(seeds)),3)
        cp=list(csv.DictReader((ROOT/"manifests/checkpoints.csv").read_text().splitlines()))
        for i in (1,2,3):
            cfg=read(ROOT/f"configs/online/online-s{i}.json")
            rows=[r for r in cp if r["lineage"]==f"Text-s{i}" and r["step"]=="625"]
            self.assertEqual([r["manifest_sha256"] for r in rows],[cfg["historical_r5_manifest"]])
        self.assertEqual(read(ROOT/"configs/online/online-s1.json")["first_step"],751)


if __name__=="__main__":unittest.main()
