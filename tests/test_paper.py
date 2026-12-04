import csv
import gzip
import json
import sys
import unittest
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from score_external import paper_outcome
from measure import prefix_metrics


class PaperProtocol(unittest.TestCase):
    def test_canonical_termination(self):
        for v in (0,1,-1,None):
            for t in ("observation_budget","model_budget"):
                self.assertEqual(paper_outcome(t,v),0)
        self.assertEqual(paper_outcome("eos",None),"")
        self.assertEqual(paper_outcome("eos",1),1)
        self.assertEqual(paper_outcome("eos",-1),-1)
        with self.assertRaises(ValueError): paper_outcome(None,1)

    def test_prefix(self):
        draws={i:0 for i in range(32)}
        draws[0]=None
        draws[8]=1
        v=prefix_metrics({"a":draws},32)
        self.assertEqual(v["Avg@32"]["rate_bounds"],[1/32,2/32])
        self.assertEqual(v["Pass@8"]["rate_bounds"],[0,1])
        self.assertEqual(v["Pass@32"]["rate_bounds"],[1,1])

    def test_uniform_without_replacement(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location("uniform_course", ROOT/"profiles/uniform/prepare.py")
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        state={str(i):{} for i in range(2100)}
        a=mod.course(state,1)
        self.assertEqual(a,mod.course(dict(reversed(list(state.items()))),1))
        self.assertEqual(len({x["family"] for x in a}),2000)
        self.assertEqual({x["role"] for x in a},{"global"})

    def test_r5_state_and_quarantine(self):
        from online_state import fork_r5, digest
        from unittest.mock import patch
        st={"scores":[10], "decision":"continue", "family_states":{"x":1,"y":2}, "train_quarantine":{"y"}, "step":625}
        schedule=[{"family":"x","role":"global","actual_role":"global"}]
        with patch("online_state.course",return_value=schedule) as course, patch("online_state.R6_FAMILIES",digest(schedule)):
            new=fork_r5(st,"test-run")
        course.assert_called_once_with({"x":1},6)
        self.assertEqual((new["step"],new["generation"],new["offset"],new["text_scores"]),(625,6,0,[10]))
        self.assertEqual(new["tir_scores"],[])
        self.assertNotIn("generation",st)

    def test_release_hashes_and_roster(self):
        import hashlib
        release=json.loads((ROOT/"results/release.json").read_bytes())
        for item in release["tables"]:
            self.assertEqual(hashlib.sha256((ROOT/item["file"]).read_bytes()).hexdigest(),item["public_sha256"])
        with (ROOT/"manifests/models.csv").open() as f:
            models={r["model"] for r in csv.DictReader(f)}
        self.assertEqual(models,set(json.loads((ROOT/"configs/formal96/models.json").read_bytes())))

    def test_hub_adapter_bindings(self):
        from pathlib import Path
        from unittest.mock import patch
        from evaluate_external import verify_adapter

        models = json.loads((ROOT / "configs/formal96/models.json").read_text())
        with (ROOT / "manifests/checkpoints.csv").open(newline="") as stream:
            weights = {r["adapter_sha256"]: r for r in csv.DictReader(stream) if r["hub_subfolder"]}
        self.assertEqual(len(weights), 97)
        self.assertEqual(len({r["hub_subfolder"] for r in weights.values()}), 97)
        directory = Path("adapter")
        def check(model, weight, config):
            files = {"adapter_model.safetensors": weight, "adapter_config.json": config}
            with patch("evaluate_external.sha", side_effect=lambda path: files[path.name]):
                return verify_adapter(model, directory)

        covered = 0
        for name, entry in models.items():
            weight = entry.get("adapter_sha256")
            if weight not in weights:
                continue
            with self.subTest(model=name):
                row = weights[weight]
                historical = row["adapter_config_sha256"]
                portable = row["portable_config_sha256"]
                self.assertEqual(entry["adapter_config_sha256"], historical)
                self.assertEqual(check(entry, weight, historical), historical)
                self.assertEqual(check(entry, weight, portable), portable)
                foreign = next(r["portable_config_sha256"] for r in weights.values()
                               if r["portable_config_sha256"] != portable)
                with self.assertRaises(ValueError):
                    check(entry, weight, foreign)
                with self.assertRaises(ValueError):
                    check(entry, "wrong-weight", portable)
                with self.assertRaises(ValueError):
                    verify_adapter(entry, None)
                covered += 1
        self.assertEqual(covered, 15)
        self.assertIsNone(verify_adapter(models["base"], None))
        with self.assertRaises(ValueError):
            verify_adapter(models["base"], directory)
        tina = models["tina"]
        self.assertEqual(check(tina, tina["adapter_sha256"], tina["adapter_config_sha256"]),
                         tina["adapter_config_sha256"])
        with self.assertRaises(ValueError):
            check(tina, tina["adapter_sha256"], portable)

    def test_observation_consumes_budget(self):
        from online_engine import validate_online_trace
        from rsi_common import digest
        prompt=[4,5]
        a=dict(role="model",event="native_tool",start=0,end=1,accepted_ids=[6],remaining_before=3,
               remaining_after=2,context_remaining_after=4093,policy_version=1,adapter_sha256="test",
               seed=7,request_id="a",input_ids=prompt,emitted_ids=[6],physical_sampled_tokens=1,
               accepted_text="code",emitted_logprobs=[-0.5])
        b=dict(role="observation",event="injected",start=1,end=3,accepted_ids=[7,8],remaining_before=2,
               remaining_after=0,context_remaining_after=4091)
        r=dict(protocol="online_native_v1",policy_version=1,prompt_ids=prompt,prompt_token_sha256=digest(prompt),
               token_ids=[6,7,8],loss_mask=[1,0,0],logprobs=[-0.5,0.,0.],max_completion_tokens=3,
               temperature=1.,top_p=1.,seed=7,adapter_sha256="test",segments=[a,b],action_tokens=1,
               observation_tokens=2,sampled_tokens=1,discarded_tokens=0,
               scoring_generation="code"+chr(10)+"[tool_output_omitted]"+chr(10)+chr(96)*3+chr(10),
               tool_calls=[dict(turn=1,obs_tokens=2,status="ok",session_id="synthetic")])
        validate_online_trace(r,policy_version=1)
        b["remaining_after"]=2
        with self.assertRaises((ValueError,RuntimeError)):validate_online_trace(r,policy_version=1)

    def test_alias_denominators(self):
        from aggregate import aggregate
        members=[dict(question_id="q",alias=str(i),benchmark="math",math_subject="Algebra",math_level="Level 1",Full="1") for i in range(2)]
        cells={b:r for b,metric,r in aggregate({"q":{0:1}},members,"Full","greedy",[])}
        self.assertEqual(cells["ALL unique"]["n"],1)
        self.assertEqual(cells["math"]["correct"],2)
        self.assertEqual(cells["MATH subject / Algebra"]["n"],2)

    def test_public_results(self):
        with (ROOT/"results/external/benchmark_scores_all.csv").open() as f:
            rows=list(csv.DictReader(f))
        models={r["model"] for r in rows}
        self.assertEqual(len(models),27)
        for row in rows:
            n=int(row["n"]); c=int(row["correct"]); u=int(row["unresolved"])
            self.assertEqual(n,c+u+int(row["wrong"]))
            if n:
                self.assertAlmostEqual(float(row["lower"]),c/n)
                self.assertAlmostEqual(float(row["upper"]),(c+u)/n)
        base=[r for r in rows if r["mask"]=="Full" and r["benchmark"]=="ALL unique" and r["metric"] in ("Avg@32","Greedy Accuracy")]
        self.assertEqual(len(base),54)
        self.assertEqual([sum(int(r[k]) for r in base) for k in ("n","correct","wrong","unresolved")],[512190,280842,231014,334])
