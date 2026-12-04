from pathlib import Path
import os
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from layout import configure
configure()


class EntrypointTest(unittest.TestCase):
    def test_profile_imports(self):
        profiles={
            "dynamic-s1":"train,engine,evaluation,early_stop","dynamic-s2":"train,engine,evaluation,early_stop",
            "dynamic-s3":"train,engine,evaluation,early_stop","uniform":"train,engine,prepare",
            "shuffled":"train,engine,reward_assignment,ratio_diagnostics","online-s1-r6":"online_train,online_engine,online_eval,tir_bridge,sandbox",
            "online-s1":"online_train,online_engine,online_eval,online_trainer,r6_parent",
            "online-s2":"online_train,online_engine,online_eval,online_trainer","online-s3":"online_train,online_engine,online_eval,online_trainer",
            "formal-online":"online_engine,formal_check,torl,official,runtime","zero-shot":"archive_parent,tir_engine,stage1_zeroshot_tir",
            "data":"algorithms,algorithms_recall_v021,family_kernel,numina_quality","analysis":"exact,panel_kernel,fences,measure,stability,stage1_metrics"}
        for p,mods in profiles.items():
            with self.subTest(profile=p):
                txt=p if p.startswith("dynamic") or p in ("uniform","shuffled") else "dynamic-s"+(p[-1] if p in ("online-s2","online-s3") else "1")
                code=f"import sys,importlib;sys.path.insert(0,'scripts');import layout;layout.configure({txt!r},{p!r});[importlib.import_module(m) for m in {mods.split(',')!r}]"
                env=dict(os.environ,CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
                pr=subprocess.run([sys.executable,"-B","-c",code],cwd=ROOT,env=env,text=True,capture_output=True)
                self.assertEqual(pr.returncode,0,pr.stderr)

    def test_cpu_verifiers(self):
        from score_isolation import healthcheck
        from ext_reward import score
        healthcheck()
        r=dict(id="a",kind="math",problem="Compute 3 times 7.",answer="21",finish_reason="stop")
        for val,expected in (("21",1),("22",0)):
            self.assertEqual(score(dict(r,generation="The final answer is "+chr(92)+"boxed{"+val+"}."))["reward"],expected)


if __name__=="__main__":unittest.main()
