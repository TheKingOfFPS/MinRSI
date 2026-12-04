from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from layout import configure
configure()
from entropy import distribution
from ledger import summarize
from measure import by_seed,index,paths,prefix_metrics,strategy,tools
from fences import classify


class AnalysisTest(unittest.TestCase):
    def test_fence_paths(self):
        m=chr(96)*3;c=m+"python\nprint(1)\n"+m+"\n"+m+"output\n1\n"+m
        make=lambda s,v:index([dict(question_id="sample",draw=0,generation=s,reward=v)])
        self.assertEqual(classify(c),(True,True,True))
        value=paths(make("",0),make(c,1),make("",1))
        self.assertEqual(len(value),8);self.assertEqual(value["010"]["r0_r5"]["wrong_to_right"],1)
        self.assertEqual(value["010"]["r15"]["n"],1)
        self.assertIsNone(strategy([])["python_rate"])
        with self.assertRaises(ValueError):paths(make("",1),{},{})

    def test_metrics(self):
        x=prefix_metrics({"q":{i:1 if i==9 else None if i==6 else 0 for i in range(32)}},32)
        self.assertEqual(x["Pass@8"]["unknown"],1);self.assertEqual(x["Pass@32"]["correct"],1)
        self.assertEqual(x["Avg@32"]["n"],32)
        self.assertIsNone(by_seed([.3])["sd"])
        self.assertAlmostEqual(by_seed([.2,.4,.6])["sd"],.2)
        self.assertEqual(distribution([0.,1.])["p50"],.5)
        self.assertEqual(distribution([]),{"count":0})

    def test_tool_errors(self):
        events=[dict(status="error",code_executed=True,obs_tokens=4),
                dict(status="ok",code_executed=True,obs_tokens=3)]
        value=tools([dict(tool_calls=events,score={"reward":0})])
        self.assertEqual(value["executed"],2)
        self.assertEqual(value["later_execution_success"],1);self.assertEqual(value["later_execution_success_final_correct"],0)

    def test_seed_effects(self):
        from multiseed import summarize as cross
        base=dict(scorer="semantic",mask="Full",benchmark="sample",metric="Greedy",n="5",unresolved="0")
        rows=[dict(base,seed=s,arm=a,correct=c) for s,a,c in [(1,"A",2),(1,"B",3),(3,"A",1),(3,"B",3)]]
        result=list(cross(rows,"A","B"))[0]
        self.assertEqual(result[5:7],["1,3",2])
        self.assertAlmostEqual(result[7],.3)
        self.assertAlmostEqual(result[9],(2**.5)/10)
        rows[0]["unresolved"]="1"
        self.assertIsNone(list(cross(rows,"A","B"))[0][9])

    def test_shared_prefix_cost(self):
        r=dict(receipt_sha256="f"*64,measure="device_occupancy",resource="A100",phase="training",seconds="1800",device_count="1")
        self.assertEqual(summarize([r,r])[("training","device_occupancy","A100")],.5)
        with self.assertRaises(ValueError):summarize([r,dict(r,seconds="300")])


if __name__=="__main__":unittest.main()
