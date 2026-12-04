"""Run the unchanged RSI math evaluator in a CPU-only interpreter, independent of vLLM."""
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import uuid

MODULES = {'rsi_common': ('src/text/rsi_common.py', '2e2892a95df10d0f9d067d922db848c84069629fd160651458dad181f7a14da2'), 'common': ('src/scoring/common.py', '3322f5503f4dd786d376db17aa47c0fac90fca07ae963398a7e82625c7ae8bf6'), 'mathbase_score_audit_v1.v12.answer_parser': ('src/scoring/mathbase_score_audit_v1/v12/answer_parser.py', 'a879a0ac1ca05bcd3bcb22c011fbe697168a805b1d52ab2640539db8482ee6e8'), 'outcome': ('src/scoring/outcome.py', 'bb510abe1f130f3e5aca87bb8da04f34bc2c89a3e4630a1667bf5e1dcf2414a3'), 'mathbase_outcome_v1.outcome': ('src/scoring/mathbase_outcome_v1/outcome.py', 'f5c5006216456c38af038c4c0b3cbf318924278c05d26eaac9dbe8d7232c3a08'), 'shadow_score': ('src/scoring/shadow_score.py', '587a7466128520e5c35d35eb69e12e56d4b0ad59c032abc95a523b817d437fa9'), 'runner': ('src/scoring/runner.py', '9b1f0279784c0bce29a327d8e6da96a97a1b3cc2630bb6d3f8e77af1530992cb'), 'reward': ('src/text/reward.py', '027e19f9abca1907f61d56235a4882af3596e94f4a50c79b03e07b653e522f29')}
PACKAGES = {"math-verify":"math_verify","sympy":"sympy","latex2sympy2_extended":"latex2sympy2_extended",
            "antlr4-python3-runtime":"antlr4","mpmath":"mpmath"}
REQUIRED = {"math-verify":"0.9.0","sympy":"1.14.0"}
_receipts=[]


class ScorerSystemError(RuntimeError):
    pass


def require(ok,message):
    if not ok:
        raise ScorerSystemError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def bootstrap(root):
    # No GPU process imports these bare legacy module names. Give this dedicated
    # interpreter an explicit absolute search order and verify each resolved file.
    require(sys.flags.isolated and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU isolated interpreter required")
    for _name,(rel,h) in MODULES.items():
        require(sha(root/rel)==h,"frozen module differs: "+rel)
    dirs=['src/text','src/scoring']
    paths=[str(root/d) for d in dirs if (root/d).is_dir()]
    sys.path[:]=paths+[p for p in sys.path if p and p not in paths]
    files={}
    for name,(rel,h) in MODULES.items():
        m=importlib.import_module(name); path=Path(m.__file__).resolve()
        require(path==(root/rel).resolve(),"import origin mismatch: "+name)
        files[name]={"file":str(path),"sha256":h}
    require(callable(sys.modules["common"].parse_math),"legacy common lacks parse_math")
    packages={}
    for dist,name in PACKAGES.items():
        m=importlib.import_module(name)
        path=Path(m.__file__).resolve()
        d=importlib.metadata.distribution(dist)
        require(d.version==REQUIRED.get(dist,d.version),"unexpected version: "+dist)
        require(any(path==d.locate_file(f).resolve() for f in (d.files or ()) if str(f).endswith(name+"/__init__.py")),
                "distribution/module origin differs: "+dist)
        packages[dist]={"version":d.version,"file":str(path),"sha256":sha(path)}
    return {"pid":os.getpid(),"python":sys.version,"executable":sys.executable,"modules":files,"packages":packages}


def verified_worker(conn):
    # Keep the READY, timeout, restart, scoring, retry and result formats of the
    # frozen worker. Each actual spawned process attests before receiving work.
    provenance=bootstrap(Path(__file__).resolve().parents[2])
    path=Path(os.environ["RSI_SCORER_ATTEST_DIR"])/(uuid.uuid4().hex+".json")
    path.write_text(json.dumps(provenance))
    sys.modules["reward"].worker(conn)


def reject_systemic(results):
    bad=[r for r in results if r["status"]=="system_fault"]
    module_errors={"ImportError","ModuleNotFoundError","AttributeError","NameError"}
    if any(r.get("reason") in module_errors or "attempted relative import" in str(r.get("detail","")) for r in bad):
        raise ScorerSystemError("scoring import or implementation failure")
    # Duplicated post-observation diagnostics must not multiply the count of
    # failing items. A single invalid Gold remains an unresolved frozen score.
    affected={r["id"].removesuffix("::post") for r in bad}
    all_ids={r["id"].removesuffix("::post") for r in results}
    single_gold=(bad and all(r.get("reason")=="gold_unparsed" for r in bad)
                 and len({identity.rsplit("::",1)[0] for identity in affected})==1)
    if not single_gold and len(affected)>=max(2,math.ceil(len(all_ids)/4)):
        raise ScorerSystemError(f"systemic scoring faults on {len(affected)} of {len(all_ids)} rollout identities")


def child_main():
    requests=json.load(sys.stdin)
    root=Path(__file__).resolve().parents[2]
    parent=bootstrap(root)
    runner=sys.modules["runner"]; guarded=runner.guarded
    def checked_guarded(payload,events):
        runner.worker=verified_worker
        yield from guarded(payload,events)
    runner.guarded=checked_guarded
    with tempfile.TemporaryDirectory(prefix="rsi-scorer-workers-") as td:
        os.environ["RSI_SCORER_ATTEST_DIR"]=td
        scores,events=sys.modules["reward"].evaluate(requests)
        workers=[json.loads(p.read_text()) for p in sorted(Path(td).glob("*.json"))]
    require(workers,"scorer did not start an attested spawn worker")
    for w in workers:
        require(w["modules"]==parent["modules"] and w["packages"]==parent["packages"] and w["executable"]==parent["executable"],
            "spawned scoring worker differs from the scoring parent")
    provenance={"parent":parent,"workers":[w["pid"] for w in workers],"worker_count":len(workers),
                "verified_each_worker":True,"implementation_sha256":sha(Path(__file__))}
    print(json.dumps({"scores":scores,"events":events,"provenance":provenance},ensure_ascii=False,allow_nan=False))


def evaluate(requests):
    if not requests:
        return [],[]
    ids=[r["id"] for r in requests]
    require(len(set(ids))==len(ids),"duplicate score request")
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    proc=subprocess.Popen([sys.executable,"-I","-B",str(Path(__file__).resolve()),"--child"],
        env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:
        out,err=proc.communicate(json.dumps(requests,ensure_ascii=False,allow_nan=False).encode(),
                                 timeout=200+60*math.ceil(len(requests)/8))
    except BaseException as error:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        if isinstance(error,subprocess.TimeoutExpired):
            raise ScorerSystemError("isolated scoring service deadline exceeded") from error
        raise
    if proc.returncode:
        raise ScorerSystemError("isolated scoring subprocess failed: "+err.decode(errors="replace")[-1500:])
    try:
        data=json.loads(out)
    except ValueError as e:
        raise ScorerSystemError("malformed scorer reply") from e
    require([r["id"] for r in data["scores"]]==ids,"scoring response order differs")
    p=data["provenance"]
    require(p["verified_each_worker"] and p["worker_count"]>0 and p["implementation_sha256"]==sha(Path(__file__)),
            "missing scorer provenance")
    _receipts.append(p)
    reject_systemic(data["scores"])
    return data["scores"],data["events"]


def take_receipts():
    values=list(_receipts)
    _receipts.clear()
    return values


def healthcheck():
    samples=[dict(id="health-"+str(i),kind="math",problem="What is six times seven?",answer="42",
                  generation="The final answer is $"+chr(92)+"boxed{"+v+"}$.",finish_reason="stop")
             for i,v in enumerate(("42","41"))]
    values,_=evaluate(samples)
    require([r["reward"] for r in values]==[1,0],"frozen arithmetic controls failed")
    return _receipts[-1]


def cold_after_vllm():
    require("vllm" in sys.modules,"vLLM must already be initialized by caller")
    require("reward" not in sys.modules,"cold check requires a controller without pre-imported reward")
    from importlib.machinery import PathFinder
    spec=PathFinder.find_spec("common",sys.path)
    original_import=getattr(sys.modules.get("common"),"__file__",None)
    proof=healthcheck()
    require("reward" not in sys.modules,"scorer contaminated controller module cache")
    return {"status":"PASS","vllm_module":getattr(sys.modules["vllm"],"__file__",None),
        "controller_common_candidate":getattr(spec,"origin",None),"controller_loaded_common":original_import,
        "controller_reward_preimported":False,"score_provenance":proof}


if __name__=="__main__":
    require(sys.argv[1:]==["--child"],"use evaluate() or healthcheck()")
    child_main()
