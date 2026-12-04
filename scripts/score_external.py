"""Offline rule scoring for completed formal96 shards. Optional final decisions are supplied locally."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from layout import configure, data_path, read, require, sha
configure()
from rsi_common import jsonl


def scoring_text(r):
    if "scoring_generation" in r:
        return r["scoring_generation"]
    require(not r.get("tool_calls") and not r.get("observation_tokens"), "Tool projection missing")
    return r["generation"]


def paper_outcome(termination, semantic):
    """Apply the frozen v2 rule to one response, preserving unresolved outcomes."""
    if not isinstance(termination, str) or not termination:
        raise ValueError("Missing canonical termination")
    if semantic not in (-1, 0, 1, None):
        raise ValueError("Invalid semantic verdict")
    if termination in ("model_budget", "observation_budget"):
        return 0
    return "" if semantic is None else semantic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","data","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--adjudications",type=Path,help="CSV of model, mode, question_id, draw, score; one final decision per draw")
    p.add_argument("--adjudications-sha256",help="Expected digest of authorized decisions")
    args=p.parse_args();out=data_path(args.out); final={};complete=read(args.run/"COMPLETE.json")
    inputs=read(args.data/"receipt.json")
    for name in ("prompts.jsonl","grading.jsonl"):
        require(sha(args.data/name)==inputs["files"][name],"Unbound input")
    qs={r["id"]:r["problem"] for r in jsonl(args.data/"prompts.jsonl")}
    gold={r["id"]:r for r in jsonl(args.data/"grading.jsonl")}
    if args.adjudications:
        require(sha(args.adjudications)==args.adjudications_sha256,"Final decision file differs")
        with args.adjudications.open() as f:
            for r in csv.DictReader(f):
                if (r["model"],r["mode"])!=(complete["model"],complete["mode"]):continue
                k=r["question_id"],int(r["draw"]);v=int(r["score"])
                require(k not in final and v in (-1,0,1),"Invalid or repeated adjudication")
                final[k]=v
    from score_isolation import evaluate as frozen
    from ext_reward import evaluate as external
    out.parent.mkdir(parents=True,exist_ok=True)
    require(not out.exists(),"Choose a fresh score table")
    fields=["model","mode","question_id","draw","frozen","external_v21","semantic","paper_v2","termination","frozen_status","external_status","generation_tokens","observation_tokens"]
    seen=set()
    with TemporaryDirectory(dir=out.parent) as tmp:
        interim=Path(tmp)/"score.csv"
        with interim.open("w",newline="") as f:
            w=csv.DictWriter(f,fields);w.writeheader()
            for name,h in sorted(complete["files"].items()):
                file=args.run/name
                require(sha(file)==h,"Committed response file differs")
                rows=list(jsonl(file)); batch=[]
                for r in rows:
                    q=r["question_id"]; k=q,r["draw"]
                    require(k not in seen and r["model_id"]==complete["model"] and r["mode"]==complete["mode"],"Wrong trajectory identity")
                    seen.add(k)
                    if r.get("infra_fault") or gold[q].get("answer") is None:continue
                    batch.append(dict(gold[q],id=r["id"],problem=qs[q],generation=scoring_text(r),finish_reason=r["finish_reason"]))
                a,_=frozen(batch) if batch else ([],[]);b,_=external(batch) if batch else ([],[])
                av={v["id"]:v for v in a};bv={v["id"]:v for v in b}
                for r in rows:
                    k=r["question_id"],r["draw"];a=av.get(r["id"],{});b=bv.get(r["id"],{})
                    def code(x):return -1 if x.get("reward") is None else x["reward"]
                    w.writerow(dict(model=complete["model"],mode=complete["mode"],question_id=k[0],draw=k[1],
                       frozen=code(a),external_v21=code(b),semantic=final.get(k,""),termination=r["termination"],paper_v2=paper_outcome(r["termination"],final.get(k)),frozen_status=a.get("status","unresolved"),
                       external_status=b.get("status","unresolved"),generation_tokens=r["action_tokens"],observation_tokens=r["observation_tokens"]))
        require(len(seen)==complete["count"] and (not args.adjudications or final.keys()==seen),"Incomplete decision coverage")
        import os
        os.link(interim,out)


if __name__=="__main__":
    main()
