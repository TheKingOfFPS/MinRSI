"""Bind the two R5 Unified Audit score vectors to their common physical parent."""
import argparse
from pathlib import Path
from layout import read,require,sha,data_path
import json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("text","tir","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();ta=a.text/"COMPLETE.json";tb=a.tir/"COMPLETE.json";x=read(ta);y=read(tb)
    c=x["config"];d=y["config"]
    require(c["mode"]=="native" and d["mode"]=="zero-shot" and d["parent"]==sha(ta)
            and c["generation"]==d["generation"]==5 and c["suite"]==d["suite"]=="unified"
            and c["checkpoint"]==d["checkpoint"] and x["scores"].keys()==y["scores"].keys() and len(x["scores"])==5292,"Invalid R5 pair")
    for root,doc in [(a.text,x),(a.tir,y)]:
        require(all(sha(root/k)==v for k,v in doc["files"].items()),"Changed baseline member")
    out=data_path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:
        json.dump(dict(r5_manifest_sha256=c["checkpoint"],receipts=[sha(ta),sha(tb)],
                       arms={arm:{k:v[0] for k,v in doc["scores"].items()} for arm,doc in [("text",x),("tir",y)]}),f)


if __name__=="__main__":
    main()
