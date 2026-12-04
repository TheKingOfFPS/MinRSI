"""Reproduce strategy, matched execution gain and stability statistics from authorized traces."""
import argparse
import json
from pathlib import Path
from layout import configure
configure()
from rsi_common import jsonl
from measure import index, key, paths, reward, stability, strategy, tools, transitions
from stage1_zeroshot_tir import verify_shared_pair
from stage1_metrics import compare


def rows(paths):
    for p in paths:
        yield from jsonl(p)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="cmd",required=True)
    for name in ("strategy","tools","paths","paired","stability"):
        cmd=sub.add_parser(name)
        fields={"strategy":["rows"],"tools":["rows"],"paths":["r0","r5","r15"],
                "paired":["parent","child"],"stability":["r16","r17","gold"]}[name]
        for field in fields:cmd.add_argument("--"+field,nargs="+",required=True,type=Path)
        if name=="paired":cmd.add_argument("--same-prefix",action="store_true",help="Verify the physical parent response digest and tokens")
    a=p.parse_args()
    if a.cmd in ("strategy","tools"):
        value=(strategy if a.cmd=="strategy" else tools)(rows(a.rows))
    elif a.cmd=="paths":
        value=paths(*(index(rows(x)) for x in (a.r0,a.r5,a.r15)))
    elif a.cmd=="stability":
        value=stability(index(rows(a.r16)),index(rows(a.r17)),{q["id"]:q for q in rows(a.gold)})
    else:
        left=index(rows(a.parent));right=index(rows(a.child))
        if left.keys()!=right.keys():raise ValueError("Unequal draw membership")
        if a.same_prefix:
            for k in left:verify_shared_pair(left[k],right[k])
        value=transitions([reward(r) for r in left.values()],[reward(right[k]) for k in left])
        paired,_=compare(((k,reward(left[k]),reward(right[k])) for k in left), {k:k[0] for k in left})
        value.update(n=len(left),physical_prefix_verified=a.same_prefix,paired_estimate=paired)
    print(json.dumps(value,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
