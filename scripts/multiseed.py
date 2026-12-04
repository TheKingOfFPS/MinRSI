"""Summarize matched R14 seed estimates or within-seed gains from an aggregate score table."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys
from layout import configure
configure()
from measure import by_seed


def summarize(rows, left=None,right=None):
    values=defaultdict(dict);seen=set()
    for r in rows:
        seed=int(r["seed"]);arm=r["arm"]
        if seed not in (1,2,3):raise ValueError("Expected a dynamic seed in 1..3")
        metric=tuple(r[k] for k in ("scorer","mask","benchmark","metric"))
        k=metric,seed,arm
        if k in seen:raise ValueError("Repeated seed/arm cell")
        seen.add(k)
        n,correct,unknown=(int(r[k]) for k in ("n","correct","unresolved"))
        if min(n,correct,unknown)<0 or correct+unknown>n:raise ValueError("Invalid count cell")
        if n:
            values[metric][seed,arm]=(correct/n,(correct+unknown)/n,n)
        else:
            values[metric][seed,arm]=None
    for metric,cells in sorted(values.items()):
        arms=[right+" - "+left] if left else sorted({arm for _,arm in cells})
        for arm in arms:
            lo=[];hi=[];used=[];confirmed=[]
            for seed in (1,2,3):
                if left:
                    a=cells.get((seed,left));b=cells.get((seed,right))
                    if not a or not b:continue
                    if a[2]!=b[2]:raise ValueError("Unequal arm denominators")
                    lo.append(b[0]-a[1]);hi.append(b[1]-a[0]);confirmed.append(b[0]-a[0])
                else:
                    a=cells.get((seed,arm))
                    if not a:continue
                    lo.append(a[0]);hi.append(a[1]);confirmed.append(a[0])
                used.append(seed)
            exact=lo==hi
            yield [*metric,arm,",".join(map(str,used)),len(used),by_seed(lo)["mean"],by_seed(hi)["mean"],
                   by_seed(lo)["sd"] if exact else None, min(lo,default=None), max(hi,default=None),by_seed(confirmed)["mean"],by_seed(confirmed)["sd"]]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("table",type=Path)
    p.add_argument("--left");p.add_argument("--right");a=p.parse_args()
    if bool(a.left)!=bool(a.right):p.error("Provide both arms for within-seed gains")
    out=csv.writer(sys.stdout)
    out.writerow(["scorer","mask","benchmark","metric","arm","seeds","n_seeds","mean_lower","mean_upper","sd_resolved","min_lower","max_upper","confirmed_mean","confirmed_sample_sd"])
    with a.table.open() as f:out.writerows(summarize(csv.DictReader(f),a.left,a.right))


if __name__=="__main__":main()
