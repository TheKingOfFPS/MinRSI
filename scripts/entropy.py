"""Summarize existing exact token entropy arrays and per-rollout means from the fixed 128 x 8 panel."""
import argparse
import json
from pathlib import Path
from statistics import mean
from layout import ROOT,configure,read,require
configure()
from rsi_common import jsonl


def distribution(values):
    import numpy as np
    v=np.asarray(values,dtype=np.float64)
    if not v.size:return {"count":0}
    require(np.isfinite(v).all() and (v>=0).all(),"Invalid entropy values")
    pct=[5,25,50,75,95,98,99]
    return dict(count=int(v.size),mean=float(v.mean()),sd=float(v.std(ddof=0)),
                **{f"p{p}":float(x) for p,x in zip(pct,np.percentile(v,pct))})


def main():
    import numpy as np
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz",type=Path,required=True);p.add_argument("--trajectories",type=Path,required=True)
    a=p.parse_args();ids=[r["id"] for r in read(ROOT/"configs/panel128.json")["rows"]]
    byq={q:{} for q in ids}
    for r in jsonl(a.trajectories):
        q=r["question_id"];d=r["draw"]
        require(q in byq and d not in byq[q] and 0<=d<8,"Unexpected panel row")
        byq[q][d]=(r["tokens"],r["mean"])
    groups=[];means=[]
    with np.load(a.npz,allow_pickle=False) as z:
        keys=set()
        for i,q in enumerate(ids):
            require(len(byq[q])==8,"Missing fixed panel draw")
            count=sum(x[0] for x in byq[q].values());name=f"f{i:03d}"
            if not count:continue
            keys.add(name);v=z[name]
            require(v.ndim==1 and len(v)==count,"Inconsistent token count")
            means.extend(m for n,m in byq[q].values() if n)
            require(np.isclose(v.mean(dtype=np.float64),sum(n*m for n,m in byq[q].values() if n)/count,atol=1e-6),"Trajectory mean differs")
            groups.append(v)
        require(keys==set(z.files) and groups,"Unbound entropy vectors")
    print(json.dumps(dict(metric="exact full-vocabulary Shannon entropy in nats, T=1",question_count=len(groups),
          rollout_count=len(means),token_weighted=distribution(np.concatenate(groups)),
          family_equal_mean=mean(mean(m for n,m in g.values() if n) for g in byq.values() if any(n for n,_ in g.values())),
          family_equal_token_means=mean(float(x.mean(dtype=np.float64)) for x in groups),rollout_weighted=mean(means)),indent=2))


if __name__=="__main__":
    main()
