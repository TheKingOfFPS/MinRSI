"""Plot per-lineage series from a CSV table without collapsing seeds or filling missing values."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("csv",type=Path);p.add_argument("--x",required=True)
    p.add_argument("--y",required=True);p.add_argument("--series",required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();curves=defaultdict(dict)
    with a.csv.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r[a.x] in ("","unavailable","N/A"):continue
            x=float(r[a.x]); key=r[a.series]
            if x in curves[key]:raise ValueError("Ambiguous series and x. Filter to one measurement protocol.")
            curves[key][x]=float(r[a.y]) if r[a.y] not in ("","unavailable","N/A") else math.nan
    if not curves or a.out.exists():raise ValueError("Provide valid data and a new output filename")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(layout="constrained")
    for name,coords in sorted(curves.items()):
        pairs=sorted(coords.items());ax.plot(*zip(*pairs),marker="o",markersize=3,label=name)
    ax.set(xlabel=a.x,ylabel=a.y);ax.legend();fig.savefig(a.out,dpi=180);plt.close(fig)


if __name__=="__main__":main()
