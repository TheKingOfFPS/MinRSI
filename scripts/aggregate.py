"""Aggregate one complete decoding arm using the frozen alias, mask and prefix definitions."""
import argparse
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from layout import ROOT, configure, read, require
configure()
from measure import prefix_metrics

ALL = "ALL unique"
CONTEST = ("aime24", "aime25", "aime26", "amc23")


def views(members, mask, mode):
    """A benchmark counts its original entries. ALL counts each physical item once."""
    grouped = defaultdict(list)
    eligible = set()
    for row in members:
        bench = row["benchmark"]
        if mode == "sample" and bench not in CONTEST:
            continue
        keys = [bench]
        if bench == "math":
            for column, prefix in (("math_subject","MATH subject / "), ("math_level","MATH level / ")):
                if row[column]:
                    keys.append(prefix + row[column])
        for key in keys:
            ids = grouped[key]
            if row[mask] == "1":
                ids.append(row["question_id"])
                eligible.add(row["question_id"])
    grouped[ALL] = sorted(eligible)
    return grouped


def aggregate(items, members, mask, mode, contest):
    require(mode in ("greedy","sample"), "Unknown decode mode")
    n_draws = 1 if mode=="greedy" else 32
    ids = {r["question_id"] for r in members if r["Full"]=="1"} if mode=="greedy" else set(contest)
    require(set(items)==ids and all(set(draws)==set(range(n_draws)) for draws in items.values()),
            "A complete committed mode with distinct draw identities is required")
    for name, physical_ids in sorted(views(members,mask,mode).items()):
        # A numeric slot preserves repeated physical questions within an original benchmark.
        group = {slot:items[q] for slot,q in enumerate(physical_ids)}
        for metric, r in prefix_metrics(group,n_draws).items():
            yield name, ("Greedy Accuracy" if metric=="Greedy" else metric), r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores",type=Path,nargs="+")
    p.add_argument("--scorer",choices=("paper_v2","frozen","external_v21","semantic"),default="paper_v2")
    p.add_argument("--mask",default="Full")
    a=p.parse_args()
    with gzip.open(ROOT/"manifests/external_membership.csv.gz","rt") as f:
        rd=csv.DictReader(f)
        require(a.mask in rd.fieldnames[5:],"Unknown mask")
        members=list(rd)
    sets=defaultdict(lambda:defaultdict(dict))
    for file in a.scores:
        with file.open() as stream:
            for row in csv.DictReader(stream):
                group=sets[row["model"],row["mode"]][row["question_id"]]
                draw=int(row["draw"])
                require(draw not in group and row[a.scorer] in {"-1","0","1"},"Missing or repeated verdict")
                group[draw]=None if row[a.scorer]=="-1" else int(row[a.scorer])
    contest=read(ROOT/"configs/formal96/contest.json")
    out=csv.writer(sys.stdout)
    out.writerow(["model","mode","scorer","mask","benchmark","metric","n","correct","wrong","unresolved","lower","upper"])
    for (model,mode),items in sorted(sets.items()):
        for name,metric,r in aggregate(items,members,a.mask,mode,contest):
            out.writerow([model,mode,a.scorer,a.mask,name,metric,r["n"],r["correct"],r["n"]-r["correct"]-r["unknown"],r["unknown"],*r["rate_bounds"]])


if __name__=="__main__":
    main()
