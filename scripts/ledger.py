"""Reduce training and evaluation receipt intervals with explicit resource and timing definitions."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys


def summarize(reader):
    # The receipt key identifies a physical transaction. Branches can refer to the same prefix.
    seen={};totals=defaultdict(float)
    for r in reader:
        key=(r["receipt_sha256"],r["measure"],r["resource"])
        import re
        if not re.fullmatch("[a-f0-9]{64}",key[0]):raise ValueError("Missing physical receipt identity")
        seconds=float(r["seconds"]);devices=int(r["device_count"])
        if not math.isfinite(seconds) or seconds<0 or devices<=0:raise ValueError("Invalid resource duration")
        measure=r["measure"]
        if measure not in {"device_occupancy","update_wall","rollout_wall","eval_wall","cpu_process","tool_wall"}:raise ValueError("Unknown timing measure")
        val=(seconds,devices,r["phase"])
        if key in seen and seen[key]!=val:raise ValueError("Conflicting accounting for a shared transaction")
        if key not in seen:
            seen[key]=val;totals[r["phase"],measure,r["resource"]]+=seconds*devices/3600
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("intervals",type=Path)
    a=p.parse_args()
    with a.intervals.open() as f: totals=summarize(csv.DictReader(f))
    w=csv.writer(sys.stdout);w.writerow(["phase","measure","resource","hours"])
    for key,h in sorted(totals.items()):w.writerow([*key,h])


if __name__=="__main__":main()
