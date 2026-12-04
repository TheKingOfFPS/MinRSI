"""Extract available timings from a completed run. GPU occupancy requires independent lease receipts."""
import argparse
import csv
import json
from pathlib import Path
import sys
from layout import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("--device",choices=["A100","RTX4090"],required=True)
    p.add_argument("--phase",choices=["training","evaluation"],required=True)
    a=p.parse_args()
    out=csv.writer(sys.stdout);out.writerow(["receipt_sha256","phase","measure","resource","seconds","device_count"])
    tags={"step_wall_s":"update_wall","wall_seconds":"update_wall","rollout_seconds":"rollout_wall",
          "sandbox_wall_s":"tool_wall","tool_dispatch_s":"tool_wall","controller_cpu_s":"cpu_process",
          "gpu_seconds":"eval_wall","wall_s":"eval_wall"}
    for path in sorted(a.run.rglob("*.json")):
        if path.parent.name=="cost":
            rec=json.loads(path.read_bytes())
            if {"attempt","generation","uuid","start_unix"}<=rec.keys() and "seconds" in rec and "end_unix" in rec:
                out.writerow([sha(path),a.phase,"device_occupancy",a.device,rec["seconds"],1])
            continue
        if path.name!="receipt.json" and not path.name.endswith(".receipt.json") and path.parent.name!="timing":continue
        r=json.loads(path.read_bytes());digest=sha(path)
        for field,measure in tags.items():
            if r.get(field) is None:continue
            if (a.phase=="training" and measure=="eval_wall") or (a.phase=="evaluation" and measure in {"update_wall","rollout_wall"}):continue
            resource={"cpu_process":"CPU","tool_wall":"executor"}.get(measure,a.device)
            out.writerow([digest,a.phase,measure,resource,r[field],1])


if __name__=="__main__":main()
