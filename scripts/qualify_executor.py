"""Local operator qualification of a dedicated CPU-only executor. Writes an image-bound receipt."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import uuid
from layout import ROOT, configure, data_path, require


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=["online","external","r6"],required=True)
    p.add_argument("--image-id",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=data_path(args.out)
    os.environ["RSI_IMAGE_ID_FILE"]=str(args.image_id.resolve())
    os.environ["RSI_EXECUTOR_PROFILE"]=str(ROOT/"configs/executor"/(args.profile+".json"))
    legacy=args.profile=="r6"
    configure(online="online-s1-r6" if legacy else None)
    from sandbox import DOCKER, SESSION_PROTOCOL, SessionPool, image_id
    from pool_profile import PROFILE
    caps=json.loads(subprocess.check_output([*DOCKER,"info","--format","{{json .}}"],text=True))
    quota = caps.get("CpuCfsQuota", caps.get("CPUCfsQuota"))
    require(str(caps["CgroupVersion"])=="2" and quota is True and all(caps.get(x) is True for x in ("MemoryLimit","PidsLimit")),
            "The executor needs cgroup v2 with memory, PID and CPU controls")
    pool=SessionPool() if legacy else SessionPool(PROFILE)
    try:
        pool.pin(image_id())
        owners=[uuid.uuid4().hex for _ in range(2)]
        handles=[r["handle"] for r in pool.reserve(owners)]
        def call(handle,turn,code):
            return pool.batch([{"handle":handle,"turn":turn,"code":code}])[0]
        result=call(handles[0],1,"x=6*7\nprint(x)")
        require(result["status"]=="ok" and result["output"].strip()=="42","Arithmetic smoke failed")
        require(call(handles[0],2,"print(x+1)")["output"].strip()=="43","Session continuity failed")
        require(call(handles[1],1,"print('x' in globals())")["output"].strip()=="False","Session identity failed")
        pool.release(handles)
    finally:
        if legacy:pool.release(list(pool.leases))
        else:pool.shutdown()
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:
        json.dump({"status":"PASS","phase":"executor","session_protocol":SESSION_PROTOCOL,"pool_profile":asdict(PROFILE),
                   "executor_image":image_id(),"checks":["cgroup-v2","math","within-session","across-session"]},f,indent=2)


if __name__=="__main__":
    main()
