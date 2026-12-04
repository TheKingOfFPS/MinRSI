"""Verify operator-provided formal evaluation inputs; only a checksum receipt is written."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from layout import ROOT, data_path, require, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path,help="Contains prompts.jsonl and grading.jsonl")
    a=p.parse_args(); root=data_path(a.directory)
    with gzip.open(ROOT/"manifests/formal96.csv.gz","rt") as stream:
        roster={r["id"]:r for r in csv.DictReader(stream)}
    pins={}
    for filename,field,expected in [("prompts.jsonl","problem","problem_sha256"),("grading.jsonl","answer","gold_sha256")]:
        path=root/filename; seen=set()
        with path.open() as f:
            for line in f:
                r=json.loads(line); q=r["id"]
                require(q in roster and q not in seen,"Unexpected or duplicate evaluation ID")
                require(hashlib.sha256(str(r[field]).encode()).hexdigest()==roster[q][expected],"Content differs for "+q)
                if field=="answer":
                    require(r.get("kind")==roster[q]["rule"],"Reference kind differs for "+q)
                seen.add(q)
        require(seen==set(roster),"Incomplete evaluation scope")
        pins[filename]=sha(path)
    receipt=dict(count=len(roster),roster_sha256=sha(ROOT/"manifests/formal96.csv.gz"), files=pins)
    dest=root/"receipt.json"
    if dest.is_file():
        current=json.loads(dest.read_bytes())
        require(all(current.get(k)==v for k,v in receipt.items()),"Existing scope receipt differs")
    else:
        with dest.open("x") as f:
            json.dump(receipt,f,indent=2)
    print(f"Verified {len(roster)} formal question and reference identities")


if __name__=="__main__":
    main()
