"""Offline image build. Supply the checked wheels for requirements.txt."""
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root=Path(__file__).resolve().parent
import argparse
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels",type=Path)
    parser.add_argument("image_id",type=Path)
    parser.add_argument("--profile",choices=["r6","online","external"],required=True)
    a=parser.parse_args()
    wheels=a.wheels.resolve()
    if a.image_id.exists():raise ValueError("Use a fresh image identity file")
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        for name in ('Dockerfile','requirements.txt','guest.py','supervisor.py'):
            src=root/"r6"/name if a.profile=="r6" and name=="supervisor.py" else root/name
            shutil.copy2(src,dest/name)
        wanted=set(re.findall(r"sha256:([a-f0-9]{64})",(root/"requirements.txt").read_text()))
        wheel_dir=dest/"wheels";wheel_dir.mkdir()
        found=set()
        for wheel in sorted(wheels.glob("*.whl")):
            with wheel.open("rb") as stream: fingerprint=hashlib.file_digest(stream,"sha256").hexdigest()
            if fingerprint in wanted:
                shutil.copyfile(wheel,wheel_dir/wheel.name)
                found.add(fingerprint)
        if not wanted or found!=wanted:raise ValueError("Missing pinned executor wheels")
        subprocess.run(['cc','-O2','-fno-omit-frame-pointer','-fstack-protector-strong','-no-pie',
                        '-Wl,-z,relro,-z,now','-o',str(dest/'session'),str(root/'session.c'),'-ldl'],check=True)
        symbols=subprocess.check_output(['nm','-n',str(dest/'session')],text=True)
        gates={str(int(line.split()[0],16)):line.split()[2][5:]
               for line in symbols.splitlines() if len(line.split())==3 and line.split()[2] in ('gate_ready','gate_ok','gate_error')}
        assert set(gates.values())=={'ready','ok','error'} and all(int(n)<0x1000000 for n in gates)
        (dest/'gates.json').write_text(json.dumps(gates))
        subprocess.run(['/usr/bin/docker','--host','unix:///run/docker.sock','build','--network=none','--pull=false',
                        '--iidfile',str(a.image_id.resolve()),str(dest)],check=True)


if __name__=="__main__":main()
