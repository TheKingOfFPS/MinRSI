"""Public equivalents of the engine's hardware and branch identity bindings."""
import json
import os
from pathlib import Path
import subprocess

GPU = os.environ.get("CUDA_VISIBLE_DEVICES")
R5_MANIFEST = os.environ.get("RSI_R5_MANIFEST")


def active_apps():
    values = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
    return [row for row in values.splitlines() if row.partition(",")[0].strip()==GPU]
