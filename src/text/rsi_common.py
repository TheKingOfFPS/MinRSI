"""File formats and frozen protocol shared by data, training and evaluation."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

STUDY = Path(os.environ.get("RSI_STUDY", "artifacts/study")).resolve()
ROOT = Path(os.environ.get("RSI_PROJECT_ROOT", "artifacts"))
ROOT_MODEL = "45780d3215346bd311f93166b54a4a0507bf0dd8396cb1e60f35768ff4f7af9c"
MODEL = "models/Qwen2.5-Math-1.5B"
TOKENIZER = "models/Qwen2.5-Math-1.5B"
PROMPT = "Question: {problem}\nAnswer:"
STOP = ["</s>", "<|im_end|>", "<|endoftext|>", "\n\nQuestion:"]
EOS = [151643, 151645]
GROUP = 8
MAX_COMPLETION = 3000
CONTEXT = 4096
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 20261124
SCORER_VERSION = "rsi-outcome-rl-v1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write(path, data):
    atomic(path, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def write_rows(path, records):
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records).encode()
    atomic(path, gzip.compress(payload, mtime=0) if Path(path).suffix == ".gz" else payload)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def unique(rows, key):
    indexed = {}
    for row in rows:
        identity = row[key]
        require(identity not in indexed, f"duplicate {key}: {identity}")
        indexed[identity] = row
    return indexed
