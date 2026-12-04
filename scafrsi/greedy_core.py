"""Shared ScafRSI operations and operator-owned study paths."""
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
SRC = Path(__file__).resolve().parent
sys.path[:0] = [str(SRC.parent / p) for p in ("scripts","src/scoring","src/text","src/data")]
from layout import check_gpu
ROOT = Path(os.environ.get("SCAF_STUDY",".")).resolve()
REPORT = HISTORY_REPORT = ROOT
BASE = Path(os.environ.get("SCAF_BASE","models/base")).resolve()
CHECKPOINTS = ROOT / "checkpoints"
INPUTS = ROOT / "inputs"
SEED = int(os.environ.get("SCAF_SEED","20261106"))
ROUNDS = 22
ACTIONS = ("self_uniform", "self_boundary", "ref_failure", "mixed_replay")
TRAIN_FAMILIES = 25_576
POOL_SIZE = 12_000
DRAWS = 2
EXAMPLES = 2_000
PAD_LENGTH = 4096
BATCH = 32
UPDATES = (EXAMPLES + BATCH - 1) // BATCH
MICROBATCH = 2


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def order(namespace, key):
    return digest([SEED, namespace, key])


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def rows(path):
    path = Path(path)
    if not path.exists() and path.suffix != ".gz":
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temp, "wt", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)



def protocol():
    cfg = read(SRC.parent/"configs/scafrsi.json")
    cfg["engine"]["tokenizer"] = str(BASE)
    cfg["sha256"] = digest(cfg)
    return cfg

def assert_idle_gpu():
    uuid=os.environ.get("CUDA_VISIBLE_DEVICES")
    check_gpu(uuid, "4090")
    return uuid

def pool_manifest(number):
    return INPUTS / f"train_{number}.json"

def pool_eval_dir(number):
    return round_dir(number) / "parent_eval"

def load_guard():
    from train_guard import TrainingGuard
    return TrainingGuard(ROOT)

def score_rows(records):
    from verifier import evaluate
    return evaluate(records)

def weight_manifest(model):
    files = sorted(Path(model).glob("*.safetensors"))
    assert files
    return {file.name: sha(file) for file in files}

def prompt(record, spec):
    return spec["prompt"].format(problem=record["problem"])

def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE, local_files_only=True)

def encode(tok, spec, question, answer):
    prefix = tok.encode(prompt(question, spec), add_special_tokens=False)
    target = tok.encode(answer, add_special_tokens=False)
    while target and target[-1] in spec["eos_token_ids"]:
        target.pop()
    if not target or len(prefix) + len(target) + 1 > PAD_LENGTH:
        return None
    target.append(tok.eos_token_id)
    assert tok.eos_token_id == 151643
    return {
        "input_ids": prefix + target,
        "labels": [-100] * len(prefix) + target,
        "prompt_tokens": len(prefix),
        "supervised_tokens": len(target),
        "sequence_tokens": len(prefix) + len(target),
    }

def train_pool(number):
    identities = read(REPORT / "inputs" / f"train_{number}.json")
    assert len(identities) == len(set(identities)) == POOL_SIZE
    bank = {row["question"]["id"]: row for row in rows(REPORT / "inputs/train_bank.jsonl.gz")}
    assert len(bank) == TRAIN_FAMILIES
    return [bank[identity] for identity in identities]

def round_dir(number):
    return REPORT / "rounds" / f"M{number}"

def candidate_dir(number, action):
    assert 1 <= number <= ROUNDS and action in ACTIONS
    return round_dir(number) / "actions" / action

def candidate_weights(number, action):
    assert 1 <= number <= ROUNDS and action in ACTIONS
    return CHECKPOINTS / f"M{number}" / action
