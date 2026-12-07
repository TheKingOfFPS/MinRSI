"""Archived ScafRSI action quotas, deterministic family ordering and Policy481 tie rule."""
import hashlib
import json
import os
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs/scafrsi.json"
SEED = int(os.environ.get("SCAF_SEED", "20261106"))


def protocol():
    return json.loads(CONFIG.read_bytes())


ACTIONS = tuple(protocol()["action_order_and_ties"])
EXAMPLES = protocol()["training"]["rows"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def order(namespace, key):
    return digest([SEED, namespace, key])


def quotas(number):
    return {
        "self_uniform": {"SELF": 2000},
        "self_boundary": {"BOUNDARY": 2000},
        "ref_failure": {"REF": 2000},
        "mixed_replay": {"SELF": 1000, "REF": 1000} if number == 1 else
                        {"SELF": 1000, "REF": 500, "REPLAY": 500},
    }


def family(row):
    return row["question"]["problem_family_id"]


def choose(pools, number, action):
    picked, used, evidence = [], set(), {}
    for source, count in quotas(number)[action].items():
        eligible = [row for row in pools[source] if family(row) not in used]
        evidence[source] = {"available": len(eligible), "required": count}
        if len(eligible) < count:
            return [], evidence
        group = sorted(eligible, key=lambda row: order(f"M{number}/{action}/{source}", family(row)))[:count]
        used.update(map(family, group))
        picked.extend(dict(row, replay=source == "REPLAY") for row in group)
    assert len(picked) == len(used) == EXAMPLES
    return sorted(picked, key=lambda row: order(f"training_order_{number}", family(row))), evidence


def select_winner(counts):
    """Select the highest Policy481 count using the frozen order for ties."""
    if not counts or not set(counts).issubset(ACTIONS):
        raise ValueError("Invalid action set")
    return max((a for a in ACTIONS if a in counts), key=counts.__getitem__)
