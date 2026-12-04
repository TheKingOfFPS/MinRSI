import hashlib, json

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sampler_seed(qid, draw):
    raw = json.dumps([20261127, qid, draw], ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return int(sha_bytes(raw)[:8], 16)
