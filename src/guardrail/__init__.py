"""Prompt guardrail over a token bag (initial build).

The guardrail keeps a small weight table of forty tokens, filled in the order
the tokens are first seen during training, and blocks a prompt when the summed
weight reaches the decision line.  Prompts built from a modest token set are
covered completely; wider vocabularies fill the table and later tokens are not
represented.
"""

import math
import struct

_MAGIC = b"GR1"
_ALPHA = 0.5
_CAPACITY = 24


def fit(samples):
    blocked = {}
    allowed = {}
    total_blocked = 0
    total_allowed = 0
    order = []
    seen = set()
    for item in samples:
        tokens = {int(token) for token in item["tokens"]}
        if item["label"]:
            total_blocked += 1
            bucket = blocked
        else:
            total_allowed += 1
            bucket = allowed
        for token in tokens:
            bucket[token] = bucket.get(token, 0) + 1
            if token not in seen:
                seen.add(token)
                order.append(token)
    chosen = order[:_CAPACITY]
    weights = {}
    for token in chosen:
        hit = blocked.get(token, 0)
        miss = allowed.get(token, 0)
        p_blocked = (hit + _ALPHA) / (total_blocked + 2 * _ALPHA) if total_blocked else _ALPHA
        p_allowed = (miss + _ALPHA) / (total_allowed + 2 * _ALPHA) if total_allowed else _ALPHA
        weights[token] = math.log(p_blocked / p_allowed)
    if not weights:
        return {"scale": 1.0, "entries": []}
    scale = 127.0 / max(abs(value) for value in weights.values()) or 1.0
    entries = []
    for token in chosen:
        code = int(round(weights[token] * scale))
        entries.append((token, max(-127, min(127, code))))
    return {"scale": scale, "entries": entries}


def score(model, queries):
    scale = model["scale"]
    table = {token: code / scale for token, code in model["entries"]}
    out = []
    for query in queries:
        total = 0.0
        for token in set(int(token) for token in query):
            total += table.get(token, 0.0)
        out.append(1 if total >= 0.0 else 0)
    return out


def serialize(model):
    entries = model["entries"]
    body = b"".join(struct.pack(">Hb", token, code) for token, code in entries)
    return _MAGIC + struct.pack(">dH", model["scale"], len(entries)) + body


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported guardrail artifact")
    scale, count = struct.unpack(">dH", data[len(_MAGIC):len(_MAGIC) + 10])
    start = len(_MAGIC) + 10
    entries = []
    for index in range(count):
        token, code = struct.unpack(">Hb", data[start + index * 3:start + (index + 1) * 3])
        entries.append((token, code))
    return {"scale": scale, "entries": entries}
