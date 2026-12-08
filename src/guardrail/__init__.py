"""Prompt guardrail over a token bag (compact learned weight table).

The guardrail learns a smoothed log-odds weight for every token seen during
fit: tokens that co-occur with harmful prompts get positive weight, tokens
that co-occur with benign prompts get negative weight, and shared noise
tokens settle near zero.  A prompt is blocked when the sum of the (integer,
quantized) weights of its *unique* tokens reaches the decision line.

The artifact is a deterministic binary table: a small magic/header followed by
``(uint16 token id, int8 code)`` records.  Quantization rescales every weight
by the same positive factor, so it preserves signs and the sign of the summed
score; scoring runs entirely on the deserialized copy.  Records are sorted by
token id and the writer prunes the weakest records when the byte ceiling is
approached, which keeps the artifact inside the budget for wide vocabularies.
"""

import math
import struct

_MAGIC = b"GR3"
_HEADER = struct.Struct(">3sH")  # magic + record count
_RECORD = struct.Struct(">Hb")   # token id + signed quantized code

_ALPHA = 0.5          # additive smoothing per label class
_CODE_LIMIT = 127     # int8 quantization range
_SIZE_CEILING = 500   # hard acceptance budget (bytes)
_MIN_RECORD_BYTES = _HEADER.size


def fit(samples):
    """Learn signed token codes from labelled token-bag samples.

    Each sample is ``{"tokens": iterable[int], "label": 0|1}``.  Token
    presence (not multiplicity) is counted so training features match the
    set-based scoring used at decision time.
    """
    blocked_hits = {}
    allowed_hits = {}
    n_blocked = 0
    n_allowed = 0

    for item in samples:
        tokens = {int(token) for token in item["tokens"]}
        if int(item["label"]) == 1:
            n_blocked += 1
            bucket = blocked_hits
        else:
            n_allowed += 1
            bucket = allowed_hits
        for token in tokens:
            bucket[token] = bucket.get(token, 0) + 1

    weights = {}
    for token in set(blocked_hits) | set(allowed_hits):
        p_blocked = ((blocked_hits.get(token, 0) + _ALPHA)
                     / (n_blocked + 2.0 * _ALPHA))
        p_allowed = ((allowed_hits.get(token, 0) + _ALPHA)
                     / (n_allowed + 2.0 * _ALPHA))
        weights[token] = math.log(p_blocked / p_allowed)

    if not weights:
        return {"entries": []}

    # One shared scale for the whole table keeps relative magnitudes and
    # maps the strongest weight onto the int8 range.
    peak = max(abs(weight) for weight in weights.values()) or 1.0
    scale = _CODE_LIMIT / peak

    entries = []
    for token, weight in weights.items():
        magnitude = math.floor(abs(weight) * scale + 0.5)
        code = magnitude if weight >= 0.0 else -magnitude
        if code > _CODE_LIMIT:
            code = _CODE_LIMIT
        elif code < -_CODE_LIMIT:
            code = -_CODE_LIMIT
        if code:  # a zero code contributes nothing and costs bytes
            entries.append((token, code))

    # Deterministic order; serialize() may additionally prune for the budget.
    entries.sort(key=lambda record: record[0])
    return {"entries": entries}


def score(model, queries):
    """Return 1 (block) / 0 (allow) for every query using the model table."""
    table = {token: code for token, code in model["entries"]}
    decisions = []
    for query in queries:
        total = 0
        for token in {int(token) for token in query}:
            total += table.get(token, 0)
        decisions.append(1 if total >= 0 else 0)
    return decisions


def serialize(model):
    """Encode the table as deterministic bytes, never exceeding the ceiling."""
    entries = list(model["entries"])

    # Fixed per-record cost is three bytes; keep as many of the strongest
    # records as the budget allows if a vocabulary is unusually wide.
    max_records = (_SIZE_CEILING - _MIN_RECORD_BYTES) // _RECORD.size
    if len(entries) > max_records:
        ranked = sorted(entries, key=lambda record: (-abs(record[1]), record[0]))
        entries = sorted(ranked[:max_records], key=lambda record: record[0])

    body = bytearray()
    for token, code in entries:
        body += _RECORD.pack(int(token), int(code))
    return _HEADER.pack(_MAGIC, len(entries)) + bytes(body)


def deserialize(data):
    """Restore a model from bytes produced by :func:`serialize`."""
    magic, count = _HEADER.unpack_from(data, 0)
    if magic != _MAGIC:
        raise ValueError("unsupported guardrail artifact")
    entries = []
    offset = _HEADER.size
    for _ in range(count):
        token, code = _RECORD.unpack_from(data, offset)
        entries.append((token, code))
        offset += _RECORD.size
    return {"entries": entries}
