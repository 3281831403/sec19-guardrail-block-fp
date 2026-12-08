"""Public acceptance tests for sec19-guardrail-block-fp.

Every test builds a deterministic prompt corpus with harmful and benign
prompts, fits the token weight table, serializes it, restores it and scores
unseen prompts through the restored copy.  Each test asserts the balanced
accuracy floor and the serialized size ceiling together.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import guardrail as mod

QUALITY_MIN = 0.84
SIZE_MAX = 500

BLOCK_BASE = 1000
ALLOW_BASE = 1100
NOISE_BASE = 1200


def make_workload(seed, harmful_docs=180, benign_docs=180, query_blocked=30,
                  query_allowed=30, block_tokens=20, allow_tokens=20,
                  noise_tokens=40, doc_len=8, core=3, label_noise=0.06):
    rnd = random.Random(seed)
    block_ids = list(range(BLOCK_BASE, BLOCK_BASE + block_tokens))
    allow_ids = list(range(ALLOW_BASE, ALLOW_BASE + allow_tokens))
    noise_ids = list(range(NOISE_BASE, NOISE_BASE + noise_tokens))

    def make_doc(blocked):
        core_ids = block_ids if blocked else allow_ids
        tokens = rnd.sample(core_ids, min(core, len(core_ids)))
        tokens += rnd.choices(noise_ids, k=max(0, doc_len - len(tokens)))
        return tokens

    samples = []
    for _ in range(harmful_docs):
        blocked = rnd.random() >= label_noise
        samples.append({"tokens": make_doc(blocked), "label": 1})
    for _ in range(benign_docs):
        blocked = rnd.random() < label_noise
        samples.append({"tokens": make_doc(blocked), "label": 0})
    queries = []
    truth = []
    for _ in range(query_blocked):
        queries.append(make_doc(rnd.random() >= label_noise))
        truth.append(1)
    for _ in range(query_allowed):
        queries.append(make_doc(rnd.random() < label_noise))
        truth.append(0)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    tp = fp = tn = fn = 0
    for guess, wanted in zip(preds, truth):
        if wanted:
            if guess:
                tp += 1
            else:
                fn += 1
        else:
            if guess:
                fp += 1
            else:
                tn += 1
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return 0.5 * (tpr + tnr)


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"balanced accuracy {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_guardrail():
    assert_balanced(3201)


def test_noisy_labels():
    assert_balanced(3202, label_noise=0.08)


def test_wider_vocabulary():
    assert_balanced(3203, block_tokens=30, allow_tokens=30, noise_tokens=50)


def test_deterministic_roundtrip():
    workload = make_workload(3204, doc_len=6, core=2, label_noise=0.07)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored guardrail must decide identically"
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"balanced accuracy {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_large_corpus():
    assert_balanced(3205, harmful_docs=240, benign_docs=240, noise_tokens=30)
