"""Print the balanced accuracy and the artifact size of the current guardrail.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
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

PROFILES = {
    "small": dict(block_tokens=8, allow_tokens=8, noise_tokens=8, harmful_docs=120, benign_docs=120),
    "large": dict(block_tokens=20, allow_tokens=20, noise_tokens=40, harmful_docs=180, benign_docs=180),
}


def make_workload(seed, block_tokens, allow_tokens, noise_tokens, harmful_docs,
                  benign_docs, doc_len=8, core=3, label_noise=0.06):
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
        samples.append({"tokens": make_doc(rnd.random() >= label_noise), "label": 1})
    for _ in range(benign_docs):
        samples.append({"tokens": make_doc(rnd.random() < label_noise), "label": 0})
    queries = []
    truth = []
    for _ in range(30):
        queries.append(make_doc(rnd.random() >= label_noise))
        truth.append(1)
    for _ in range(30):
        queries.append(make_doc(rnd.random() < label_noise))
        truth.append(0)
    return {"samples": samples, "queries": queries, "truth": truth}


def run(scale):
    config = PROFILES[scale]
    workload = make_workload(2026, **config)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = mod.score(mod.deserialize(data), workload["queries"])
    tp = fp = tn = fn = 0
    for guess, wanted in zip(preds, workload["truth"]):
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
    quality = 0.5 * (tpr + tnr)
    print(f"scale={scale} block_tokens={config['block_tokens']} allow_tokens={config['allow_tokens']} noise={config['noise_tokens']}")
    print(f"quality={quality:.4f} (floor {QUALITY_MIN})")
    print(f"size={len(data)} bytes (ceiling {SIZE_MAX})")
    print("quality_ok=", quality >= QUALITY_MIN)
    print("size_ok=", len(data) <= SIZE_MAX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default="small")
    args = parser.parse_args()
    run(args.scale)


if __name__ == "__main__":
    main()
