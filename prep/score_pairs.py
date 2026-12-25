"""Score paired full-response generations against measured signed rankings.

JSONL fields: perturbation, donor, profile_id, seed, measured, base, adapter.
The last three are whitespace-separated signed gene lists in descending order.
Input rows must be held out. Do not mix residual and full-response rankings.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from neurocell.parse import parse_output


def top(text, vocab, k):
    selected = {}
    for token in text.split():
        valid = parse_output(token, vocab).signed_tokens()
        if valid:
            selected.setdefault(valid[0][1:], valid[0])
        if len(selected) == k:
            break
    return set(selected.values())


def score(rows, vocab, k=50):
    if k <= 0:
        raise ValueError("Invalid cutoff")
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        key = tuple(r[name] for name in ("perturbation", "donor", "profile_id", "seed"))
        if key in seen:
            raise ValueError("Duplicate paired comparison")
        seen.add(key)
        truth = top(r["measured"], vocab, k)
        if len(truth) < k:
            raise ValueError("Too few measured genes for requested cutoff")
        pred = [top(r[field], vocab, k) for field in ("base", "adapter")]
        groups[key[0]].append([len(x & truth) / k for x in pred] + [int(len(x) < k) for x in pred])
    if not groups:
        raise ValueError("No paired comparisons")
    names = ["base_precision", "adapter_precision", "base_short_rate", "adapter_short_rate"]
    metrics = {gene: dict(zip(names, map(mean, zip(*values)))) for gene, values in groups.items()}
    return dict(k=k, pairs=len(seen), per_perturbation=metrics,
                macro={n: mean(m[n] for m in metrics.values()) for n in names})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("--kg", type=Path, required=True)
    p.add_argument("--k", type=int, default=50)
    args = p.parse_args()
    with args.pairs.open() as f:
        print(json.dumps(score(map(json.loads, f), set(json.loads(args.kg.read_text())), args.k), indent=2))
