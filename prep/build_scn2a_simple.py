"""Build GSE292644 training examples directly from converter h5ad files.

Hardcoded for the SCN2A dataset: 9 h5ad files (CTRL/G1744X/KO x 3 reps).
Train on KO vs CTRL, hold out G1744X vs CTRL.

    python prep/build_scn2a_simple.py \
        --root /data/processed/GSE292644 \
        --kg /data/meta/kg_sentences.json \
        --out /data/processed/examples_gse292644.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).parent / "atlas_reconstruction" / "build"))

from neurocell import prompts
from neurocell.inputs import build_profiles
from sample_sheet_utils import read_h5ad_raw_minimal

GENE = "SCN2A"
CONTROL_PREFIX = "GSM8862765_CTRL_"
KO_PREFIX = "GSM8862765_SCN2A_KO_"
HET_PREFIX = "GSM8862765_SCN2A_G1744X_"
REPS = [1, 2, 3]


def load_and_pool(path: Path, kg_keys: set, k: int, target_total: float, max_profiles: int):
    """Load h5ad and pool cells into profiles."""
    matrix, barcodes, genes, slot = read_h5ad_raw_minimal(path)
    genes = [g.upper() for g in genes]
    n = matrix.shape[0]
    ct = np.repeat("forebrain_organoid", n)
    dn = np.repeat("SCN2A_line", n)
    names, expr, _ = build_profiles(
        matrix, genes, ct, dn, kg_keys,
        k=k, target_total=target_total,
    )
    return names, expr[:max_profiles]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--kg", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--top-genes", type=int, default=500)
    p.add_argument("--min-delta", type=float, default=0.05)
    p.add_argument("--max-profiles", type=int, default=4)
    p.add_argument("--target-total", type=float, default=10000.0)
    args = p.parse_args()

    kg = json.loads(args.kg.read_text())
    kg_keys = set(kg.keys())

    if GENE not in kg:
        raise ValueError(f"{GENE} not in kg_sentences")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/cellgemma-e4b")
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is None or eot == tokenizer.unk_token_id:
        raise ValueError("Missing Gemma turn terminator")

    perturb_text = prompts.knockdown_text(GENE, kg)

    # Load and pool all conditions
    print("Loading control profiles...")
    control_profiles = []
    all_names = None
    for rep in REPS:
        path = args.root / f"{CONTROL_PREFIX}{rep}.h5ad"
        names, expr = load_and_pool(path, kg_keys, args.k, args.target_total, args.max_profiles)
        if all_names is None:
            all_names = names
        elif names != all_names:
            raise ValueError(f"Gene mismatch in {path}")
        control_profiles.append(expr)
        print(f"  CTRL_{rep}: {expr.shape[0]} profiles, {expr.shape[1]} genes")

    control_all = np.vstack(control_profiles)
    control_mean = control_all.mean(axis=0)
    genes = all_names

    source = prompts.top_genes(control_mean, genes)
    body = prompts.build_prompt("unconditioned", perturb_text, source)
    prefix = tokenizer.encode(prompts.wrap_prompt(body), add_special_tokens=False)
    print(f"Prompt: {len(prefix)} tokens")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".jsonl.tmp")
    count = 0

    with tmp.open("w") as f:
        for prefix_name, split in [(KO_PREFIX, "train"), (HET_PREFIX, "dose_transfer")]:
            print(f"Processing {prefix_name} ({split})...")
            for rep in REPS:
                path = args.root / f"{prefix_name}{rep}.h5ad"
                if not path.exists():
                    print(f"  missing: {path}")
                    continue
                names, expr = load_and_pool(path, kg_keys, args.k, args.target_total, args.max_profiles)
                if names != genes:
                    raise ValueError(f"Gene mismatch in {path}")

                for prof in expr:
                    delta = prof - control_mean
                    idx = np.argsort(-np.abs(delta), kind="stable")
                    chosen = idx[np.abs(delta[idx]) >= args.min_delta][:args.top_genes]
                    if not len(chosen):
                        continue
                    target = " ".join(
                        ("+" if delta[i] > 0 else "-") + genes[i]
                        for i in chosen
                    )
                    ids = tokenizer.encode(target, add_special_tokens=False)
                    if tokenizer.decode(ids).split() != target.split():
                        print(f"  round-trip failed for {path}")
                        continue
                    ids.append(eot)
                    record = dict(
                        input_ids=prefix + ids,
                        labels=[-100] * len(prefix) + ids,
                        n_prompt_tokens=len(prefix),
                        n_target_genes=len(chosen),
                        cell_type="forebrain_organoid",
                        regime="unconditioned",
                        donor="SCN2A_line",
                        treatment=prefix_name.replace("GSM8862765_SCN2A_", "").rstrip("_"),
                        perturbation=GENE,
                        split=split,
                    )
                    print(json.dumps(record), file=f)
                    count += 1
                print(f"  rep {rep}: {expr.shape[0]} profiles processed")

    tmp.replace(args.out)
    print(f"Wrote {count} examples to {args.out}")


if __name__ == "__main__":
    main()
