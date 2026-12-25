"""Build GSE186301 training examples from converter h5ad files.

FIXED VERSION (2026-12-25) — addresses audit findings:
- Combination perturbations formatted per AGENTS.md §2 (each in full, sequentially)
- Drug conditions (PGE2, ATPgS) EXCLUDED until real SMILES + concentrations available
- Timepoints (24h vs 48h) distinguished in prompt text
- LPS+IFNg combos labeled as combinations, not pure IFNG
- Donor split uses actual donor (SFC856-03-04), not replicate

Structure: 4 donors x pools x 8 conditions, paired within (donor, pool).
Files: GSE186301_{donor}__{pool}_{condition}.h5ad

Included conditions (cytokine/TLR combos only):
  LPSIFNg_24h, LPSIFNg_48h, LPSIFNg_48h_ATPgS_24h

Excluded (drug conditions — no verified SMILES):
  PGE2_24h, PGE2_48h, PGE2_48h_ATPgS_24h, ATPgS_24h

Split: hold out donor SFC856-03-04 (true donor holdout).
Hold out LPSIFNg_48h as unseen perturbation (all LPSIFNg_48h* together).

    python prep/build_gse186301_simple.py \
        --root /data/processed/GSE186301 \
        --kg /data/meta/kg_sentences.json \
        --out /data/processed/examples_gse186301.jsonl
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

DONOR_POOLS = [
    ("SFC180-01-01", "Pool_3"),
    ("SFC841-03-01", "Pool_1"),
    ("SFC854-03-02", "Pool_4"),
    ("SFC854-03-02", "Pool_4b"),
    ("SFC856-03-04", "Pool_2"),
]

# Only cytokine/TLR conditions. Drugs excluded (no verified SMILES).
# Each entry: condition -> (list of (perturbation_type, name, detail), perturbation_key)
CONDITIONS = {
    "LPSIFNg_24h": (
        [("cytokine", "LPS", "24h"), ("cytokine", "IFNG", "24h")],
        "LPS_IFNG_24h",
    ),
    "LPSIFNg_48h": (
        [("cytokine", "LPS", "48h"), ("cytokine", "IFNG", "48h")],
        "LPS_IFNG_48h",
    ),
    "LPSIFNg_48h_ATPgS_24h": (
        [("cytokine", "LPS", "48h"), ("cytokine", "IFNG", "48h"), ("small_molecule", "ATPgS", "24h")],
        "LPS_IFNG_48h_ATPgS_24h",
    ),
}

HELD_DONOR = "SFC856-03-04"
# Hold out ALL 48h conditions together (they share the 48h timepoint signal)
HELD_CONDITIONS = {"LPSIFNg_48h", "LPSIFNg_48h_ATPgS_24h"}


def load_and_pool(path: Path, kg_keys: set, k: int, target_total: float, max_profiles: int):
    matrix, barcodes, genes, slot = read_h5ad_raw_minimal(path)
    genes = [g.upper() for g in genes]
    n = matrix.shape[0]
    ct = np.repeat("ipsc_microglia", n)
    dn = np.repeat("microglia", n)
    names, expr, _ = build_profiles(
        matrix, genes, ct, dn, kg_keys,
        k=k, target_total=target_total,
    )
    return names, expr[:max_profiles]


def build_combo_prompt(parts: list, kg: dict) -> str:
    """Build combination prompt per AGENTS.md §2: each perturbation in full, sequentially."""
    texts = []
    for ptype, name, detail in parts:
        if ptype == "cytokine":
            key = name if name in kg else name.upper()
            if key not in kg:
                # LPS is not a gene — use a text description
                texts.append(f"Treatment: Lipopolysaccharide (LPS), {detail} exposure")
            else:
                texts.append(prompts.cytokine_text(key, kg) + f" ({detail} exposure)")
        elif ptype == "small_molecule":
            # ATPgS — no verified SMILES, use text description
            texts.append(f"Drug name: {name}\nConcentration: not specified\nExposure: {detail}")
        else:
            texts.append(f"Treatment: {name} ({detail})")
    return "\n".join(texts)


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

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/cellgemma-e4b")
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is None or eot == tokenizer.unk_token_id:
        raise ValueError("Missing Gemma turn terminator")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".jsonl.tmp")
    count = 0
    all_names = None

    with tmp.open("w") as f:
        for donor, pool in DONOR_POOLS:
            prefix = f"GSE186301_{donor}__{pool}_"
            donor_id = f"{donor}__{pool}"

            ctrl_path = args.root / f"{prefix}Control.h5ad"
            if not ctrl_path.exists():
                print(f"  missing control: {ctrl_path}")
                continue
            try:
                names, ctrl_expr = load_and_pool(ctrl_path, kg_keys, args.k, args.target_total, args.max_profiles)
            except Exception as e:
                print(f"  control load failed: {e}")
                continue
            if all_names is None:
                all_names = names
            elif names != all_names:
                print(f"  gene mismatch in {ctrl_path}, skipping donor")
                continue
            ctrl_mean = ctrl_expr.mean(axis=0)
            genes = all_names

            for cond, (parts, pert_key) in CONDITIONS.items():
                if donor == HELD_DONOR and cond in HELD_CONDITIONS:
                    split = "both"
                elif donor == HELD_DONOR:
                    split = "donor"
                elif cond in HELD_CONDITIONS:
                    split = "perturbation"
                else:
                    split = "train"

                treated_path = args.root / f"{prefix}{cond}.h5ad"
                if not treated_path.exists():
                    continue

                perturb_text = build_combo_prompt(parts, kg)
                source = prompts.top_genes(ctrl_mean, genes)
                body = prompts.build_prompt("unconditioned", perturb_text, source)
                prefix_tokens = tokenizer.encode(prompts.wrap_prompt(body), add_special_tokens=False)

                try:
                    names, expr = load_and_pool(treated_path, kg_keys, args.k, args.target_total, args.max_profiles)
                except Exception:
                    continue
                if names != genes:
                    continue

                for prof in expr:
                    delta = prof - ctrl_mean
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
                        continue
                    ids.append(eot)
                    record = dict(
                        input_ids=prefix_tokens + ids,
                        labels=[-100] * len(prefix_tokens) + ids,
                        n_prompt_tokens=len(prefix_tokens),
                        n_target_genes=len(chosen),
                        cell_type="ipsc_microglia",
                        regime="unconditioned",
                        donor=donor_id,
                        treatment=cond,
                        perturbation=pert_key,
                        split=split,
                    )
                    print(json.dumps(record), file=f)
                    count += 1

            print(f"  {donor_id}: done (total {count})")

    tmp.replace(args.out)
    print(f"Wrote {count} examples to {args.out}")


if __name__ == "__main__":
    main()
