"""Build GSE319096 training examples from converter h5ad files.

Structure: GSE319096_{MG#}_{celltype}_{GENE}.h5ad
10 contexts (MG# x cell type), each with NTC control + gene KOs.
Pair: each gene KO vs the NTC from the same context.

Split: hold out ~20% of genes, hold out one context (MG31_iGLUTs_D21).

    python prep/build_gse319096_simple.py \
        --root /data/processed/GSE319096 \
        --kg /data/meta/kg_sentences.json \
        --out /data/processed/examples_gse319096.jsonl
"""
import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).parent / "atlas_reconstruction" / "build"))

from neurocell import prompts
from neurocell.inputs import build_profiles
from sample_sheet_utils import read_h5ad_raw_minimal

HELD_GENES = {"ARID1B", "ASXL3", "CHD2", "CREBBP", "KDM6B", "MED13L"}  # ~20%
# MG31 is a REPLICATE of cell line 3182 (same as MG28-30), not a different donor.
# Split name is "replicate", not "donor" — this tests replicate transfer only.
HELD_CONTEXT = "MG31_iGLUTs_D21"


def parse_filename(fname: str) -> tuple[str, str, str] | None:
    """Parse GSE319096_MG10_iGABAs_D36_ARID1B.h5ad -> (context, cell_type, gene)."""
    name = fname.replace(".h5ad", "")
    parts = name.split("_")
    if len(parts) < 4 or parts[0] != "GSE319096":
        return None
    mg = parts[1]
    gene = parts[-1]
    cell_type = "_".join(parts[2:-1])
    context = f"{mg}_{cell_type}"
    return context, cell_type, gene


def load_and_pool(path: Path, kg_keys: set, k: int, target_total: float, max_profiles: int):
    matrix, barcodes, genes, slot = read_h5ad_raw_minimal(path)
    genes = [g.upper() for g in genes]
    n = matrix.shape[0]
    ct = np.repeat("neuron", n)
    dn = np.repeat("GSE319096", n)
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

    # Group files by context
    contexts = defaultdict(dict)  # context -> {gene: filename}
    for fname in os.listdir(args.root):
        parsed = parse_filename(fname)
        if parsed is None:
            continue
        context, cell_type, gene = parsed
        contexts[context][gene] = fname

    print(f"Found {len(contexts)} contexts")
    for ctx, genes in sorted(contexts.items()):
        print(f"  {ctx}: {len(genes)} files")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/cellgemma-e4b")
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is None or eot == tokenizer.unk_token_id:
        raise ValueError("Missing Gemma turn terminator")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".jsonl.tmp")
    count = 0
    skipped = 0
    all_names = None

    # Pre-pass: compute common gene vocabulary across all NTC controls
    print("Pre-pass: computing common gene vocabulary...")
    common_set = None
    ntc_cache = {}
    for context, gene_files in sorted(contexts.items()):
        if "NTC" not in gene_files:
            continue
        ntc_path = args.root / gene_files["NTC"]
        try:
            names, ntc_expr = load_and_pool(ntc_path, kg_keys, args.k, args.target_total, args.max_profiles)
            ntc_cache[context] = (names, ntc_expr)
            if common_set is None:
                common_set = set(names)
            else:
                common_set.intersection_update(names)
        except Exception as e:
            print(f"  {context}: NTC load failed: {e}")
    if not common_set:
        raise ValueError("No common genes across NTC controls")
    common_genes = sorted(common_set)
    print(f"Common vocabulary: {len(common_genes)} genes")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/cellgemma-e4b")
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is None or eot == tokenizer.unk_token_id:
        raise ValueError("Missing Gemma turn terminator")

    with tmp.open("w") as f:
        for context, gene_files in sorted(contexts.items()):
            if context not in ntc_cache:
                continue
            if "NTC" not in gene_files:
                continue

            names, ntc_expr = ntc_cache[context]
            # Reindex NTC to common genes
            name_to_idx = {g: i for i, g in enumerate(names)}
            common_idx = [name_to_idx[g] for g in common_genes if g in name_to_idx]
            genes = [g for g in common_genes if g in name_to_idx]
            ntc_mean = ntc_expr[:, common_idx].mean(axis=0)
            cell_type = context.split("_", 1)[1] if "_" in context else context

            for gene, fname in sorted(gene_files.items()):
                if gene == "NTC":
                    continue

                gene_key = gene if gene in kg else gene.upper()
                if gene_key not in kg:
                    skipped += 1
                    continue

                # Determine split
                if gene in HELD_GENES and context == HELD_CONTEXT:
                    split = "both"
                elif gene in HELD_GENES:
                    split = "perturbation"
                elif context == HELD_CONTEXT:
                    split = "replicate"  # same cell line, different replicate — NOT donor transfer
                else:
                    split = "train"

                perturb_text = prompts.knockdown_text(gene_key, kg)
                source = prompts.top_genes(ntc_mean, genes)
                body = prompts.build_prompt("unconditioned", perturb_text, source)
                prefix_tokens = tokenizer.encode(prompts.wrap_prompt(body), add_special_tokens=False)

                gene_path = args.root / fname
                try:
                    names, expr = load_and_pool(gene_path, kg_keys, args.k, args.target_total, args.max_profiles)
                except Exception as e:
                    skipped += 1
                    continue
                # Reindex to common genes
                name_to_idx = {g: i for i, g in enumerate(names)}
                common_idx = [name_to_idx[g] for g in genes if g in name_to_idx]
                if len(common_idx) != len(genes):
                    skipped += 1
                    continue
                expr = expr[:, common_idx]

                for prof in expr:
                    delta = prof - ntc_mean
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
                        cell_type=cell_type,
                        regime="unconditioned",
                        donor=context,
                        treatment=gene,
                        perturbation=gene_key,
                        split=split,
                    )
                    print(json.dumps(record), file=f)
                    count += 1

            print(f"  {context}: done (total {count})")

    tmp.replace(args.out)
    print(f"Wrote {count} examples to {args.out} (skipped {skipped})")


if __name__ == "__main__":
    main()
