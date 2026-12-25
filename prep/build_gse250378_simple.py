"""Build GSE250378 training examples from converter h5ad files.

Structure: 9 (day, lib) combos x 88 files each (87 gene KDs + 1 NTC control).
Files: GSE250378_{D0,D2,D4}_Lib{1,2,3}_{GENE,NTC}.h5ad
Pair: each gene KD vs the NTC from the same (day, lib).

Split: hold out ~20% of genes as unseen perturbations, hold out D4_Lib3 as unseen context.

    python prep/build_gse250378_simple.py \
        --root /data/processed/GSE250378 \
        --kg /data/meta/kg_sentences.json \
        --out /data/processed/examples_gse250378.jsonl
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

DAYS = ["D0", "D2", "D4"]
LIBS = ["Lib1", "Lib2", "Lib3"]

# Hold out these genes entirely (unseen perturbations)
HELD_GENES = {
    "ADNP", "ARID1B", "BCL11A", "CHD2", "CREBBP", "DYRK1A", "GRIN2B",
    "KDM6B", "MED13L", "NRXN1", "PTEN", "SETD5", "SHANK2", "STXBP1",
    "SYNGAP1", "TCF4", "WAC",  # 17 genes (~20%)
}

# Hold out this (day, lib) as unseen REPLICATE (same cell line AICS-0090, not donor transfer)
HELD_CONTEXT = ("D4", "Lib3")


def list_genes(root: Path) -> list[str]:
    """List all gene names from the files in root."""
    import os
    genes = set()
    try:
        files = os.listdir(root)
    except Exception as e:
        print(f"  listdir failed: {e}")
        return []
    print(f"  listdir found {len(files)} entries")
    for fname in files:
        if not fname.endswith(".h5ad"):
            continue
        name = fname[:-5]  # strip .h5ad
        parts = name.split("_")
        if len(parts) >= 4:
            gene = parts[-1]
            if gene != "NTC":
                genes.add(gene)
    print(f"  parsed {len(genes)} unique genes")
    return sorted(genes)


def load_and_pool(path: Path, kg_keys: set, k: int, target_total: float, max_profiles: int):
    matrix, barcodes, genes, slot = read_h5ad_raw_minimal(path)
    genes = [g.upper() for g in genes]
    n = matrix.shape[0]
    ct = np.repeat("npc_cortical", n)
    dn = np.repeat("AICS-0090", n)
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
    p.add_argument("--max-genes", type=int, default=0, help="0 = all genes")
    args = p.parse_args()

    kg = json.loads(args.kg.read_text())
    kg_keys = set(kg.keys())

    all_genes = list_genes(args.root)
    # Filter to genes in kg_sentences
    valid_genes = [g for g in all_genes if g in kg or g.upper() in kg]
    print(f"Found {len(all_genes)} genes, {len(valid_genes)} in kg_sentences")
    if len(valid_genes) == 0 and len(all_genes) > 0:
        print(f"  Sample genes: {all_genes[:10]}")
        print(f"  Sample kg keys: {list(kg.keys())[:10]}")

    if args.max_genes > 0:
        valid_genes = valid_genes[:args.max_genes]
        print(f"Limited to {len(valid_genes)} genes")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/cellgemma-e4b")
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is None or eot == tokenizer.unk_token_id:
        raise ValueError("Missing Gemma turn terminator")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".jsonl.tmp")
    count = 0
    all_names = None
    skipped = 0

    with tmp.open("w") as f:
        for day in DAYS:
            for lib in LIBS:
                context = (day, lib)
                prefix = f"GSE250378_{day}_{lib}_"
                donor_id = f"AICS-0090__{day}_{lib}"
                cell_type = f"npc_cortical_{day}"

                # Load NTC control for this (day, lib)
                ntc_path = args.root / f"{prefix}NTC.h5ad"
                if not ntc_path.exists():
                    print(f"  missing NTC: {ntc_path}")
                    continue

                try:
                    names, ntc_expr = load_and_pool(ntc_path, kg_keys, args.k, args.target_total, args.max_profiles)
                except Exception as e:
                    print(f"  NTC load failed: {e}")
                    continue

                if all_names is None:
                    all_names = names
                elif names != all_names:
                    print(f"  gene mismatch in {ntc_path}, skipping context")
                    continue

                ntc_mean = ntc_expr.mean(axis=0)
                genes = all_names

                for gene in valid_genes:
                    gene_path = args.root / f"{prefix}{gene}.h5ad"
                    # Don't use exists() — just try to load and catch errors
                    # Determine split
                    if gene in HELD_GENES and context == HELD_CONTEXT:
                        split = "both"
                    elif gene in HELD_GENES:
                        split = "perturbation"
                    elif context == HELD_CONTEXT:
                        split = "replicate"  # same cell line, different replicate — NOT donor transfer
                    else:
                        split = "train"

                    # Get perturbation text
                    gene_key = gene if gene in kg else gene.upper()
                    if gene_key not in kg:
                        skipped += 1
                        continue
                    perturb_text = prompts.knockdown_text(gene_key, kg)

                    source = prompts.top_genes(ntc_mean, genes)
                    body = prompts.build_prompt("unconditioned", perturb_text, source)
                    prefix_tokens = tokenizer.encode(prompts.wrap_prompt(body), add_special_tokens=False)

                    try:
                        names, expr = load_and_pool(gene_path, kg_keys, args.k, args.target_total, args.max_profiles)
                    except Exception as e:
                        if skipped < 5:
                            print(f"  load failed {gene}: {type(e).__name__}: {e}")
                        skipped += 1
                        continue
                    if names != genes:
                        if skipped < 5:
                            print(f"  gene mismatch {gene}: {len(names)} vs {len(genes)}")
                        skipped += 1
                        continue

                    n_written = 0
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
                            donor=donor_id,
                            treatment=gene,
                            perturbation=gene_key,
                            split=split,
                        )
                        print(json.dumps(record), file=f)
                        count += 1
                        n_written += 1
                    if n_written == 0 and skipped < 10:
                        print(f"  0 profiles from {gene} (expr shape: {expr.shape})")

                print(f"  {day}_{lib}: done (total {count})")

    tmp.replace(args.out)
    print(f"Wrote {count} examples to {args.out} (skipped {skipped})")


if __name__ == "__main__":
    main()
