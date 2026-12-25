"""Build GSE311173 development examples from matched mixed-glia samples."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from neurocell import prompts
from neurocell.inputs import build_profiles, scale_and_log

TREATMENTS = {"IFN": "IFNG", "TNF": "TNF"}
EXCLUDED = {"4396", "RL1612", "RL2122", "RL2128", "RL2105"}


def split_pairs(samples, plan):
    pairs = set(zip(samples.donor, samples.treatment))
    if len(pairs) != len(samples) or samples.file.duplicated().any() or samples.isna().any().any():
        raise ValueError("Duplicate or incomplete sample")
    donors = set(samples.donor)
    hd, ht = set(plan["held_donors"]), set(plan["held_treatments"])
    if not (set() < hd < donors and set() < ht < set(TREATMENTS)) or donors & EXCLUDED:
        raise ValueError("Invalid holdouts or excluded donor")
    if pairs != {(d, t) for d in donors for t in [*TREATMENTS, "MG"]}:
        raise ValueError("Expected matched vehicle, IFN and TNF for every donor")
    return {(d, t): ("both" if t in ht else "donor") if d in hd else
            ("perturbation" if t in ht else "train")
            for d, t in sorted(pairs) if t != "MG"}


def pool(a, genes, k, cap, mito):
    import scanpy as sc
    sc.pp.filter_cells(a, min_genes=500)
    total = np.asarray(a.X.sum(axis=1)).ravel()
    mt = a.var_names.str.startswith("MT-")
    if not mt.any():
        raise ValueError("Missing mitochondrial features for QC")
    keep = np.flatnonzero(np.asarray(a.X[:, mt].sum(axis=1)).ravel() <= mito * total)
    # Bound the quadratic assignment problem for the development subset.
    if cap and len(keep) > max(2, cap) * k:
        keep = np.random.default_rng(42).choice(keep, max(2, cap) * k, replace=False)
    subset = a[keep, genes]
    names, expr, _ = build_profiles(subset.X, genes, np.repeat("mixed", len(keep)),
                                    np.repeat("sample", len(keep)), set(genes), k=k)
    if names != genes:
        raise ValueError("Gene alignment changed during pooling")
    # Parent uses a sample-specific median. Undo log1p and rescale to common depth.
    return scale_and_log(np.expm1(expr[:cap or None].astype(float)), 10000.0)


def records(profiles, splits, genes, kg, tokenizer, top, minimum):
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is None or eot == tokenizer.unk_token_id:
        raise ValueError("Missing Gemma turn terminator")
    for (donor, treatment), split in splits.items():
        # One training cytokine after holdout. Use full response without a prior.
        control = profiles[donor, "MG"].mean(axis=0)
        source = prompts.top_genes(control, genes)
        gene = TREATMENTS[treatment]
        body = prompts.build_prompt("unconditioned", prompts.cytokine_text(gene, kg), source)
        prefix = tokenizer.encode(prompts.wrap_prompt(body), add_special_tokens=False)
        for treated in profiles[donor, treatment]:
            delta = treated - control
            idx = np.argsort(-np.abs(delta), kind="stable")
            chosen = idx[np.abs(delta[idx]) >= minimum][:top]
            if not len(chosen):
                raise ValueError("Empty target")
            target = " ".join(("+" if delta[i] > 0 else "-") + genes[i] for i in chosen)
            ids = tokenizer.encode(target, add_special_tokens=False)
            if tokenizer.decode(ids).split() != target.split():
                raise ValueError("Signed gene list failed round trip")
            ids.append(eot)
            yield dict(input_ids=prefix + ids, labels=[-100] * len(prefix) + ids,
                       n_prompt_tokens=len(prefix), n_target_genes=len(chosen),
                       cell_type="mixed_glia_microglia", regime="unconditioned",
                       donor=donor, treatment=treatment, perturbation=gene, split=split)


def main():
    import scanpy as sc
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("samples", "root", "kg", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--top-genes", type=int, default=500)
    p.add_argument("--min-delta", type=float, default=0.05)
    p.add_argument("--max-new-profiles", type=int, default=4)
    p.add_argument("--max-mito", type=float, default=0.2)
    args = p.parse_args()
    if not (3 <= args.k <= 20 and 1 <= args.top_genes <= 1000 and args.min_delta > 0
            and args.max_new_profiles >= 0 and 0 < args.max_mito <= 1):
        p.error("Invalid QC, target or pooling settings")
    samples = pd.read_csv(args.samples, dtype=str)
    splits = split_pairs(samples, json.loads(args.samples.with_suffix(".splits.json").read_text()))
    kg = json.loads(args.kg.read_text())
    common = set(kg)

    def read(file):
        a = sc.read_10x_h5(str(args.root / file), gex_only=True)
        a.var_names = a.var_names.str.upper()
        a.var_names_make_unique()
        return a

    for file in samples.file:
        common.intersection_update(read(file).var_names)
    genes = sorted(common)
    if len(genes) < 1000:
        raise ValueError("Insufficient shared vocabulary")
    profiles = {(r.donor, r.treatment): pool(read(r.file), genes, args.k,
                args.max_new_profiles, args.max_mito) for r in samples.itertuples()}
    tokenizer = AutoTokenizer.from_pretrained("google/cellgemma-e4b")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for i, row in enumerate(records(profiles, splits, genes, kg, tokenizer,
                                        args.top_genes, args.min_delta), 1):
            print(json.dumps(row), file=f)
    tmp.replace(args.out)
    print(f"Wrote {i} examples to {args.out}")


if __name__ == "__main__":
    main()
