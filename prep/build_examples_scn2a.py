"""Build GSE292644 training examples: SCN2A knockout in human forebrain organoids.

Reads 10x MTX files (matrix.mtx.gz + barcodes.tsv.gz + features.tsv.gz),
pools cells per condition, and builds knockdown prompt examples.

Design: single isogenic iPSC line with three conditions:
  CTRL    — matched control (3 replicates)
  G1744X  — heterozygous SCN2A loss-of-function (3 replicates)
  KO      — full SCN2A knockout (3 replicates)

Split: train on KO vs CTRL, hold out G1744X vs CTRL as unseen perturbation.
Tests generalization from complete to partial loss of function.

    python prep/build_examples_scn2a.py \
        --samples prep/samples/GSE292644.csv \
        --root data/raw/GSE292644/extracted \
        --kg data/meta/kg_sentences.json \
        --out data/processed/examples_gse292644.jsonl
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from neurocell import prompts
from neurocell.inputs import build_profiles, scale_and_log

PERTURBATION_GENE = "SCN2A"
CONTROL = "CTRL"
EXCLUDED_DONORS = {"4396", "RL1612", "RL2122", "RL2128", "RL2105"}


def read_mtx(prefix: Path) -> "anndata.AnnData":
    """Read a 10x MTX triplet (matrix, barcodes, features) into an AnnData."""
    import anndata

    matrix = scipy.io.mmread(str(prefix) + "_matrix.mtx.gz")
    barcodes = pd.read_csv(str(prefix) + "_barcodes.tsv.gz", sep="\t", header=None)[0].values
    features = pd.read_csv(str(prefix) + "_features.tsv.gz", sep="\t", header=None)
    gene_ids = features[0].values
    gene_symbols = features[1].values

    # MTX is genes x cells; AnnData wants cells x genes
    X = sp.csr_matrix(matrix.T)
    adata = anndata.AnnData(X=X)
    adata.obs_names = barcodes
    adata.var_names = gene_symbols
    adata.var["gene_ids"] = gene_ids
    adata.var_names = adata.var_names.str.upper()
    adata.var_names_make_unique()
    return adata


def split_samples(samples: pd.DataFrame, plan: dict) -> dict[tuple[str, str], str]:
    """Assign each (donor, treatment) pair to a split.

    Single-donor dataset: split by treatment. Control is always used as the
    baseline (not a training example itself). Treated conditions go to train
    or held-out perturbation based on the splits plan.
    """
    held_treatments = set(plan.get("held_treatments", []))
    held_donors = set(plan.get("held_donors", []))
    control = plan.get("control_treatment", CONTROL)

    donors = set(samples.donor)
    if donors & EXCLUDED_DONORS:
        raise ValueError(f"Excluded pilot donors present: {donors & EXCLUDED_DONORS}")

    treatments = set(samples.treatment)
    if control not in treatments:
        raise ValueError(f"Control '{control}' not found in treatments: {treatments}")

    result = {}
    for row in samples.itertuples():
        if row.treatment == control:
            continue  # control is the baseline, not a training target
        if row.donor in held_donors:
            split = "donor"
        elif row.treatment in held_treatments:
            split = "perturbation"
        else:
            split = "train"
        result[(row.donor, row.treatment)] = split

    if not any(s == "train" for s in result.values()):
        raise ValueError("No training examples after split")
    return result


def pool_condition(adata, genes: list[str], k: int, cap: int, mito: float) -> np.ndarray:
    """QC, pool cells, and return scaled log1p profiles for one condition."""
    import scanpy as sc

    sc.pp.filter_cells(adata, min_genes=500)
    total = np.asarray(adata.X.sum(axis=1)).ravel()
    mt_mask = adata.var_names.str.startswith("MT-")
    if not mt_mask.any():
        raise ValueError("Missing mitochondrial features for QC")
    mt_counts = np.asarray(adata.X[:, mt_mask].sum(axis=1)).ravel()
    keep = np.flatnonzero(mt_counts <= mito * total)
    if cap and len(keep) > max(2, cap) * k:
        keep = np.random.default_rng(42).choice(keep, max(2, cap) * k, replace=False)

    subset = adata[keep, genes]
    n = subset.n_obs
    names, expr, _ = build_profiles(
        subset.X, genes,
        np.repeat("forebrain_organoid", n),
        np.repeat("SCN2A_line", n),
        set(genes), k=k,
    )
    if names != genes:
        raise ValueError("Gene alignment changed during pooling")
    return scale_and_log(np.expm1(expr[:cap or None].astype(float)), 10000.0)


def build_records(profiles: dict, splits: dict, genes: list[str], kg: dict,
                  tokenizer, top: int, minimum: float):
    """Yield training example records from pooled profiles."""
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is None or eot == tokenizer.unk_token_id:
        raise ValueError("Missing Gemma turn terminator")

    perturb_text = prompts.knockdown_text(PERTURBATION_GENE, kg)

    for (donor, treatment), split in sorted(splits.items()):
        control_prof = profiles[(donor, CONTROL)]
        control_mean = control_prof.mean(axis=0)
        source = prompts.top_genes(control_mean, genes)
        body = prompts.build_prompt("unconditioned", perturb_text, source)
        prefix = tokenizer.encode(prompts.wrap_prompt(body), add_special_tokens=False)

        for treated_prof in profiles[(donor, treatment)]:
            delta = treated_prof - control_mean
            idx = np.argsort(-np.abs(delta), kind="stable")
            chosen = idx[np.abs(delta[idx]) >= minimum][:top]
            if not len(chosen):
                raise ValueError(f"Empty target for {donor}/{treatment}")
            target = " ".join(
                ("+" if delta[i] > 0 else "-") + genes[i] for i in chosen
            )
            ids = tokenizer.encode(target, add_special_tokens=False)
            if tokenizer.decode(ids).split() != target.split():
                raise ValueError("Signed gene list failed round trip")
            ids.append(eot)
            yield dict(
                input_ids=prefix + ids,
                labels=[-100] * len(prefix) + ids,
                n_prompt_tokens=len(prefix),
                n_target_genes=len(chosen),
                cell_type="forebrain_organoid",
                regime="unconditioned",
                donor=donor,
                treatment=treatment,
                perturbation=PERTURBATION_GENE,
                split=split,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("samples", "root", "kg", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--top-genes", type=int, default=500)
    p.add_argument("--min-delta", type=float, default=0.05)
    p.add_argument("--max-new-profiles", type=int, default=4)
    p.add_argument("--max-mito", type=float, default=0.2)
    args = p.parse_args()

    if not (3 <= args.k <= 20 and 1 <= args.top_genes <= 1000
            and args.min_delta > 0 and args.max_new_profiles >= 0
            and 0 < args.max_mito <= 1):
        p.error("Invalid QC, target or pooling settings")

    samples = pd.read_csv(args.samples, dtype=str)
    splits_plan = json.loads(args.samples.with_suffix(".splits.json").read_text())
    splits = split_samples(samples, splits_plan)
    kg = json.loads(args.kg.read_text())

    if PERTURBATION_GENE not in kg:
        raise ValueError(f"{PERTURBATION_GENE} not in kg_sentences.json")

    # Read all samples, find common vocabulary
    common = set(kg)
    adatas = {}
    for row in samples.itertuples():
        prefix = args.root / row.file
        adata = read_mtx(prefix)
        adatas[(row.donor, row.treatment, row.file)] = adata
        common.intersection_update(adata.var_names)

    genes = sorted(common)
    if len(genes) < 1000:
        raise ValueError(f"Insufficient shared vocabulary: {len(genes)}")

    # Pool each condition
    profiles = {}
    for row in samples.itertuples():
        key = (row.donor, row.treatment)
        adata = adatas[(row.donor, row.treatment, row.file)]
        pooled = pool_condition(adata, genes, args.k, args.max_new_profiles, args.max_mito)
        if key not in profiles:
            profiles[key] = pooled
        else:
            profiles[key] = np.vstack([profiles[key], pooled])

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/cellgemma-e4b")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".jsonl.tmp")
    count = 0
    with tmp.open("w") as f:
        for row in build_records(profiles, splits, genes, kg, tokenizer,
                                  args.top_genes, args.min_delta):
            print(json.dumps(row), file=f)
            count += 1
    tmp.replace(args.out)
    print(f"Wrote {count} examples to {args.out}")


if __name__ == "__main__":
    main()
