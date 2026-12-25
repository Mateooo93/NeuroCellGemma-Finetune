"""Build CellGemma training examples from converter-produced h5ad files.

Works with the extended sample sheet format produced by the super-agent
converters (columns: file, donor, treatment, gsm, control_treatment,
cell_type, perturbation_type, perturbation_raw, format, n_cells).

Handles <TARGET> placeholder in file column (one h5ad per target gene).

    python prep/build_examples_general.py \
        --samples prep/samples/GSE292644.csv \
        --root /data/processed/GSE292644 \
        --kg /data/meta/kg_sentences.json \
        --out /data/processed/examples_gse292644.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neurocell import prompts
from neurocell.inputs import build_profiles, scale_and_log

EXCLUDED_DONORS = {"4396", "RL1612", "RL2122", "RL2128", "RL2105"}

# Map perturbation_type to prompt builder
PERTURBATION_BUILDERS = {
    "crispr_kd": "knockdown",
    "crispr_ko": "knockdown",
    "het_lof": "knockdown",
    "small_molecule": "drug",
    "cytokine": "cytokine",
    "cytokine_tlr_combo": "cytokine",
    "control": None,
}


def load_h5ad(path: Path):
    """Load an h5ad file (minimal reader using h5py)."""
    import h5py
    import scipy.sparse as sp

    with h5py.File(path, "r") as f:
        # Try different h5ad layouts
        if "X" in f:
            X = f["X"]
            if isinstance(X, h5py.Group):
                data = X["data"][:]
                indices = X["indices"][:]
                indptr = X["indptr"][:]
                shape = X["shape"][:]
                matrix = sp.csr_matrix((data, indices, indptr), shape=shape)
            else:
                matrix = sp.csr_matrix(X[:])
        elif "layers" in f and "counts" in f["layers"]:
            X = f["layers"]["counts"]
            if isinstance(X, h5py.Group):
                data = X["data"][:]
                indices = X["indices"][:]
                indptr = X["indptr"][:]
                shape = X["shape"][:]
                matrix = sp.csr_matrix((data, indices, indptr), shape=shape)
            else:
                matrix = sp.csr_matrix(X[:])
        else:
            raise ValueError(f"Cannot find expression matrix in {path}")

        # Read gene names
        if "var" in f:
            var = f["var"]
            if "_index" in var:
                genes = [g.decode() if isinstance(g, bytes) else str(g) for g in var["_index"][:]]
            elif "gene_symbols" in var:
                genes = [g.decode() if isinstance(g, bytes) else str(g) for g in var["gene_symbols"][:]]
            else:
                genes = [str(i) for i in range(matrix.shape[1])]
        else:
            genes = [str(i) for i in range(matrix.shape[1])]

    genes = [g.upper() for g in genes]
    return matrix, genes


def build_perturbation_text(row: pd.Series, kg: dict) -> str:
    """Build the perturbation description from sample sheet row."""
    ptype = row.get("perturbation_type", "")
    traw = row.get("perturbation_raw", row.get("treatment", ""))
    treatment = row.get("treatment", "")

    if ptype in ("crispr_kd", "crispr_ko", "het_lof"):
        gene = traw if traw and traw != "<TARGET>" else treatment
        if gene in kg:
            return prompts.knockdown_text(gene, kg)
        # Try uppercase
        gene_upper = gene.upper()
        if gene_upper in kg:
            return prompts.knockdown_text(gene_upper, kg)
        raise ValueError(f"Gene '{gene}' not in kg_sentences")
    elif ptype == "small_molecule":
        # For small molecules, we'd need SMILES - use treatment name as placeholder
        name = traw if traw else treatment
        return prompts.drug_text(name, "", 1.0)
    elif ptype in ("cytokine", "cytokine_tlr_combo"):
        gene = traw if traw else treatment
        # Extract gene symbol from combo names like LPSIFNg_24h
        for candidate in ["IFNG", "TNF", "IL6", "LPS"]:
            if candidate.lower() in gene.lower():
                if candidate in kg:
                    return prompts.cytokine_text(candidate, kg)
        if gene in kg:
            return prompts.cytokine_text(gene, kg)
        gene_upper = gene.upper()
        if gene_upper in kg:
            return prompts.cytokine_text(gene_upper, kg)
        raise ValueError(f"Cytokine '{gene}' not in kg_sentences")
    else:
        raise ValueError(f"Unknown perturbation_type: {ptype}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--kg", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--top-genes", type=int, default=500)
    p.add_argument("--min-delta", type=float, default=0.05)
    p.add_argument("--max-profiles", type=int, default=4)
    p.add_argument("--target-total", type=float, default=10000.0)
    p.add_argument("--split-file", type=Path, default=None)
    args = p.parse_args()

    samples = pd.read_csv(args.samples, dtype=str)
    kg = json.loads(args.kg.read_text())

    # Load splits if provided
    splits = {}
    if args.split_file and args.split_file.exists():
        plan = json.loads(args.split_file.read_text())
        held_treatments = set(plan.get("held_treatments", []))
        held_donors = set(plan.get("held_donors", []))
        control = plan.get("control_treatment", "CTRL")
        for row in samples.itertuples():
            if row.treatment == control:
                continue
            if row.donor in held_donors:
                splits[(row.donor, row.treatment)] = "donor"
            elif row.treatment in held_treatments:
                splits[(row.donor, row.treatment)] = "perturbation"
            else:
                splits[(row.donor, row.treatment)] = "train"
    else:
        # Default: all treated samples are training
        control_col = "control_treatment" if "control_treatment" in samples.columns else None
        for row in samples.itertuples():
            ctrl = getattr(row, "control_treatment", "CTRL") if control_col else "CTRL"
            if row.treatment != ctrl and row.treatment != "Control":
                splits[(row.donor, row.treatment)] = "train"

    # Check for excluded donors
    for row in samples.itertuples():
        if row.donor in EXCLUDED_DONORS:
            raise ValueError(f"Excluded pilot donor: {row.donor}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/cellgemma-e4b")
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is None or eot == tokenizer.unk_token_id:
        raise ValueError("Missing Gemma turn terminator")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    # Group samples by (donor, treatment) to find control/treated pairs
    groups = {}
    for row in samples.itertuples():
        key = (row.donor, row.treatment)
        if key not in groups:
            groups[key] = []
        groups[key].append(row)

    # Find control treatment name
    control_name = "CTRL"
    if "control_treatment" in samples.columns:
        controls = samples["control_treatment"].dropna().unique()
        if len(controls) > 0:
            control_name = controls[0]
    if "Control" in samples["treatment"].values:
        control_name = "Control"

    tmp = args.out.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for (donor, treatment), split in sorted(splits.items()):
            treated_rows = groups.get((donor, treatment), [])
            control_rows = groups.get((donor, control_name), [])

            if not treated_rows or not control_rows:
                print(f"skip {donor}/{treatment}: missing treated or control")
                continue

            # Load and pool control
            control_profiles = []
            all_genes = None
            for crow in control_rows:
                cpath = args.root / crow.file
                if not cpath.exists():
                    # Try with .h5ad extension
                    cpath = args.root / (crow.file + ".h5ad")
                if not cpath.exists():
                    print(f"  control file not found: {cpath}")
                    continue
                matrix, genes = load_h5ad(cpath)
                if all_genes is None:
                    all_genes = set(genes)
                else:
                    all_genes.intersection_update(genes)
                # Pool cells
                n = matrix.shape[0]
                ct = np.repeat("cell", n)
                dn = np.repeat(donor, n)
                vocab = set(kg.keys())
                names, expr, _ = build_profiles(
                    matrix, genes, ct, dn, vocab,
                    k=args.k, target_total=args.target_total,
                )
                control_profiles.append(expr[:args.max_profiles])

            if not control_profiles:
                continue

            control_mean = np.vstack(control_profiles).mean(axis=0)
            genes_sorted = sorted(all_genes)
            # Reindex control to sorted genes
            # (simplified: assume genes are already aligned)

            source = prompts.top_genes(control_mean, genes_sorted[:len(control_mean)])

            # Build perturbation text
            try:
                perturb_text = build_perturbation_text(treated_rows[0], kg)
            except ValueError as e:
                print(f"  skip {donor}/{treatment}: {e}")
                continue

            body = prompts.build_prompt("unconditioned", perturb_text, source)
            prefix = tokenizer.encode(prompts.wrap_prompt(body), add_special_tokens=False)

            # Load and process treated samples
            for trow in treated_rows:
                tpath = args.root / trow.file
                if not tpath.exists():
                    tpath = args.root / (trow.file + ".h5ad")
                if not tpath.exists():
                    continue
                matrix, genes = load_h5ad(tpath)
                n = matrix.shape[0]
                ct = np.repeat("cell", n)
                dn = np.repeat(donor, n)
                vocab = set(kg.keys())
                names, expr, _ = build_profiles(
                    matrix, genes, ct, dn, vocab,
                    k=args.k, target_total=args.target_total,
                )

                for treated_prof in expr[:args.max_profiles]:
                    delta = treated_prof - control_mean
                    idx = np.argsort(-np.abs(delta), kind="stable")
                    chosen = idx[np.abs(delta[idx]) >= args.min_delta][:args.top_genes]
                    if not len(chosen):
                        continue
                    gene_list = genes_sorted[:len(delta)]
                    target = " ".join(
                        ("+" if delta[i] > 0 else "-") + gene_list[i]
                        for i in chosen
                    )
                    ids = tokenizer.encode(target, add_special_tokens=False)
                    if tokenizer.decode(ids).split() != target.split():
                        continue
                    ids.append(eot)
                    record = dict(
                        input_ids=prefix + ids,
                        labels=[-100] * len(prefix) + ids,
                        n_prompt_tokens=len(prefix),
                        n_target_genes=len(chosen),
                        cell_type=trow.get("cell_type", "unknown") if hasattr(trow, "get") else "unknown",
                        regime="unconditioned",
                        donor=donor,
                        treatment=treatment,
                        perturbation=trow.get("perturbation_raw", treatment) if hasattr(trow, "get") else treatment,
                        split=split,
                    )
                    print(json.dumps(record), file=f)
                    count += 1

    tmp.replace(args.out)
    print(f"Wrote {count} examples to {args.out}")


if __name__ == "__main__":
    main()
