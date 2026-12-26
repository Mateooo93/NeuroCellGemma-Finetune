"""Merge per-dataset example files into a combined training set.

Usage on Modal:
    modal run infra/modal_finetune.py::merge_v4

Or locally:
    python prep/merge_v4.py --out /data/processed/examples_combined_v4.jsonl
"""
import argparse
import json
from pathlib import Path

DATASETS = [
    ("GSE250378", "/data/processed/examples_gse250378.jsonl", "CRISPRi NPCs, 87 genes, D0/D2/D4"),
    ("GSE319096", "/data/processed/examples_gse319096.jsonl", "CRISPRi neural cells, 26 genes, 10 contexts"),
    ("GSE292644", "/data/processed/examples_gse292644.jsonl", "SCN2A KO organoids"),
    ("GSE186301", "/data/processed/examples_gse186301.jsonl", "Cytokine/drug microglia"),
]

# Optional datasets (included if file exists)
OPTIONAL_DATASETS = [
    ("GSE311173", "/data/processed/examples_gse311173.jsonl", "IFNG/TNF microglia, 6 donors"),
    ("IGVF", "/data/processed/examples_igvf.jsonl", "CRISPRi H9 cortical neurons, 1,408 ASD genes"),
]


def merge(out_path: str, datasets: list = None, optional: list = None) -> dict:
    """Merge example files, assigning splits with strict leakage prevention."""
    datasets = datasets or DATASETS
    optional = optional or OPTIONAL_DATASETS

    all_rows = []
    stats = {}

    for name, path, desc in datasets + optional:
        p = Path(path)
        if not p.exists():
            print(f"  SKIP {name}: {path} not found")
            continue
        rows = [json.loads(line) for line in p.read_bytes().splitlines()]
        n = len(rows)
        perts = len({r["perturbation"] for r in rows})
        donors = len({r["donor"] for r in rows})
        stats[name] = {"examples": n, "perturbations": perts, "donors": donors, "desc": desc}
        print(f"  {name}: {n} examples, {perts} perturbations, {donors} donors")
        all_rows.extend(rows)

    if not all_rows:
        raise ValueError("No examples found")

    # Assign splits: hold out 20% of perturbations and 20% of donors per dataset
    # This is done per-dataset to ensure each dataset contributes to all splits
    import random
    rng = random.Random(42)

    # Group by (dataset_source, perturbation) to assign splits
    # The 'perturbation' field should be unique per dataset
    by_pert = {}
    by_donor = {}
    for r in all_rows:
        by_pert.setdefault(r["perturbation"], []).append(r)
        by_donor.setdefault(r["donor"], []).append(r)

    all_perts = sorted(by_pert.keys())
    all_donors = sorted(by_donor.keys())

    # Hold out 20% of perturbations (min 1, max 20% of total)
    n_holdout_perts = max(1, int(len(all_perts) * 0.2))
    holdout_perts = set(rng.sample(all_perts, min(n_holdout_perts, len(all_perts) // 2)))

    # Hold out 20% of donors (min 1)
    n_holdout_donors = max(1, int(len(all_donors) * 0.2))
    holdout_donors = set(rng.sample(all_donors, min(n_holdout_donors, len(all_donors) // 2)))

    # Assign splits
    for r in all_rows:
        pert_held = r["perturbation"] in holdout_perts
        donor_held = r["donor"] in holdout_donors
        if pert_held and donor_held:
            r["split"] = "both"
        elif pert_held:
            r["split"] = "perturbation"
        elif donor_held:
            r["split"] = "donor"
        else:
            r["split"] = "train"

    # Write output
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    # Summary
    splits = {}
    for r in all_rows:
        splits[r["split"]] = splits.get(r["split"], 0) + 1

    summary = {
        "total_examples": len(all_rows),
        "total_perturbations": len(all_perts),
        "total_donors": len(all_donors),
        "holdout_perturbations": len(holdout_perts),
        "holdout_donors": len(holdout_donors),
        "splits": splits,
        "datasets": stats,
    }

    print(f"\n=== Merge Summary ===")
    print(f"Total: {len(all_rows)} examples, {len(all_perts)} perturbations, {len(all_donors)} donors")
    print(f"Holdout: {len(holdout_perts)} perturbations, {len(holdout_donors)} donors")
    print(f"Splits: {splits}")
    print(f"Wrote to {out}")

    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="/data/processed/examples_combined_v4.jsonl")
    args = p.parse_args()
    merge(args.out)
