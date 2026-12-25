"""Convert GSE292644 (SCN2A KO & G1744X human forebrain organoids) to sample sheet + per-condition h5ad.

Live GEO structure verified via `filelist.txt` and partial header peek on 2026-12-24:
  - Single multiplexed GSM (`GSM8862765`), 9 Cell Ranger v7.0.0 10x MTX triplets:
      GSM8862765_CTRL_{1,2,3}_{barcodes.tsv,features.tsv,matrix.mtx}.gz
      GSM8862765_SCN2A_G1744X_{1,2,3}_{barcodes.tsv,features.tsv,matrix.mtx}.gz
      GSM8862765_SCN2A_KO_{1,2,3}_{barcodes.tsv,features.tsv,matrix.mtx}.gz
  - IMPORTANT: These are **unfiltered raw_feature_bc_matrix** files!
    Verified `CTRL_1` header: `37143 639946 50012728` (639,946 Fixed-RNA Flex droplets,
    24-bp barcodes like `AAACAAGCAAACAAGAACTTTAGG-1`, integer UMI counts, plus
    `DEPRECATED_ENSG*` trailing rows in `features.tsv.gz`).
  - Therefore we MUST filter empty droplets (`--min-genes`, `--min-umi`, `--max-pct-mt`)
    before saving per-condition raw-count `.h5ad` files.

Usage:
    # Write sample sheet pointing to converted per-condition h5ads:
    python convert_gse292644.py --raw-dir data/raw/GSE292644/extracted \
        --out-dir data/processed/GSE292644 --sheet prep/samples/GSE292644.csv

    # Plan/manifest only (no raw files required):
    python convert_gse292644.py --manifest-only --sheet prep/samples/GSE292644.csv
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from sample_sheet_utils import (
    check_integer_counts,
    dedup_uppercase_genes,
    read_10x_mtx,
    write_h5ad_minimal,
    write_sample_sheet,
)

GSM = "8862765"
CONDITIONS = ("CTRL", "SCN2A_G1744X", "SCN2A_KO")
BATCHES = (1, 2, 3)

PERTURB_TYPE = {
    "CTRL": "control",
    "SCN2A_G1744X": "het_lof",
    "SCN2A_KO": "crispr_ko",
}


def filter_cells(X, genes: list[str], min_genes: int, min_umi: int, max_pct_mt: float) -> np.ndarray:
    n_genes = np.asarray((X > 0).sum(axis=1)).ravel()
    total_umi = np.asarray(X.sum(axis=1)).ravel()
    mt_mask = np.array([g.upper().startswith("MT-") for g in genes], dtype=bool)
    mt_umi = np.asarray(X[:, mt_mask].sum(axis=1)).ravel() if mt_mask.any() else np.zeros_like(total_umi)
    pct_mt = np.where(total_umi > 0, 100.0 * mt_umi / np.maximum(total_umi, 1), 100.0)
    return (n_genes >= min_genes) & (total_umi >= min_umi) & (pct_mt < max_pct_mt)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw/GSE292644/extracted")
    ap.add_argument("--out-dir", default="data/processed/GSE292644")
    ap.add_argument("--sheet", default="prep/samples/GSE292644.csv")
    ap.add_argument("--min-genes", type=int, default=500)
    ap.add_argument("--min-umi", type=int, default=800)
    ap.add_argument("--max-pct-mt", type=float, default=10.0)
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()

    raw_dir = pathlib.Path(args.raw_dir)
    out_dir = pathlib.Path(args.out_dir)
    rows: list[dict[str, object]] = []

    for batch in BATCHES:
        donor = f"H1_batch{batch}"
        for cond in CONDITIONS:
            prefix = f"GSM{GSM}_{cond}_{batch}"
            out_name = f"{prefix}.h5ad"
            if args.manifest_only:
                rows.append({
                    "file": out_name,
                    "donor": donor,
                    "treatment": cond,
                    "gsm": GSM,
                    "control_treatment": "CTRL",
                    "cell_type": "forebrain_organoid",
                    "perturbation_type": PERTURB_TYPE[cond],
                    "perturbation_raw": cond,
                    "format": "h5ad",
                    "n_cells": "",
                })
                continue

            bc_p = raw_dir / f"{prefix}_barcodes.tsv.gz"
            ft_p = raw_dir / f"{prefix}_features.tsv.gz"
            mx_p = raw_dir / f"{prefix}_matrix.mtx.gz"
            missing = [str(p) for p in (bc_p, ft_p, mx_p) if not p.exists()]
            if missing:
                raise FileNotFoundError(f"missing 10x MTX file(s): {missing}")

            X, barcodes, symbols = read_10x_mtx(bc_p, ft_p, mx_p, gex_only=True)
            if not check_integer_counts(X):
                raise ValueError(f"non-integer or negative values in {mx_p}")

            keep = filter_cells(X, symbols, args.min_genes, args.min_umi, args.max_pct_mt)
            X = X[keep].tocsr()
            kept_bc = [b for b, k in zip(barcodes, keep) if k]
            X, symbols_u, n_dup = dedup_uppercase_genes(X, symbols)

            write_h5ad_minimal(
                out_dir / out_name,
                X,
                kept_bc,
                symbols_u,
                obs_columns={
                    "donor": [donor] * len(kept_bc),
                    "treatment": [cond] * len(kept_bc),
                    "control_treatment": ["CTRL"] * len(kept_bc),
                    "cell_type": ["forebrain_organoid"] * len(kept_bc),
                    "perturbation_type": [PERTURB_TYPE[cond]] * len(kept_bc),
                },
                uns={
                    "accession": "GSE292644",
                    "gsm": f"GSM{GSM}",
                    "source_prefix": prefix,
                    "genes_dedup_dropped": str(n_dup),
                    "filter": f"min_genes>={args.min_genes},min_umi>={args.min_umi},pct_mt<{args.max_pct_mt}",
                },
            )
            print(f"{prefix}: kept {len(kept_bc)}/{len(barcodes)} droplets, {X.shape[1]} genes (dedup dropped {n_dup})")
            rows.append({
                "file": out_name,
                "donor": donor,
                "treatment": cond,
                "gsm": GSM,
                "control_treatment": "CTRL",
                "cell_type": "forebrain_organoid",
                "perturbation_type": PERTURB_TYPE[cond],
                "perturbation_raw": cond,
                "format": "h5ad",
                "n_cells": len(kept_bc),
            })

    write_sample_sheet(pathlib.Path(args.sheet), rows)
    print(f"wrote {len(rows)} rows to {args.sheet}")


if __name__ == "__main__":
    main()
