"""Convert GSE186301 (human iPSC microglia, LPS+IFNg / ATPgS / PGE2) to sample sheet + per-condition h5ad.

Live GEO structure verified on the real files (2026-12-24):
  - `GSE186301_Metadata.txt.gz` (1.1 MB): 20,231 singlet microglia rows.
    R `write.table` format: 17 header columns + leading quoted barcode row-name column.
    Barcodes use **dash** suffix: `"AAACCTGAGCGGCTTC-1"`.
    4 donors (`SFC180-01-01`, `SFC841-03-01`, `SFC854-03-02`, `SFC856-03-04`),
    5 pools (`Pool_1`, `Pool_2`, `Pool_3`, `Pool_4`, `Pool_4b` — SFC854 has two pools!),
    8 groups: `Control`, `ATPgS_24h`, `LPSIFNg_24h`, `LPSIFNg_48h`,
              `LPSIFNg_48h_ATPgS_24h`, `PGE2_24h`, `PGE2_48h`, `PGE2_48h_ATPgS_24h`.
  - `GSE186301_Counts_ProteinCodingGenes.txt.gz` (47 MB): dense tab-delimited text matrix.
    R `write.table` format: N column headers + leading quoted gene-symbol column per row.
    Barcodes use **dot** suffix (`"AAACCTGAGCGGCTTC.1"` — R `check.names=TRUE`)!
    We normalize `-1`/`.1` before joining so 100% of barcodes match.

Pairing rule:
  - Keep `(donor, pool)` as the `donor` key (e.g. `SFC854-03-02__Pool_4` vs `SFC854-03-02__Pool_4b`)
    so every treated sample pairs strictly with the `Control` from the **same donor and pool**.

Usage:
    python convert_gse186301.py --raw-dir data/raw/GSE186301 \
        --out-dir data/processed/GSE186301 --sheet prep/samples/GSE186301.csv
"""

from __future__ import annotations

import argparse
import gzip
import pathlib
from collections import defaultdict

import numpy as np
import scipy.sparse as sp

from sample_sheet_utils import (
    check_integer_counts,
    dedup_uppercase_genes,
    normalize_barcode,
    safe_name,
    write_h5ad_minimal,
    write_sample_sheet,
)

PERTURB_TYPE = {
    "Control": "control",
    "ATPgS_24h": "small_molecule",
    "PGE2_24h": "small_molecule",
    "PGE2_48h": "small_molecule",
    "PGE2_48h_ATPgS_24h": "combo_small_molecule",
    "LPSIFNg_24h": "cytokine_tlr_combo",
    "LPSIFNg_48h": "cytokine_tlr_combo",
    "LPSIFNg_48h_ATPgS_24h": "cytokine_tlr_small_molecule_combo",
}


def _dot_to_dash(bc: str) -> str:
    """Undo R `check.names=TRUE` conversion (`ACGT.2` -> `ACGT-2`) while keeping pool suffix."""
    return str(bc).strip().replace(".", "-")


def read_metadata(path: pathlib.Path) -> tuple[dict[str, dict[str, str]], dict[tuple[str, str, str], int]]:
    meta: dict[str, dict[str, str]] = {}
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        header = [h.strip().strip('"') for h in fh.readline().rstrip("\r\n").split("\t")]
        for ln in fh:
            parts = [x.strip().strip('"') for x in ln.rstrip("\r\n").split("\t")]
            # R write.table: parts[0] is rowname (barcode), parts[1:] align with header.
            if len(parts) == len(header) + 1:
                bc_raw, fields = parts[0], parts[1:]
            elif len(parts) == len(header):
                bc_raw, fields = parts[0], parts
            else:
                raise ValueError(f"unexpected column count {len(parts)} (header {len(header)}) in {path}")
            rec = dict(zip(header, fields))
            bc = _dot_to_dash(bc_raw)
            rec["barcode_raw"] = bc_raw
            if bc in meta:
                raise ValueError(f"duplicate barcode {bc} in {path}")
            meta[bc] = rec
            counts[(rec["donor"], rec["pool"], rec["Group"])] += 1
    return meta, counts


def read_counts_sparse(path: pathlib.Path, keep_barcodes: set[str]) -> tuple[sp.csr_matrix, list[str], list[str]]:
    """Stream the dense R-table text matrix directly into a (cells x genes) CSR int32 matrix."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        col_names_raw = [c.strip().strip('"') for c in fh.readline().rstrip("\r\n").split("\t")]
        col_norm = [_dot_to_dash(c) for c in col_names_raw]
        keep_idx = np.array([i for i, b in enumerate(col_norm) if b in keep_barcodes], dtype=np.int32)
        kept_barcodes = [col_norm[i] for i in keep_idx]

        genes: list[str] = []
        row_chunks: list[np.ndarray] = []
        col_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []
        for gi, ln in enumerate(fh):
            parts = ln.rstrip("\r\n").split("\t")
            gene = parts[0].strip().strip('"')
            if len(parts) != len(col_names_raw) + 1:
                raise ValueError(f"row {gi} ({gene}) has {len(parts)} fields, expected {len(col_names_raw) + 1}")
            vals = np.fromiter((int(parts[i + 1]) for i in keep_idx), dtype=np.int32, count=len(keep_idx))
            nz = np.flatnonzero(vals)
            genes.append(gene)
            if nz.size:
                row_chunks.append(nz.astype(np.int32))
                col_chunks.append(np.full(nz.size, gi, dtype=np.int32))
                val_chunks.append(vals[nz])

    rows = np.concatenate(row_chunks) if row_chunks else np.empty(0, dtype=np.int32)
    cols = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.int32)
    vals = np.concatenate(val_chunks) if val_chunks else np.empty(0, dtype=np.int32)
    X = sp.coo_matrix((vals, (rows, cols)), shape=(len(kept_barcodes), len(genes)), dtype=np.int32).tocsr()
    return X, kept_barcodes, genes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw/GSE186301")
    ap.add_argument("--out-dir", default="data/processed/GSE186301")
    ap.add_argument("--sheet", default="prep/samples/GSE186301.csv")
    ap.add_argument("--min-genes", type=int, default=500)
    ap.add_argument("--groups", default=None, help="comma-separated subset of Group values (default: all)")
    args = ap.parse_args()

    raw_dir = pathlib.Path(args.raw_dir)
    out_dir = pathlib.Path(args.out_dir)
    meta, combo_counts = read_metadata(raw_dir / "GSE186301_Metadata.txt.gz")
    print(f"metadata: {len(meta)} unique normalized barcodes across {len(combo_counts)} (donor, pool, Group) combos")

    allowed_groups = {g.strip() for g in args.groups.split(",")} if args.groups else None
    selected_bcs = {
        bc for bc, rec in meta.items()
        if allowed_groups is None or rec["Group"] in allowed_groups
    }
    X, barcodes, genes = read_counts_sparse(raw_dir / "GSE186301_Counts_ProteinCodingGenes.txt.gz", selected_bcs)
    print(f"matched {len(barcodes)}/{len(selected_bcs)} barcodes ({100.0 * len(barcodes) / max(len(selected_bcs), 1):.2f}%), {len(genes)} genes")
    if not check_integer_counts(X):
        raise ValueError("GSE186301 counts matrix is not non-negative integer")

    n_genes_cell = np.asarray((X > 0).sum(axis=1)).ravel()
    keep_qc = n_genes_cell >= args.min_genes
    X = X[keep_qc].tocsr()
    barcodes = [b for b, k in zip(barcodes, keep_qc) if k]
    X, genes_u, n_dup = dedup_uppercase_genes(X, genes)
    print(f"after min_genes>={args.min_genes}: {len(barcodes)} cells, {X.shape[1]} genes (dedup dropped {n_dup})")

    buckets: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, bc in enumerate(barcodes):
        rec = meta[bc]
        buckets[(rec["donor"], rec["pool"], rec["Group"])].append(i)

    rows: list[dict[str, object]] = []
    for (donor, pool, group) in sorted(buckets):
        idx = np.array(buckets[(donor, pool, group)], dtype=np.int32)
        sub = X[idx].tocsr()
        sub_bc = [meta[barcodes[i]]["barcode_raw"] for i in idx]
        donor_pool = f"{donor}__{pool}"
        out_name = f"GSE186301_{safe_name(donor_pool)}_{safe_name(group)}.h5ad"
        ptype = PERTURB_TYPE.get(group, "unknown")
        write_h5ad_minimal(
            out_dir / out_name,
            sub,
            sub_bc,
            genes_u,
            obs_columns={
                "donor": [donor_pool] * len(idx),
                "donor_raw": [donor] * len(idx),
                "pool": [pool] * len(idx),
                "treatment": [group] * len(idx),
                "control_treatment": ["Control"] * len(idx),
                "cell_type": ["ipsc_microglia"] * len(idx),
                "perturbation_type": [ptype] * len(idx),
                "sex": [meta[barcodes[i]].get("sex", "") for i in idx],
            },
            uns={"accession": "GSE186301", "donor_raw": donor, "pool": pool, "group": group},
        )
        rows.append({
            "file": out_name,
            "donor": donor_pool,
            "treatment": group,
            "gsm": "",
            "control_treatment": "Control",
            "cell_type": "ipsc_microglia",
            "perturbation_type": ptype,
            "perturbation_raw": group,
            "format": "h5ad",
            "n_cells": int(len(idx)),
        })

    write_sample_sheet(pathlib.Path(args.sheet), rows)
    print(f"wrote {len(rows)} per-condition h5ads and sample sheet {args.sheet}")


if __name__ == "__main__":
    main()
