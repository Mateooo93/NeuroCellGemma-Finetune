"""Convert GSE250378 (87 ASD genes CRISPRi CROP-seq) to sample sheet + per-condition h5ad.

Live GEO structure verified directly from `filelist.txt` and real `*_pcr.h5ad.gz` files
(D0/D2/D4 Lib1) on 2026-12-24:
  - 18 files inside `GSE250378_RAW.tar` (NOT 10x MTX — they are `.h5ad.gz`!):
      9 transcriptome libraries: `GSM7978114..116` (D0 Lib1..3), `120..122` (D2 Lib1..3),
                                 `126..128` (D4 Lib1..3), named `*_10X.h5ad.gz`
      9 sgRNA PCR libraries:     `GSM7978117..119` (D0 Lib1..3), `123..125` (D2 Lib1..3),
                                 `129..131` (D4 Lib1..3), named `*_pcr.h5ad.gz`
  - Verified `*_pcr.h5ad.gz` layout:
      `X`: CSR float32 containing exact integer UMIs (shape ~400k raw barcodes x 91 guides)
      `obs['barcode']`: 16-bp barcode WITHOUT `-1` suffix (e.g. `AAACCCAAGAAACGTC`)
      `var['gene_id']`: 87 target gene symbols (including MAP1A, SCN2A, SPAST, TRIP12,
                        plus alias SUV420H1 -> KMT5B) + 4 NTCs (`NTC_5404`, `NTC_3083`,
                        `NTC_5406`, `NTC_5408`).
  - Join strips trailing `-1`/`.1` from 10X barcodes before matching `obs['barcode']`.
  - Pairing rule: within each `(day, replicate)` library pair, compare each target gene
    against the pooled `NTC` control cells from the exact same library.

Usage:
    # From extracted directory (supports .h5ad or .h5ad.gz):
    python convert_gse250378.py --raw-dir data/raw/atlas_reconstruction/extracted_GSE250378 \
        --out-dir data/processed/GSE250378 --sheet prep/samples/GSE250378.csv

    # Plan/manifest only (lists expected 9 library pairs):
    python convert_gse250378.py --manifest-only --sheet prep/samples/GSE250378.csv
"""

from __future__ import annotations

import argparse
import gzip
import pathlib
import re
import shutil
import tempfile
from collections import defaultdict

import numpy as np
import scipy.sparse as sp

from sample_sheet_utils import (
    canonical_gene,
    check_integer_counts,
    dedup_uppercase_genes,
    normalize_barcode,
    read_h5ad_raw_minimal,
    safe_name,
    write_h5ad_minimal,
    write_sample_sheet,
)

# Ensembl ID -> gene symbol mapping (built by build_gene_map.py)
_GENE_MAP: dict[str, str] | None = None


def _load_gene_map() -> dict[str, str]:
    global _GENE_MAP
    if _GENE_MAP is None:
        map_path = pathlib.Path("/data/meta/ensembl_to_symbol.tsv")
        if not map_path.exists():
            # Try relative path for local testing
            map_path = pathlib.Path(__file__).parent / "ensembl_to_symbol.tsv"
        _GENE_MAP = {}
        if map_path.exists():
            with open(map_path) as f:
                next(f)  # header
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) == 2:
                        _GENE_MAP[parts[0]] = parts[1]
            print(f"Loaded {len(_GENE_MAP)} Ensembl->symbol mappings from {map_path}")
        else:
            print(f"WARNING: gene map not found at {map_path}, using raw IDs")
    return _GENE_MAP


def _map_genes_to_symbols(gene_ids: list[str]) -> list[str]:
    """Map Ensembl IDs (with version) to gene symbols. Falls back to original ID."""
    mapping = _load_gene_map()
    if not mapping:
        return gene_ids
    result = []
    n_mapped = 0
    for gid in gene_ids:
        clean = str(gid).split(".")[0]
        symbol = mapping.get(clean)
        if symbol:
            result.append(symbol)
            n_mapped += 1
        else:
            result.append(str(gid))
    print(f"  Mapped {n_mapped}/{len(gene_ids)} Ensembl IDs to symbols")
    return result

# Exact verified pairing from GSE250378_filelist.txt
LIBRARY_PAIRS = [
    ("D0_Lib1", "7978114", "7978117"),
    ("D0_Lib2", "7978115", "7978118"),
    ("D0_Lib3", "7978116", "7978119"),
    ("D2_Lib1", "7978120", "7978123"),
    ("D2_Lib2", "7978121", "7978124"),
    ("D2_Lib3", "7978122", "7978125"),
    ("D4_Lib1", "7978126", "7978129"),
    ("D4_Lib2", "7978127", "7978130"),
    ("D4_Lib3", "7978128", "7978131"),
]

CELL_LINE = "AICS-0090_cl391"


def _open_h5ad_maybe_gz(path: pathlib.Path, tmpdir: pathlib.Path) -> pathlib.Path:
    if not str(path).endswith(".gz"):
        return path
    out = tmpdir / path.name[:-3]
    with gzip.open(path, "rb") as fi, open(out, "wb") as fo:
        shutil.copyfileobj(fi, fo, 16 * 1024 * 1024)
    return out


def _find_lib_file(raw_dir: pathlib.Path, gsm: str, lib: str, kind: str) -> pathlib.Path:
    for ext in (".h5ad", ".h5ad.gz"):
        cand = raw_dir / f"GSM{gsm}_{lib}_{kind}{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"missing GSM{gsm}_{lib}_{kind}.h5ad(.gz) under {raw_dir}")


def assign_singlets(
    pcr_X: sp.csr_matrix,
    pcr_barcodes: list[str],
    guide_names: list[str],
    min_umi: int = 3,
    min_ratio: float = 2.0,
) -> dict[str, tuple[str, str, int]]:
    """Return normalized_barcode -> (canonical_target, raw_guide_id, top_umi)."""
    indptr, indices, data = pcr_X.indptr, pcr_X.indices, pcr_X.data
    assigned: dict[str, tuple[str, str, int]] = {}
    for i, bc in enumerate(pcr_barcodes):
        s, e = indptr[i], indptr[i + 1]
        if s == e:
            continue
        d = data[s:e]
        idx = indices[s:e]
        if d.size == 1:
            top_v, top_j, second_v = float(d[0]), int(idx[0]), 0.0
        else:
            p = np.argpartition(d, -2)[-2:]
            if d[p[1]] >= d[p[0]]:
                top_v, top_j, second_v = float(d[p[1]]), int(idx[p[1]]), float(d[p[0]])
            else:
                top_v, top_j, second_v = float(d[p[0]]), int(idx[p[0]]), float(d[p[1]])
        if top_v >= min_umi and top_v >= min_ratio * second_v:
            raw_g = guide_names[top_j].strip()
            target = "NTC" if raw_g.upper().startswith("NTC") else canonical_gene(raw_g)
            assigned[normalize_barcode(bc)] = (target, raw_g, int(round(top_v)))
    return assigned


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw/atlas_reconstruction/extracted_GSE250378")
    ap.add_argument("--out-dir", default="data/processed/GSE250378")
    ap.add_argument("--sheet", default="prep/samples/GSE250378.csv")
    ap.add_argument("--min-genes", type=int, default=500)
    ap.add_argument("--min-umi", type=int, default=3)
    ap.add_argument("--min-ratio", type=float, default=2.0)
    ap.add_argument("--min-cells-per-arm", type=int, default=10)
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()

    raw_dir = pathlib.Path(args.raw_dir)
    out_dir = pathlib.Path(args.out_dir)
    rows: list[dict[str, object]] = []

    if args.manifest_only:
        for lib, gsm_10x, gsm_pcr in LIBRARY_PAIRS:
            day = lib.split("_")[0]
            rows.append({
                "file": f"GSE250378_{lib}_<TARGET>.h5ad",
                "donor": f"{CELL_LINE}__{lib}",
                "treatment": "<TARGET>",
                "gsm": f"{gsm_10x};{gsm_pcr}",
                "control_treatment": "NTC",
                "cell_type": f"npc_cortical_{day}",
                "perturbation_type": "crispr_kd",
                "perturbation_raw": "",
                "format": "h5ad",
                "n_cells": "",
            })
        write_sample_sheet(pathlib.Path(args.sheet), rows)
        print(f"wrote manifest template ({len(rows)} library pairs) to {args.sheet}")
        return

    with tempfile.TemporaryDirectory(prefix="gse250378_conv_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        for lib, gsm_10x, gsm_pcr in LIBRARY_PAIRS:
            day = lib.split("_")[0]
            cell_type = f"npc_cortical_{day}"
            donor_key = f"{CELL_LINE}__{lib}"

            pcr_fp = _open_h5ad_maybe_gz(_find_lib_file(raw_dir, gsm_pcr, lib, "pcr"), tmp)
            pcr_X, pcr_bc, pcr_guides, pcr_slot = read_h5ad_raw_minimal(pcr_fp, prefer_barcode_col=True)
            if pcr_fp != _find_lib_file(raw_dir, gsm_pcr, lib, "pcr"):
                pcr_fp.unlink(missing_ok=True)
            assigned = assign_singlets(pcr_X, pcr_bc, pcr_guides, min_umi=args.min_umi, min_ratio=args.min_ratio)

            tx_fp = _open_h5ad_maybe_gz(_find_lib_file(raw_dir, gsm_10x, lib, "10X"), tmp)
            tx_X, tx_bc, tx_genes, tx_slot = read_h5ad_raw_minimal(tx_fp, prefer_barcode_col=True)

            # GSE250378 10X files have numeric IDs in var/gene_name.
            # Read Ensembl IDs from var/gene_id and map to symbols.
            import h5py
            with h5py.File(tx_fp, "r") as f:
                var_grp = f["var"]
                if "gene_id" in var_grp:
                    ensembl_ids = [x.decode() if isinstance(x, bytes) else str(x)
                                   for x in var_grp["gene_id"][:]]
                    tx_genes = _map_genes_to_symbols(ensembl_ids)
                elif "_index" in var_grp.attrs:
                    idx_key = var_grp.attrs["_index"]
                    if isinstance(idx_key, bytes):
                        idx_key = idx_key.decode()
                    if idx_key in var_grp:
                        ensembl_ids = [x.decode() if isinstance(x, bytes) else str(x)
                                       for x in var_grp[idx_key][:]]
                        tx_genes = _map_genes_to_symbols(ensembl_ids)

            if tx_fp != _find_lib_file(raw_dir, gsm_10x, lib, "10X"):
                tx_fp.unlink(missing_ok=True)
            if not check_integer_counts(tx_X):
                raise ValueError(
                    f"{lib} 10X slot {tx_slot} is not non-negative integer counts; "
                    "inspect raw/X vs layers/counts vs X before proceeding."
                )

            n_genes_cell = np.asarray((tx_X > 0).sum(axis=1)).ravel()
            tx_X, genes_u, n_dup = dedup_uppercase_genes(tx_X, tx_genes)

            buckets: dict[str, list[int]] = defaultdict(list)
            raw_guide_map: dict[str, list[str]] = defaultdict(list)
            for i, bc in enumerate(tx_bc):
                if n_genes_cell[i] < args.min_genes:
                    continue
                hit = assigned.get(normalize_barcode(bc))
                if hit is None:
                    continue
                target, raw_g, _ = hit
                buckets[target].append(i)
                raw_guide_map[target].append(raw_g)

            if "NTC" not in buckets or len(buckets["NTC"]) < args.min_cells_per_arm:
                print(f"WARN {lib}: insufficient NTC cells ({len(buckets.get('NTC', []))}), skipping library")
                continue

            kept_targets = 0
            for target in sorted(buckets):
                idx = np.array(buckets[target], dtype=np.int32)
                if idx.size < args.min_cells_per_arm:
                    continue
                sub_X = tx_X[idx].tocsr()
                sub_bc = [tx_bc[i] for i in idx]
                raw_unique = ";".join(sorted(set(raw_guide_map[target])))
                out_name = f"GSE250378_{lib}_{safe_name(target)}.h5ad"
                ptype = "control" if target == "NTC" else "crispr_kd"
                write_h5ad_minimal(
                    out_dir / out_name,
                    sub_X,
                    sub_bc,
                    genes_u,
                    obs_columns={
                        "donor": [donor_key] * idx.size,
                        "treatment": [target] * idx.size,
                        "control_treatment": ["NTC"] * idx.size,
                        "cell_type": [cell_type] * idx.size,
                        "perturbation_type": [ptype] * idx.size,
                        "guide_raw": raw_guide_map[target],
                    },
                    uns={
                        "accession": "GSE250378",
                        "library": lib,
                        "gsm_10x": f"GSM{gsm_10x}",
                        "gsm_pcr": f"GSM{gsm_pcr}",
                        "tx_slot": tx_slot,
                        "pcr_slot": pcr_slot,
                        "guide_rule": f"umi>={args.min_umi},top>={args.min_ratio}x_second",
                        "genes_dedup_dropped": str(n_dup),
                    },
                )
                rows.append({
                    "file": out_name,
                    "donor": donor_key,
                    "treatment": target,
                    "gsm": f"{gsm_10x};{gsm_pcr}",
                    "control_treatment": "NTC",
                    "cell_type": cell_type,
                    "perturbation_type": ptype,
                    "perturbation_raw": raw_unique,
                    "format": "h5ad",
                    "n_cells": int(idx.size),
                })
                kept_targets += 1
            print(f"{lib}: {len(assigned)} PCR singlets -> {kept_targets} arms (>= {args.min_cells_per_arm} cells), tx_slot={tx_slot}")

    write_sample_sheet(pathlib.Path(args.sheet), rows)
    print(f"wrote {len(rows)} rows to {args.sheet}")


if __name__ == "__main__":
    main()
