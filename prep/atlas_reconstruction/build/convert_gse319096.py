"""Convert GSE319096 (29-gene NDD CRISPR-KO library, 23 profiled) to sample sheet + per-condition h5ad.

Live GEO structure verified via `filelist.txt`, `series_matrix.txt.gz`,
`GSE319096_feature_README.txt`, and live GDO `genes.txt.gz` (`MG1`, `MG10`) on 2026-12-24:
  - 16 GEX libraries (`GSM9510606..621`, `MG1..12` and `MG28..31`, 10x MTX triplets)
  - 16 GDO libraries (`GSM9510622..637`, `MG1..12` and `MG28..31`, kallisto-kite MTX:
      `GSM*_MG*_GDO_cells_x_features.{barcodes.txt,genes.txt,mtx}.gz`)
  - CRITICAL BUGS FIXED relative to existing `build_gse319096.py`:
      1. Live GDO `genes.txt.gz` uses `<GENE>_GRNA<n>` (e.g. `CHD8_GRNA1`, NOT `CHD8_1`)!
         The old regex `re.sub(r"_\\d+$", "", g)` failed to strip `_GRNA<n>`.
      2. Live GDO `genes.txt.gz` uses `SUV420H1_GRNA{1..4}`, whereas `feature_README.txt`
         uses `KMT5B_{1..4}` (`KMT5B (SUV420H1)`). We canonicalize `SUV420H1` -> `KMT5B`.
      3. Live GDO `genes.txt.gz` names the control `negCONTROL_GRNA1` (NOT `Scrambled`!).
         We map `negCONTROL*` / `scrambl*` / `non*` / `ntc*` -> `NTC`.
      4. `MG1..8` and `MG28..31` are cell line `3182`; `MG9..12` (iGABAs_D36) are cell line `553`.
      5. `library` axis in `GDO_cells_x_features.mtx.gz` is transposed in some kallisto-kite
         versions (cells x guides vs guides x cells); we auto-orient by matching `len(genes)`
         and `len(barcodes)` explicitly instead of assuming!

Usage:
    python convert_gse319096.py --raw-dir data/raw/atlas_reconstruction/extracted_GSE319096 \
        --out-dir data/processed/GSE319096 --sheet prep/samples/GSE319096.csv

    python convert_gse319096.py --manifest-only --sheet prep/samples/GSE319096.csv
"""

from __future__ import annotations

import argparse
import gzip
import pathlib
import re
from collections import defaultdict

import numpy as np
import scipy.io
import scipy.sparse as sp

from sample_sheet_utils import (
    canonical_gene,
    check_integer_counts,
    dedup_uppercase_genes,
    normalize_barcode,
    read_10x_mtx,
    read_lines,
    safe_name,
    write_h5ad_minimal,
    write_sample_sheet,
)

# Exact verified mapping from GSE319096_series_matrix.txt.gz
SAMPLES = [
    ("MG1", "9510606", "9510622", "3182", "NPC", "R1"),
    ("MG2", "9510607", "9510623", "3182", "NPC", "R2"),
    ("MG3", "9510608", "9510624", "3182", "NPC", "R3"),
    ("MG4", "9510609", "9510625", "3182", "NPC", "R4"),
    ("MG5", "9510610", "9510626", "3182", "iGLUTs_D7", "R1"),
    ("MG6", "9510611", "9510627", "3182", "iGLUTs_D7", "R2"),
    ("MG7", "9510612", "9510628", "3182", "iGLUTs_D7", "R3"),
    ("MG8", "9510613", "9510629", "3182", "iGLUTs_D7", "R4"),
    ("MG9", "9510614", "9510630", "553", "iGABAs_D36", "R1"),
    ("MG10", "9510615", "9510631", "553", "iGABAs_D36", "R2"),
    ("MG11", "9510616", "9510632", "553", "iGABAs_D36", "R3"),
    ("MG12", "9510617", "9510633", "553", "iGABAs_D36", "R4"),
    ("MG28", "9510618", "9510634", "3182", "iGLUTs_D21", "R1"),
    ("MG29", "9510619", "9510635", "3182", "iGLUTs_D21", "R2"),
    ("MG30", "9510620", "9510636", "3182", "iGLUTs_D21", "R3"),
    ("MG31", "9510621", "9510637", "3182", "iGLUTs_D21", "R4"),
]


def parse_guide_target(guide_id: str) -> str:
    """Map `<GENE>_GRNA<n>` or `<GENE>_<n>` to canonical HGNC symbol, or `NTC`."""
    g = guide_id.strip()
    gl = g.lower()
    if any(tok in gl for tok in ("negcontrol", "scrambl", "non-target", "nontarget", "ntc")):
        return "NTC"
    base = re.sub(r"_(?:GRNA|gRNA|sgRNA|g)?\d+$", "", g, flags=re.IGNORECASE)
    return canonical_gene(base)


def read_gdo_matrix(prefix: pathlib.Path) -> tuple[sp.csr_matrix, list[str], list[str]]:
    """Load kallisto-kite GDO matrix oriented strictly as (cells x guides)."""
    barcodes = read_lines(pathlib.Path(f"{prefix}.barcodes.txt.gz"))
    guides = read_lines(pathlib.Path(f"{prefix}.genes.txt.gz"))
    with gzip.open(f"{prefix}.mtx.gz", "rb") as fh:
        mat = scipy.io.mmread(fh)
    mat = sp.csr_matrix(mat)
    if mat.shape == (len(barcodes), len(guides)):
        return mat, barcodes, guides
    if mat.shape == (len(guides), len(barcodes)):
        return mat.T.tocsr(), barcodes, guides
    raise ValueError(
        f"GDO shape {mat.shape} matches neither ({len(barcodes)}, {len(guides)}) "
        f"nor ({len(guides)}, {len(barcodes)}) for {prefix}"
    )


def assign_gdo_singlets(
    gdo_X: sp.csr_matrix,
    gdo_barcodes: list[str],
    guides: list[str],
    min_umi: int = 5,
    min_ratio: float = 2.0,
) -> dict[str, tuple[str, str, int]]:
    indptr, indices, data = gdo_X.indptr, gdo_X.indices, gdo_X.data
    out: dict[str, tuple[str, str, int]] = {}
    for i, bc in enumerate(gdo_barcodes):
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
            raw_g = guides[top_j].strip()
            out[normalize_barcode(bc)] = (parse_guide_target(raw_g), raw_g, int(round(top_v)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw/atlas_reconstruction/extracted_GSE319096")
    ap.add_argument("--out-dir", default="data/processed/GSE319096")
    ap.add_argument("--sheet", default="prep/samples/GSE319096.csv")
    ap.add_argument("--min-genes", type=int, default=500)
    ap.add_argument("--min-umi", type=int, default=5)
    ap.add_argument("--min-ratio", type=float, default=2.0)
    ap.add_argument("--min-cells-per-arm", type=int, default=10)
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()

    raw_dir = pathlib.Path(args.raw_dir)
    out_dir = pathlib.Path(args.out_dir)
    rows: list[dict[str, object]] = []

    if args.manifest_only:
        for mg, gsm_gex, gsm_gdo, line, ctype, rep in SAMPLES:
            rows.append({
                "file": f"GSE319096_{mg}_{ctype}_<TARGET>.h5ad",
                "donor": f"{line}__{mg}_{rep}",
                "treatment": "<TARGET>",
                "gsm": f"{gsm_gex};{gsm_gdo}",
                "control_treatment": "NTC",
                "cell_type": ctype,
                "perturbation_type": "crispr_ko",
                "perturbation_raw": "",
                "format": "h5ad",
                "n_cells": "",
            })
        write_sample_sheet(pathlib.Path(args.sheet), rows)
        print(f"wrote manifest template ({len(rows)} library pairs) to {args.sheet}")
        return

    for mg, gsm_gex, gsm_gdo, line, ctype, rep in SAMPLES:
        gex_prefix = raw_dir / f"GSM{gsm_gex}_{mg}"
        X, barcodes, symbols = read_10x_mtx(
            pathlib.Path(f"{gex_prefix}_barcodes.tsv.gz"),
            pathlib.Path(f"{gex_prefix}_features.tsv.gz"),
            pathlib.Path(f"{gex_prefix}_matrix.mtx.gz"),
            gex_only=True,
        )
        if not check_integer_counts(X):
            raise ValueError(f"non-integer counts in {gex_prefix}_matrix.mtx.gz")

        gdo_prefix = raw_dir / f"GSM{gsm_gdo}_{mg}_GDO_cells_x_features"
        gdo_X, gdo_bc, gdo_guides = read_gdo_matrix(gdo_prefix)
        assigned = assign_gdo_singlets(gdo_X, gdo_bc, gdo_guides, min_umi=args.min_umi, min_ratio=args.min_ratio)

        n_genes_cell = np.asarray((X > 0).sum(axis=1)).ravel()
        X, genes_u, n_dup = dedup_uppercase_genes(X, symbols)

        buckets: dict[str, list[int]] = defaultdict(list)
        raw_guide_map: dict[str, list[str]] = defaultdict(list)
        for i, bc in enumerate(barcodes):
            if n_genes_cell[i] < args.min_genes:
                continue
            hit = assigned.get(normalize_barcode(bc))
            if hit is None:
                continue
            target, raw_g, _ = hit
            buckets[target].append(i)
            raw_guide_map[target].append(raw_g)

        if "NTC" not in buckets or len(buckets["NTC"]) < args.min_cells_per_arm:
            print(f"WARN {mg}: insufficient NTC cells ({len(buckets.get('NTC', []))}), skipping")
            continue

        donor_key = f"{line}__{mg}_{rep}"
        kept_targets = 0
        for target in sorted(buckets):
            idx = np.array(buckets[target], dtype=np.int32)
            if idx.size < args.min_cells_per_arm:
                continue
            sub_X = X[idx].tocsr()
            sub_bc = [barcodes[i] for i in idx]
            raw_unique = ";".join(sorted(set(raw_guide_map[target])))
            out_name = f"GSE319096_{mg}_{safe_name(ctype)}_{safe_name(target)}.h5ad"
            ptype = "control" if target == "NTC" else "crispr_ko"
            write_h5ad_minimal(
                out_dir / out_name,
                sub_X,
                sub_bc,
                genes_u,
                obs_columns={
                    "donor": [donor_key] * idx.size,
                    "cell_line": [line] * idx.size,
                    "replicate": [rep] * idx.size,
                    "treatment": [target] * idx.size,
                    "control_treatment": ["NTC"] * idx.size,
                    "cell_type": [ctype] * idx.size,
                    "perturbation_type": [ptype] * idx.size,
                    "guide_raw": raw_guide_map[target],
                },
                uns={
                    "accession": "GSE319096",
                    "library": mg,
                    "gsm_gex": f"GSM{gsm_gex}",
                    "gsm_gdo": f"GSM{gsm_gdo}",
                    "guide_rule": f"umi>={args.min_umi},top>={args.min_ratio}x_second",
                    "genes_dedup_dropped": str(n_dup),
                },
            )
            rows.append({
                "file": out_name,
                "donor": donor_key,
                "treatment": target,
                "gsm": f"{gsm_gex};{gsm_gdo}",
                "control_treatment": "NTC",
                "cell_type": ctype,
                "perturbation_type": ptype,
                "perturbation_raw": raw_unique,
                "format": "h5ad",
                "n_cells": int(idx.size),
            })
            kept_targets += 1
        print(f"{mg} ({ctype}, line {line}): {len(assigned)} GDO singlets -> {kept_targets} arms")

    write_sample_sheet(pathlib.Path(args.sheet), rows)
    print(f"wrote {len(rows)} rows to {args.sheet}")


if __name__ == "__main__":
    main()
