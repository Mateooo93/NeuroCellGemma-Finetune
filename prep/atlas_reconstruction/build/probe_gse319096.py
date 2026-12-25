"""Inventory probe for GSE319096 (10x MTX + guide-capture MTX per library).

Run after `tar -xf GSE319096_RAW.tar` into <source>/extracted/.
Writes prep/atlas_reconstruction/inventory_raw/gse319096_ndd_screen.json.
"""

from __future__ import annotations

import gzip
import re
import tarfile
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

from probe_common import RAW, describe_obs, dump, gene_id_kind, int_stats

SID = "gse319096_ndd_screen"
SRC = RAW / SID
EXT = SRC / "extracted"
SERIES = SRC / "GSE319096_series_matrix.txt.gz"


def read_mtx(path: Path) -> sp.csr_matrix:
    with gzip.open(path, "rb") as fh:
        m = scipy.io.mmread(fh)
    return sp.csr_matrix(m)  # genes x cells


def read_lines(path: Path) -> list[str]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        return [ln.rstrip("\n") for ln in fh]


def series_meta(path: Path) -> dict:
    """GSM -> {title, cell_line, cell_type, library} from the GEO series matrix."""
    if not path.exists():
        return {}
    lines = read_lines(path)
    keys, cols = [], {}
    for ln in lines:
        if not ln.startswith("!Sample_"):
            continue
        f = ln.split("\t")
        tag = f[0]
        vals = [v.strip('"') for v in f[1:]]
        if tag in ("!Sample_geo_accession", "!Sample_title", "!Sample_description",
                   "!Sample_characteristics_ch1"):
            keys.append(tag)
            cols.setdefault(tag, []).append(vals)
    n = len(cols.get("!Sample_geo_accession", [[]])[0])
    out = {}
    for i in range(n):
        gsm = cols["!Sample_geo_accession"][0][i]
        rec = {"title": cols["!Sample_title"][0][i]}
        for block in cols["!Sample_characteristics_ch1"]:
            k, _, v = block[i].partition(": ")
            rec[k.strip().lower().replace(" ", "_")] = v
        lib = cols["!Sample_description"][0][i]
        rec["description"] = lib
        out[gsm] = rec
    return out


def main() -> None:
    gex = sorted(EXT.glob("GSM*_MG*_barcodes.tsv.gz"))
    gex = [p for p in gex if "GDO" not in p.name]
    gdo = sorted(EXT.glob("GSM*_MG*_GDO_*.barcodes.txt.gz"))
    meta = series_meta(SERIES)

    samples = []
    for bc in gex:
        gsm = bc.name.split("_")[0]
        prefix = str(bc)[: -len("_barcodes.tsv.gz")]
        barcodes = read_lines(bc)
        feats = read_lines(Path(prefix + "_features.tsv.gz"))
        mat = read_mtx(Path(prefix + "_matrix.mtx.gz"))
        per_cell = np.asarray(mat.sum(axis=0)).ravel()
        m = meta.get(gsm, {})
        samples.append({
            "gsm": gsm,
            "library": m.get("description", ""),
            "title": m.get("title", ""),
            "cell_line": m.get("cell_line", ""),
            "cell_type": m.get("cell_type", ""),
            "n_cells": int(mat.shape[1]),
            "n_genes": int(mat.shape[0]),
            "nnz": int(mat.nnz),
            "counts_per_cell_min": float(per_cell.min()),
            "counts_per_cell_median": float(np.median(per_cell)),
            "counts_per_cell_max": float(per_cell.max()),
            "barcodes_unique": len(set(barcodes)) == len(barcodes),
            "n_features_lines": len(feats),
        })
    assert samples, f"no GEX samples under {EXT}"

    # Detailed probe on the first GEX library.
    first = gex[0]
    prefix = str(first)[: -len("_barcodes.tsv.gz")]
    barcodes = read_lines(first)
    feats = read_lines(Path(prefix + "_features.tsv.gz"))
    mat = read_mtx(Path(prefix + "_matrix.mtx.gz"))
    feat_cols = [f.split("\t") for f in feats]
    ensembl = [c[0] for c in feat_cols]
    symbols = [c[1] if len(c) > 1 else c[0] for c in feat_cols]
    ftypes = [c[2] if len(c) > 2 else "" for c in feat_cols]

    gex_block = {
        "library": first.name,
        "shape_genes_x_cells": [int(mat.shape[0]), int(mat.shape[1])],
        "n_barcodes": len(barcodes),
        "matrix_values": int_stats(mat.data, "mtx data (nonzeros)"),
        "row_sums_nonzero": bool((np.asarray(mat.sum(axis=1)) > 0).all()),
        "identifier_ensembl": gene_id_kind(ensembl),
        "identifier_symbol": gene_id_kind(symbols),
        "feature_types": {k: int(v) for k, v in zip(*np.unique(ftypes, return_counts=True))},
        "gene_symbols_unique": len(set(symbols)),
        "barcode_example": barcodes[:3],
    }

    # Guide-capture library matched to that GEX library.
    gsm = first.name.split("_")[0]
    mg = re.search(r"_(MG\d+)_", first.name).group(1)
    gdo_prefix = EXT / f"{gsm}_{mg}_GDO_cells_x_features"
    gdo_block = None
    if Path(str(gdo_prefix) + ".barcodes.txt.gz").exists():
        gbc = read_lines(Path(str(gdo_prefix) + ".barcodes.txt.gz"))
        ggenes = read_lines(Path(str(gdo_prefix) + ".genes.txt.gz"))
        gmat = read_mtx(Path(str(gdo_prefix) + ".mtx.gz")).tocsr()  # guides x cells
        guide_per_cell = np.asarray((gmat > 0).sum(axis=0)).ravel()
        umi_per_cell = np.asarray(gmat.sum(axis=0)).ravel()
        inter = len(set(gbc) & set(barcodes))
        # guides are rows; find top guides by cell support
        support = np.asarray((gmat > 0).sum(axis=1)).ravel()
        order = np.argsort(-support)[:15]
        gdo_block = {
            "library": str(gdo_prefix.name),
            "shape_guides_x_cells": [int(gmat.shape[0]), int(gmat.shape[1])],
            "n_guide_ids": len(ggenes),
            "guide_ids_example": ggenes[:12],
            "barcodes": len(gbc),
            "barcodes_shared_with_gex": inter,
            "frac_gex_barcodes_with_guide_row": inter / max(len(barcodes), 1),
            "matrix_values": int_stats(gmat.data, "guide mtx data"),
            "cells_with_any_guide": int(np.count_nonzero(umi_per_cell)),
            "median_guides_detected_per_guided_cell": float(
                np.median(guide_per_cell[guide_per_cell > 0])) if np.any(guide_per_cell > 0) else 0.0,
            "top_guides_by_cell_support": [[ggenes[i], int(support[i])] for i in order],
        }

    all_counts = [s["nnz"] for s in samples]
    payload = {
        "source_id": SID,
        "accession": "GSE319096",
        "objects_inspected": [str(first.relative_to(SRC)), str(gdo_prefix.name) + ".*"],
        "n_libraries_gex": len(samples),
        "n_libraries_guide": len(gdo),
        "n_cells": gex_block["n_barcodes"],
        "n_cells_total_all_libraries": int(sum(s["n_cells"] for s in samples)),
        "n_genes": samples[0]["n_genes"],
        "gene_identifiers": {
            "features_columns": "Ensembl ID, gene symbol, feature type",
            "ensembl": gex_block["identifier_ensembl"],
            "symbol": gex_block["identifier_symbol"],
            "feature_type_counts": gex_block["feature_types"],
            "symbols_unique": gex_block["gene_symbols_unique"],
        },
        "counts_location": "per-library matrix.mtx.gz (10x sparse, genes x cells), transposed to cells x genes",
        "counts_evidence": [gex_block["matrix_values"]],
        "counts_per_library_nnz": all_counts,
        "obs_stats": None,
        "obs_note": "none: MTX + barcodes only; metadata comes from GEO sample records and the guide-capture library",
        "row_sums": {"all_genes_nonzero_in_first_library": gex_block["row_sums_nonzero"]},
        "obs_columns": "none: MTX + barcodes only; metadata comes from GEO sample records and the guide-capture library",
        "samples": samples,
        "guide_capture_library": gdo_block,
        "control_labels": {
            "explicit_in_object": False,
            "where": "guide-capture genes.txt contains scrambled/control guide ids; per-cell assignment requires barcode join",
            "guide_ids_example": (gdo_block or {}).get("guide_ids_example", []),
        },
        "notes": [
            "GEX and GDO are separate libraries from the same 10x run; guide identity must be joined on barcode.",
            "No obs table ships with the matrices; cell type comes from the GEO sample title.",
            "MTX row order is genes; var names must come from features.tsv.gz (Ensembl + symbol).",
        ],
        "first_library": gex_block,
    }
    dump(SID, payload)


if __name__ == "__main__":
    main()
