"""Shared I/O and sample-sheet helpers for dataset converters.

Supports reading 10x MTX triplets, reading AnnData `.h5ad` via `h5py` (without
loading full matrices unnecessarily or requiring heavy `scanpy`/`anndata` deps),
writing AnnData-0.1.0-compliant CSR raw-count `.h5ad` files, and emitting
`prep/samples/<dataset>.csv` sheets compatible with `prep/build_examples.py`.

Base sample-sheet columns (matches `prep/samples/GSE311173.csv`):
    file,donor,treatment,gsm

Extended columns appended by these converters so multi-condition / non-cytokine
datasets remain self-describing without breaking readers that ignore extras:
    control_treatment,cell_type,perturbation_type,perturbation_raw,format,n_cells
"""

from __future__ import annotations

import csv
import gzip
import pathlib
import re
from typing import Iterable

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp

SHEET_COLUMNS = [
    "file",
    "donor",
    "treatment",
    "gsm",
    "control_treatment",
    "cell_type",
    "perturbation_type",
    "perturbation_raw",
    "format",
    "n_cells",
]

# Verified HGNC alias normalizations seen in the live GEO guide matrices.
GENE_ALIASES = {
    "SUV420H1": "KMT5B",
}


def canonical_gene(symbol: str) -> str:
    s = str(symbol).strip().upper()
    return GENE_ALIASES.get(s, s)


def normalize_barcode(bc: str) -> str:
    """Strip common 10x lane suffixes (-1, .1) for cross-library joins."""
    return re.sub(r"[-.]\d+$", "", str(bc).strip())


def read_lines(path: pathlib.Path) -> list[str]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        return [ln.rstrip("\r\n") for ln in fh]


def read_10x_mtx(
    barcodes_path: pathlib.Path,
    features_path: pathlib.Path,
    matrix_path: pathlib.Path,
    gex_only: bool = True,
    keep_feature_prefix_exclude: tuple[str, ...] = ("DEPRECATED_",),
) -> tuple[sp.csr_matrix, list[str], list[str]]:
    """Read a 10x MTX triplet into (cells x genes CSR int32, barcodes, gene_symbols)."""
    barcodes = read_lines(barcodes_path)
    feat_rows = [ln.split("\t") for ln in read_lines(features_path)]
    ensembl = [r[0] for r in feat_rows]
    symbols = [r[1] if len(r) > 1 else r[0] for r in feat_rows]
    ftypes = [r[2] if len(r) > 2 else "Gene Expression" for r in feat_rows]

    with gzip.open(matrix_path, "rb") if str(matrix_path).endswith(".gz") else open(matrix_path, "rb") as fh:
        mat = scipy.io.mmread(fh)
    # 10x matrix.mtx is (genes x cells); convert to (cells x genes) CSR.
    csr = sp.csc_matrix(mat).T.tocsr()

    if csr.shape[0] != len(barcodes):
        raise ValueError(f"barcode count {len(barcodes)} != matrix cols {csr.shape[0]} in {matrix_path}")
    if csr.shape[1] != len(symbols):
        raise ValueError(f"feature count {len(symbols)} != matrix rows {csr.shape[1]} in {matrix_path}")

    keep = np.ones(len(symbols), dtype=bool)
    if gex_only:
        keep &= np.array([t == "Gene Expression" for t in ftypes], dtype=bool)
    if keep_feature_prefix_exclude:
        keep &= np.array(
            [
                not any(e.startswith(p) or s.startswith(p) for p in keep_feature_prefix_exclude)
                for e, s in zip(ensembl, symbols)
            ],
            dtype=bool,
        )

    csr = csr[:, keep].tocsr()
    kept_symbols = [s for s, k in zip(symbols, keep) if k]
    return csr, barcodes, kept_symbols


def dedup_uppercase_genes(X: sp.csr_matrix, genes: list[str]) -> tuple[sp.csr_matrix, list[str], int]:
    """Uppercase gene symbols; for duplicates keep the column with highest total UMI."""
    ups = [str(g).strip().upper() for g in genes]
    if len(set(ups)) == len(ups) and all(ups):
        return X, ups, 0
    totals = np.asarray(X.sum(axis=0)).ravel()
    best: dict[str, int] = {}
    for i, s in enumerate(ups):
        if not s:
            continue
        prev = best.get(s)
        if prev is None or totals[i] > totals[prev]:
            best[s] = i
    cols = sorted(best.values())
    return X[:, cols].tocsr(), [ups[i] for i in cols], len(ups) - len(cols)


def check_integer_counts(X: sp.spmatrix, sample_n: int = 200_000) -> bool:
    d = X.data
    if d.size == 0:
        return False
    if np.issubdtype(d.dtype, np.integer):
        return bool((d >= 0).all())
    probe = d[:sample_n]
    return bool(np.all(np.isfinite(probe)) and (probe >= 0).all() and np.all(probe == np.round(probe)))


def write_h5ad_minimal(
    path: pathlib.Path,
    X: sp.csr_matrix,
    obs_names: Iterable[str],
    var_names: Iterable[str],
    obs_columns: dict[str, list[str]] | None = None,
    uns: dict[str, str] | None = None,
) -> None:
    """Write a scanpy/anndata-compatible CSR raw-count .h5ad using h5py only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    X = sp.csr_matrix(X, dtype=np.int32)
    X.sort_indices()
    obs_list = [str(x) for x in obs_names]
    var_list = [str(x) for x in var_names]
    assert X.shape == (len(obs_list), len(var_list)), f"shape mismatch {X.shape} vs ({len(obs_list)}, {len(var_list)})"

    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"

        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["encoding-version"] = "0.1.0"
        xg.attrs["shape"] = np.array(X.shape, dtype=np.int64)
        xg.create_dataset("data", data=X.data.astype(np.int32), compression="gzip", compression_opts=4)
        xg.create_dataset("indices", data=X.indices.astype(np.int32), compression="gzip", compression_opts=4)
        xg.create_dataset("indptr", data=X.indptr.astype(np.int64), compression="gzip", compression_opts=4)

        obs_cols = obs_columns or {}
        og = f.create_group("obs")
        og.attrs["encoding-type"] = "dataframe"
        og.attrs["encoding-version"] = "0.2.0"
        og.attrs["_index"] = "_index"
        og.attrs["column-order"] = np.array(list(obs_cols.keys()), dtype=str_dt)
        idx_ds = og.create_dataset("_index", data=np.array(obs_list, dtype=str_dt))
        idx_ds.attrs["encoding-type"] = "string-array"
        idx_ds.attrs["encoding-version"] = "0.2.0"
        for col, vals in obs_cols.items():
            ds = og.create_dataset(col, data=np.array([str(v) for v in vals], dtype=str_dt))
            ds.attrs["encoding-type"] = "string-array"
            ds.attrs["encoding-version"] = "0.2.0"

        vg = f.create_group("var")
        vg.attrs["encoding-type"] = "dataframe"
        vg.attrs["encoding-version"] = "0.2.0"
        vg.attrs["_index"] = "_index"
        vg.attrs["column-order"] = np.array([], dtype=str_dt)
        vds = vg.create_dataset("_index", data=np.array(var_list, dtype=str_dt))
        vds.attrs["encoding-type"] = "string-array"
        vds.attrs["encoding-version"] = "0.2.0"

        ug = f.create_group("uns")
        ug.attrs["encoding-type"] = "dict"
        ug.attrs["encoding-version"] = "0.1.0"
        for k, v in (uns or {}).items():
            ug.attrs[k] = str(v)


def _decode_str_array(ds) -> list[str]:
    vals = ds[:]
    return [v.decode("utf-8", errors="replace") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in vals]


def _read_h5_matrix(node) -> sp.csr_matrix:
    if isinstance(node, h5py.Group):
        enc = node.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode()
        shape = tuple(int(x) for x in node.attrs["shape"])
        data = node["data"][:]
        indices = node["indices"][:]
        indptr = node["indptr"][:]
        if "csc" in enc:
            return sp.csc_matrix((data, indices, indptr), shape=shape).tocsr()
        return sp.csr_matrix((data, indices, indptr), shape=shape)
    return sp.csr_matrix(node[:])


def read_h5ad_raw_minimal(
    path: pathlib.Path,
    prefer_barcode_col: bool = True,
) -> tuple[sp.csr_matrix, list[str], list[str], str]:
    """Read raw matrix, cell barcodes, gene names, and chosen source slot from .h5ad."""
    with h5py.File(path, "r") as f:
        # Choose raw counts slot: prefer layers/counts, then raw/X, then X.
        if "layers" in f and "counts" in f["layers"]:
            X = _read_h5_matrix(f["layers"]["counts"])
            var_grp = f["var"]
            slot = "layers/counts"
        elif "raw" in f and isinstance(f["raw"], h5py.Group) and "X" in f["raw"]:
            X = _read_h5_matrix(f["raw"]["X"])
            var_grp = f["raw"]["var"]
            slot = "raw/X"
        else:
            X = _read_h5_matrix(f["X"])
            var_grp = f["var"]
            slot = "X"

        obs_grp = f["obs"]
        if prefer_barcode_col and "barcode" in obs_grp and isinstance(obs_grp["barcode"], h5py.Dataset):
            barcodes = _decode_str_array(obs_grp["barcode"])
        else:
            idx_key = obs_grp.attrs.get("_index", "_index")
            if isinstance(idx_key, bytes):
                idx_key = idx_key.decode()
            barcodes = _decode_str_array(obs_grp[idx_key])

        # Prefer human gene symbol columns over Ensembl IDs if present.
        var_names = None
        for cand in ("gene_symbol", "gene_symbols", "gene_name", "feature_name", "gene_id"):
            if cand in var_grp and isinstance(var_grp[cand], h5py.Dataset):
                vals = _decode_str_array(var_grp[cand])
                if vals and not vals[0].startswith("ENSG"):
                    var_names = vals
                    break
        if var_names is None:
            vidx = var_grp.attrs.get("_index", "_index")
            if isinstance(vidx, bytes):
                vidx = vidx.decode()
            var_names = _decode_str_array(var_grp[vidx])
            if var_names and var_names[0].startswith("ENSG"):
                for cand in ("gene_name", "gene_symbol", "feature_name", "gene_symbols"):
                    if cand in var_grp and isinstance(var_grp[cand], h5py.Dataset):
                        var_names = _decode_str_array(var_grp[cand])
                        break

    return X, barcodes, var_names, slot


def write_sample_sheet(out_csv: pathlib.Path, rows: list[dict[str, object]]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in SHEET_COLUMNS})


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s).strip())
