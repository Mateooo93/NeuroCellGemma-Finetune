"""Inventory probe for an .h5ad object (direct file or member of a GEO RAW.tar).

Usage:
  python probe_h5ad.py --source gse250378_asd_crispri --tar GSE250378_RAW.tar --member GSM7978114_D0_Lib1_10X.h5ad.gz
  python probe_h5ad.py --source X --path file.h5ad
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np

from probe_common import RAW, describe_obs, dump, gene_id_kind, int_stats

SAMPLE_ROWS = 3000


def materialise(path: Path | None, tar: Path | None, member: str | None, workdir: Path) -> Path:
    if path is not None:
        if str(path).endswith(".gz"):
            out = workdir / path.name[:-3]
            with gzip.open(path, "rb") as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo, 32 * 1024 * 1024)
            return out
        return path
    assert tar and member
    with tarfile.open(tar) as tf:
        m = tf.getmember(member)
        raw = workdir / member
        with tf.extractfile(m) as fi, open(raw, "wb") as fo:
            shutil.copyfileobj(fi, fo, 32 * 1024 * 1024)
    if str(raw).endswith(".gz"):
        out = workdir / raw.name[:-3]
        with gzip.open(raw, "rb") as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo, 32 * 1024 * 1024)
        raw.unlink()
        return out
    return raw


def matrix_stats(a: ad.AnnData, key: str) -> dict:
    """Integer evidence for X or a layer, on the first SAMPLE_ROWS cells."""
    n = min(SAMPLE_ROWS, a.n_obs)
    try:
        block = a.X[:n] if key == "X" else a.layers[key][:n]
    except Exception as e:  # pragma: no cover - depends on object
        return {"slot": key, "error": repr(e)}
    data = block.data if hasattr(block, "data") else np.asarray(block).ravel()
    st = int_stats(data, key)
    st["dtype"] = str(getattr(block, "dtype", ""))
    st["sparse"] = bool(hasattr(block, "data"))
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--path")
    ap.add_argument("--tar")
    ap.add_argument("--member")
    ap.add_argument("--member-list", action="store_true", help="only list tar members")
    args = ap.parse_args()

    src = RAW / args.source
    if args.member_list:
        with tarfile.open(src / args.tar) as tf:
            for m in tf.getmembers():
                print(m.name, m.size)
        return

    tmp = Path(tempfile.mkdtemp(prefix="probe_h5ad_"))
    try:
        fp = materialise(Path(args.path) if args.path else None,
                         src / args.tar if args.tar else None, args.member, tmp)
        size = fp.stat().st_size
        a = ad.read_h5ad(fp, backed="r")
        obs = a.obs if a.n_obs <= 200_000 else a.obs[:200_000]
        payload = {
            "source_id": args.source,
            "object": args.member or str(args.path),
            "file_bytes": size,
            "n_cells": int(a.n_obs),
            "n_genes": int(a.n_vars),
            "X_shape": list(a.shape),
            "X_dtype": str(a.X.dtype) if hasattr(a.X, "dtype") else "unknown",
            "layers": list(a.layers.keys()),
            "obsm": list(a.obsm.keys()),
            "uns": list(a.uns.keys()),
            "raw": None if a.raw is None else {"n_vars": int(a.raw.n_vars),
                                               "var_columns": list(a.raw.var.columns)},
            "var_columns": list(a.var.columns),
            "var_names": gene_id_kind(a.var_names),
            "var_examples": a.var.head(3).to_dict(orient="list"),
            "obs_columns": list(a.obs.columns),
            "obs_stats": describe_obs(obs),
            "matrix": {"X": matrix_stats(a, "X")},
        }
        for k in [x for x in a.layers.keys() if x is not None]:
            payload["matrix"][f"layer:{k}"] = matrix_stats(a, k)
        if a.raw is not None:
            payload["matrix"]["raw.X"] = int_stats(
                np.asarray(a.raw.X[: min(SAMPLE_ROWS, a.n_obs)].todense()
                           if hasattr(a.raw.X, "todense") else a.raw.X[: min(SAMPLE_ROWS, a.n_obs)]).ravel(),
                "raw.X")
        dump(args.source, payload)
        a.file.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
