"""Inventory probe for GSE250378, reading h5ad members straight out of the RAW.tar.

The 10X libraries hold transcripts; the *_pcr* libraries hold CROP sgRNA counts.
Both are probed so the guide-assignment route is documented.
"""

from __future__ import annotations

import shutil
import tarfile
import tempfile
from pathlib import Path

import anndata as ad

from probe_common import RAW, describe_obs, dump, gene_id_kind, int_stats

SID = "gse250378_asd_crispri"
SRC = RAW / SID
TAR = SRC / "GSE250378_RAW.tar"


def _load(member: str, workdir: Path) -> ad.AnnData:
    import gzip
    with tarfile.open(TAR) as tf:
        m = tf.getmember(member)
        raw = workdir / m.name
        with tf.extractfile(m) as fi, open(raw, "wb") as fo:
            shutil.copyfileobj(fi, fo, 32 * 1024 * 1024)
    out = workdir / raw.name[:-3] if raw.name.endswith(".gz") else raw
    if out != raw:
        with gzip.open(raw, "rb") as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo, 32 * 1024 * 1024)
        raw.unlink()
    return ad.read_h5ad(out)


def summarise(a: ad.AnnData, label: str) -> dict:
    obs = a.obs if a.n_obs <= 200_000 else a.obs[:200_000]
    block = a.X[: min(3000, a.n_obs)]
    data = block.data if hasattr(block, "data") else block
    return {
        "member": label,
        "n_cells": int(a.n_obs),
        "n_genes": int(a.n_vars),
        "obs_columns": list(a.obs.columns),
        "obs_stats": describe_obs(obs),
        "var_columns": list(a.var.columns),
        "var_names": gene_id_kind(a.var_names),
        "uns": list(a.uns.keys()),
        "layers": list(a.layers.keys()),
        "X": int_stats(data, "X"),
    }


def main() -> None:
    with tarfile.open(TAR) as tf:
        names = [m.name for m in tf.getmembers() if m.isfile()]
    tenx = sorted(n for n in names if n.endswith("10X.h5ad.gz"))
    pcr = sorted(n for n in names if n.endswith("pcr.h5ad.gz"))
    assert tenx and pcr, names

    tmp = Path(tempfile.mkdtemp(prefix="gse250378_"))
    try:
        a = _load(tenx[0], tmp)
        first = summarise(a, tenx[0])
        # Cell-level guide columns, if the processed object already carries them.
        guide_hits = [c for c in a.obs.columns
                      if any(k in c.lower() for k in ("guide", "grna", "sgrna", "target", "perturb"))]
        a.file.close()

        g = _load(pcr[0], tmp)
        gfirst = summarise(g, pcr[0])
        g.file.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    payload = {
        "source_id": SID,
        "accession": "GSE250378",
        "tar_members": len(names),
        "tenx_members": tenx,
        "pcr_members": pcr,
        "first_10x": first,
        "first_pcr": gfirst,
        "guide_columns_in_10x_obs": guide_hits,
        "n_cells": first["n_cells"],
        "n_genes": first["n_genes"],
        "gene_identifiers": {"var_names": first["var_names"],
                             "var_columns": first["var_columns"]},
        "counts_location": "X of the per-library 10X h5ad",
        "counts_evidence": [first["X"]],
        "obs_stats": first["obs_stats"],
        "obs_columns": first["obs_columns"],
        "controls": {
            "explicit_in_10x_object": bool(guide_hits),
            "guide_columns": guide_hits,
            "note": "guide identity lives in the *_pcr* h5ad libraries unless obs already carries it",
        },
        "notes": [
            "One 10X library per differentiation day (D0/D2/D4) and replicate; guide library is a separate h5ad.",
            "The GEO DE table is truncated at 23 of 87 targets (gzip -t fails on the served file).",
        ],
    }
    dump(SID, payload)


if __name__ == "__main__":
    main()
