"""Shared helpers for the per-source inventory probes.

Every probe answers the same questions so the four sources are comparable:
how many cells/genes, what identifiers, which slot holds counts and whether
those values are integers, which obs columns carry sample / donor / cell type /
perturbation, and whether controls are labelled explicitly.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw" / "atlas_reconstruction"
INVENTORY_RAW = REPO / "prep" / "atlas_reconstruction" / "inventory_raw"

CANDIDATE = (
    "sample donor batch celltype cell_type cell cluster guide grna sg rna "
    "perturb target condition treatment control library day timepoint "
    "replicate orig ident genotype line"
)


def int_stats(values, name: str = "X") -> dict:
    """Summarise a 1-D array of matrix values for the integer-counts claim."""
    v = np.asarray(values)
    if v.size == 0:
        return {"slot": name, "n_values": 0, "note": "empty"}
    v = v.astype(np.float64, copy=False)
    frac = np.abs(v - np.round(v))
    out = {
        "slot": name,
        "n_values_checked": int(v.size),
        "min": float(v.min()),
        "max": float(v.max()),
        "all_integer": bool(np.all(frac == 0)),
        "n_non_integer": int(np.count_nonzero(frac > 0)),
        "negative": bool((v < 0).any()),
        "n_zeros": int(np.count_nonzero(v == 0)),
    }
    return out


def value_counts(series, top: int = 25) -> dict:
    s = series.astype(str)
    vc = s.value_counts(dropna=False)
    return {
        "n_unique": int(vc.size),
        "top": [[str(k), int(v)] for k, v in vc.head(top).items()],
    }


def is_candidate(col: str) -> bool:
    c = col.lower()
    return any(k in c for k in CANDIDATE.split())


def describe_obs(obs, max_levels: int = 60) -> dict:
    """Column name -> dtype, cardinality, top values (categorical or low-cardinality)."""
    out = {}
    for col in obs.columns:
        s = obs[col]
        info = {"dtype": str(s.dtype)}
        nun = int(s.nunique(dropna=True))
        info["n_unique"] = nun
        if nun <= max_levels or is_candidate(col):
            info.update(value_counts(s))
        out[col] = info
    return out


def gene_id_kind(ids) -> dict:
    ids = [str(x) for x in ids]
    n_ens = sum(1 for x in ids if x.upper().startswith("ENS"))
    kind = "ensembl" if n_ens > 0.9 * len(ids) else "symbol" if n_ens < 0.1 * len(ids) else "mixed"
    return {
        "kind": kind,
        "n_total": len(ids),
        "n_unique": len(set(ids)),
        "n_ensembl_like": n_ens,
        "examples": ids[:8],
    }


def dump(source_id: str, payload: dict) -> Path:
    INVENTORY_RAW.mkdir(parents=True, exist_ok=True)
    path = INVENTORY_RAW / f"{source_id}.json"
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return path


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if str(path).endswith(".gz") else open(path, encoding="utf-8", errors="replace")
