"""Target-schema helpers shared by the per-source builders and validators.

Target schema
-------------
X    raw integer counts, cells x genes, CSR
obs  dataset, sample, donor, cell_type, perturbation, perturbation_type,
     is_control, control_sample
var  unique uppercase HGNC symbols
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

REQUIRED_OBS = [
    "dataset", "sample", "donor", "cell_type",
    "perturbation", "perturbation_type", "is_control", "control_sample",
]


def counts_integral(X) -> dict:
    data = X.data if sp.issparse(X) else np.asarray(X).ravel()
    v = np.asarray(data, dtype=np.float64)
    frac = np.abs(v - np.round(v))
    return {
        "n_values": int(v.size),
        "min": float(v.min()) if v.size else None,
        "max": float(v.max()) if v.size else None,
        "all_integer": bool(v.size and np.all(frac == 0)),
        "n_non_integer": int(np.count_nonzero(frac)),
        "negative": bool(v.size and (v < 0).any()),
    }


def upper_unique_symbols(symbols, totals=None) -> tuple[list[str], dict]:
    """Uppercase symbols; drop duplicates deterministically.

    Duplicate symbols are collapsed to the row with the largest total count
    (or the first occurrence when totals are unavailable).  Returns the kept
    index list plus a report.
    """
    syms = [str(s).strip().upper() for s in symbols]
    order: dict[str, int] = {}
    dropped = []
    for i, s in enumerate(syms):
        if s in order:
            j = order[s]
            if totals is not None and totals[i] > totals[j]:
                dropped.append({"symbol": s, "dropped_index": j,
                                "kept_index": i, "reason": "duplicate, lower total"})
                order[s] = i
            else:
                dropped.append({"symbol": s, "dropped_index": i,
                                "kept_index": j, "reason": "duplicate"})
        else:
            order[s] = i
    kept = sorted(order.values())
    report = {
        "n_in": len(syms),
        "n_out": len(kept),
        "n_dropped": len(dropped),
        "n_blank": sum(1 for s in syms if not s),
        "dropped": dropped[:50],
    }
    return [syms[i] for i in kept], report


def validate_atlas(adata, min_cells: int = 50) -> dict:
    """Schema checks plus cells-per-perturbation and control-pairing audit."""
    obs = adata.obs
    missing = [c for c in REQUIRED_OBS if c not in obs.columns]
    out: dict = {
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "missing_obs_columns": missing,
        "counts": counts_integral(adata.X),
        "var_names_uppercase": bool(all(str(v) == str(v).upper() for v in adata.var_names)),
        "var_names_unique": bool(adata.var_names.is_unique),
        "dtypes": {c: str(obs[c].dtype) for c in obs.columns},
    }
    if missing:
        return out

    per_pert = obs.groupby("perturbation", observed=True).size().sort_values()
    out["n_perturbations"] = int(per_pert.size)
    out["cells_per_perturbation"] = {str(k): int(v) for k, v in per_pert.items()}
    out["perturbations_below_min"] = {str(k): int(v) for k, v in per_pert.items() if v < min_cells}

    # Every perturbed sample must have at least one control cell in the same sample.
    ctrl = obs[obs.is_control.astype(bool)]
    ctrl_by_sample = ctrl.groupby("sample", observed=True).size()
    pert = obs[~obs.is_control.astype(bool)]
    pert_samples = sorted(pert["sample"].astype(str).unique())
    missing_ctrl = [s for s in pert_samples if int(ctrl_by_sample.get(s, 0)) == 0]
    out["perturbed_samples"] = pert_samples
    out["perturbed_samples_without_control"] = missing_ctrl
    out["control_cells_per_sample"] = {str(k): int(v) for k, v in ctrl_by_sample.items()}

    # control_sample must point at a sample that exists and holds controls.
    cs = obs[["sample", "control_sample"]].drop_duplicates()
    bad = cs[~cs["control_sample"].astype(str).isin(ctrl_by_sample.index.astype(str))]
    out["control_sample_links_invalid"] = bad.astype(str).values.tolist()[:50]
    out["ok"] = not missing and out["counts"]["all_integer"] and not missing_ctrl \
        and len(out["control_sample_links_invalid"]) == 0
    return out


def condition_table(adata) -> pd.DataFrame:
    """Cells per (cell_type, perturbation) - the table a training run consumes."""
    return (
        adata.obs.groupby(["sample", "cell_type", "perturbation", "is_control"], observed=True)
        .size().rename("n_cells").reset_index()
    )
