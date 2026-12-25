"""Build the target-schema atlas object from GSE319096 (10x GEX + guide capture).

Inputs : data/raw/atlas_reconstruction/gse319096_ndd_screen/extracted/
Output : data/processed/atlas_reconstruction/gse319096_ndd_screen.h5ad (+ provenance.json)

Guide assignment: highest-UMI guide per cell from the matched GDO library, keeping
cells whose top guide has >= MIN_UMI UMIs and >= 2x the runner-up.  This rule is
recorded in provenance.json.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from atlas_schema import validate_atlas
from probe_common import RAW, REPO
from probe_gse319096 import series_meta
from provenance import write_provenance

SID = "gse319096_ndd_screen"
SRC = RAW / SID
EXT = SRC / "extracted"
OUT = REPO / "data" / "processed" / "atlas_reconstruction" / f"{SID}.h5ad"
MIN_UMI = 5
MIN_RATIO = 2.0


def read_lines(path: Path) -> list[str]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        return [ln.rstrip("\n") for ln in fh]


def read_mtx(path: Path) -> sp.csc_matrix:
    with gzip.open(path, "rb") as fh:
        m = scipy.io.mmread(fh)
    return sp.csc_matrix(m)  # genes x cells


def guide_targets(guide_ids: list[str]) -> dict[str, str]:
    """Map guide id -> target.  Keeps the prefix before the final _<n>."""
    out = {}
    for g in guide_ids:
        base = re.sub(r"_\d+$", "", g.strip())
        out[g] = base
    return out


def assign_guides(gex_barcodes: list[str], gdo_prefix: Path) -> pd.DataFrame:
    gmat = read_mtx(Path(str(gdo_prefix) + ".mtx.gz"))  # guides x cells
    gbc = read_lines(Path(str(gdo_prefix) + ".barcodes.txt.gz"))
    gids = read_lines(Path(str(gdo_prefix) + ".genes.txt.gz"))
    col = {b: i for i, b in enumerate(gbc)}
    rows = []
    for cell, bc in enumerate(gex_barcodes):
        j = col.get(bc)
        if j is None:
            rows.append((cell, None, 0, 0))
            continue
        v = gmat[:, j].toarray().ravel()
        order = np.argsort(-v)
        top = int(order[0]) if v.size else -1
        umi = int(v[top]) if top >= 0 else 0
        second = int(v[order[1]]) if len(order) > 1 else 0
        rows.append((cell, gids[top] if umi > 0 else None, umi, second))
    df = pd.DataFrame(rows, columns=["cell_index", "guide", "umi", "second_umi"])
    df["barcode"] = gex_barcodes
    return df


def main() -> None:
    gex = sorted(p for p in EXT.glob("GSM*_MG*_barcodes.tsv.gz") if "GDO" not in p.name)
    meta = series_meta(SRC / "GSE319096_series_matrix.txt.gz")

    blocks, obs_rows = [], []
    var_names = None
    guide_report, dropped = {}, {}

    for bc_path in gex:
        gsm = bc_path.name.split("_")[0]
        prefix = str(bc_path)[: -len("_barcodes.tsv.gz")]
        mg = re.search(r"_(MG\d+)_", bc_path.name).group(1)
        barcodes = read_lines(bc_path)
        feats = [f.split("\t") for f in read_lines(Path(prefix + "_features.tsv.gz"))]
        ensembl = [f[0] for f in feats]
        symbols = [f[1] if len(f) > 1 else f[0] for f in feats]
        ftypes = [f[2] if len(f) > 2 else "Gene Expression" for f in feats]
        keep_feat = np.array([t == "Gene Expression" for t in ftypes])
        mat = read_mtx(Path(prefix + "_matrix.mtx.gz")).tocsr()  # genes x cells

        if var_names is None:
            var_names = [s for s, k in zip(symbols, keep_feat) if k]
        elif [s for s, k in zip(symbols, keep_feat) if k] != var_names:
            raise SystemExit(f"feature list differs in {gsm}")

        gdo_prefix = EXT / f"{gsm}_{mg}_GDO_cells_x_features"
        ga = assign_guides(barcodes, gdo_prefix) if Path(str(gdo_prefix) + ".mtx.gz").exists() else None
        if ga is None:
            dropped[gsm] = {"reason": "no guide-capture library", "cells": len(barcodes)}
            continue

        target = guide_targets(read_lines(Path(str(gdo_prefix) + ".genes.txt.gz")))
        ga["target"] = ga["guide"].map(target)
        valid = (ga["umi"] >= MIN_UMI) & (ga["umi"] >= MIN_RATIO * ga["second_umi"]) & ga["guide"].notna()
        guide_report[gsm] = {
            "cells": int(len(ga)),
            "with_guide_umi": int((ga["umi"] > 0).sum()),
            "passing_threshold": int(valid.sum()),
            "targets": int(ga.loc[valid, "target"].nunique()),
            "guides_seen": int(ga.loc[valid, "guide"].nunique()),
        }
        dropped[gsm] = {"reason": "guide missing/below threshold", "cells": int((~valid).sum())}
        sel = np.flatnonzero(valid.values)
        if sel.size == 0:
            continue
        sub = mat[keep_feat][:, sel]
        blocks.append(sp.csr_matrix(sub.T))
        m = meta.get(gsm, {})
        obs_rows.append(pd.DataFrame({
            "dataset": SID,
            "sample": gsm,
            "donor": m.get("cell_line", ""),
            "cell_type": m.get("cell_type", ""),
            "perturbation": ga.loc[sel, "target"].values,
            "perturbation_type": "crispr_ko",
            "is_control": ga.loc[sel, "target"].str.lower().str.contains(
                "scrambl|non|control|ntc", regex=True).fillna(False).values,
            "guide": ga.loc[sel, "guide"].values,
            "guide_umi": ga.loc[sel, "umi"].values,
            "barcode": ga.loc[sel, "barcode"].values,
        }))
        print(f"{gsm} {mg} {m.get('cell_type')}: kept {sel.size}/{len(barcodes)}", flush=True)

    if not blocks:
        raise SystemExit("no usable libraries")

    X = sp.vstack(blocks, format="csr").astype(np.int32)
    obs = pd.concat(obs_rows, ignore_index=True)
    obs["control_sample"] = obs["sample"]
    obs["sample"] = obs["sample"].astype(str)
    for c in ("dataset", "donor", "cell_type", "perturbation", "perturbation_type", "control_sample"):
        obs[c] = obs[c].astype(str).astype("category")
    obs["is_control"] = obs["is_control"].astype(bool)

    totals = np.asarray(X.sum(axis=0)).ravel()
    ups = [str(v).strip().upper() for v in var_names]
    best: dict[str, int] = {}
    for i, s in enumerate(ups):
        if not s:
            continue
        j = best.get(s)
        if j is None or totals[i] > totals[j]:
            best[s] = i
    cols = sorted(best.values())
    syms = [ups[i] for i in cols]
    sym_report = {"n_in": len(ups), "n_out": len(syms), "n_dropped": len(ups) - len(syms)}
    X = X[:, cols]
    var = pd.DataFrame(index=pd.Index(syms, name=None))

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.uns["source"] = {"accession": "GSE319096", "guide_rule": f"umi>={MIN_UMI}, top>= {MIN_RATIO}x second"}
    ad.AnnData.write_h5ad(adata, OUT, compression="gzip")
    print(f"wrote {OUT} {adata.shape}", flush=True)

    val = validate_atlas(adata)
    cond = (obs.groupby(["sample", "cell_type", "perturbation", "is_control"], observed=True)
            .size().rename("n_cells").reset_index())
    write_provenance(
        OUT.with_suffix(".provenance.json"),
        source_id=SID, accession="GSE319096",
        license="GEO public; no explicit licence field",
        record_url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE319096",
        build_script="prep/atlas_reconstruction/build/build_gse319096.py",
        pairing_rule=("controls are cells in the same 10x library whose assigned guide is "
                      "scrambled/non-targeting; control_sample is the library itself"),
        cells_per_condition={f"{r['sample']}|{r['cell_type']}|{r['perturbation']}": int(r["n_cells"])
                             for _, r in cond.iterrows()},
        validation=val, dropped=dropped,
        notes=["X holds raw integer UMI counts (10x matrix.mtx values), no normalisation.",
               f"guide assignment rule: top guide UMI >= {MIN_UMI} and >= {MIN_RATIO}x runner-up",
               f"gene symbols dropped as duplicates/blank: {sym_report['n_dropped']}",
               f"libraries: {len(guide_report)}"],
    )
    (OUT.parent / f"{SID}.build.json").write_text(json.dumps(
        {"n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars),
         "guide_report": guide_report, "validation": val,
         "genes_dropped": sym_report["n_dropped"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
