"""Inventory probe for GSE271853: guide UMI table, guide whitelist, and the Seurat RDS.

The guide table is a long-format data.frame (cell, barcode, read_count, umi_count);
the expression object is a normalised Seurat RDS whose counts slot must be checked.
"""

from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path

import pandas as pd

from probe_common import RAW, dump

SID = "gse271853_asd_plus_crispri"
SRC = RAW / SID
RSCRIPT = Path("C:/Users/mateo/AppData/Local/R-portable/bin/x64/Rscript.exe")
R_PROBE = Path(__file__).with_name("r_probe.R")


def read_whitelist() -> pd.DataFrame:
    with gzip.open(SRC / "GSE271853_i_barcodes.txt.gz", "rt") as fh:
        head = fh.readline().replace('"', "").split()
        rows = [ln.replace('"', "").split() for ln in fh if ln.strip()]
    return pd.DataFrame(rows, columns=head)


def main() -> None:
    import rdata

    guides = rdata.read_rds(SRC / "GSE271853_M5_Reg_crispri_merged.bc-incell.20230623.rds")
    guides.columns = ["cell", "barcode", "read_count", "umi_count"]
    wl = read_whitelist()
    wl.columns = ["gene", "barcode"]
    assert {"cell", "barcode", "umi_count"} <= set(guides.columns)

    # Assign each cell its highest-UMI guide (ties -> first), then map to target gene.
    idx = guides.groupby("cell", observed=True)["umi_count"].idxmax()
    best = guides.loc[idx].merge(wl, on="barcode", how="left")
    best["gene"] = best["gene"].fillna("unmapped")
    per_gene = best["gene"].value_counts()
    targets = wl[~wl["gene"].str.lower().str.startswith(("ntc", "random"))]
    controls = wl[wl["gene"].str.lower().str.startswith(("ntc", "random"))]

    big = SRC / "GSE271853_scRNA.SNAP-M5-CRISPRi-norm_final_singlet_ann.20230623.rds"
    big_probe = None
    if big.exists() and big.stat().st_size > 9_000_000_000:
        out = SRC / "probe_seurat.json"
        subprocess.run([str(RSCRIPT), str(R_PROBE), str(big), str(out), "30"], check=True,
                       env={"LC_ALL": "C", "R_HOME": "C:/Users/mateo/AppData/Local/R-portable",
                            "PATH": "C:/Users/mateo/AppData/Local/R-portable/bin/x64;" + str(Path("C:/Windows/System32"))})
        big_probe = json.loads(out.read_text())

    payload = {
        "source_id": SID,
        "accession": "GSE271853",
        "object": big.name,
        "n_cells": None,
        "n_genes": None,
        "gene_identifiers": {"note": "gene symbols expected in Seurat rownames (probe pending)"},
        "counts_location": "Seurat RDS; counts slot to be verified (object name says 'norm')",
        "counts_evidence": (big_probe or {}).get("counts"),
        "obs_stats": (big_probe or {}).get("meta"),
        "obs_columns": (big_probe or {}).get("meta_columns"),
        "controls": {
            "explicit": True,
            "where": "GSE271853_i_barcodes.txt.gz target column",
            "control_guides": int(len(controls)),
            "control_names": sorted(controls["gene"].unique().tolist()),
            "n_target_genes": int(targets["gene"].nunique()),
        },
        "guide_table": {
            "cells_with_guide_umi": int(guides["cell"].nunique()),
            "rows": int(len(guides)),
            "distinct_barcodes": int(guides["barcode"].nunique()),
            "guides_in_whitelist": int(len(wl)),
            "cells_per_target_top_guide": {str(k): int(v) for k, v in per_gene.items()},
            "median_umi_of_assigned_guide": float(best["umi_count"].median()),
            "cells_by_guide_umi_ge": {
                str(t): int((best["umi_count"] >= t).sum()) for t in (1, 3, 5, 10)
            },
        },
        "notes": [
            "Guide table (long format) gives 63,011 cells with at least one guide UMI.",
            "Whitelist maps 26 target genes (3 guides each) + 9 NTC + 10 random guides = 97 guides.",
            "The expression RDS is labelled 'norm' in its file name and is ~9.3 GB; the counts assay is the open question.",
        ],
    }
    if big_probe:
        dim = big_probe.get("dim") or [None, None]
        payload["n_genes"] = dim[0]
        payload["n_cells"] = dim[1]
        payload["obs_stats"] = big_probe.get("meta")
    dump(SID, payload)


if __name__ == "__main__":
    main()
