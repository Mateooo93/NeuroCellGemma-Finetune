"""Inventory probe for Li 2023 CHOOSE_ASD_GE.rds.

R has no Seurat here, so the object is read with base `readRDS` (class definitions
are not required to deserialise S4 slots) and inspected through `r_probe.R`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from probe_common import RAW, dump

SID = "li2023_choose"
SRC = RAW / SID
RSCRIPT = Path("C:/Users/mateo/AppData/Local/R-portable/bin/x64/Rscript.exe")
R_PROBE = Path(__file__).with_name("r_probe.R")


def main() -> None:
    rds = SRC / "CHOOSE_ASD_GE.rds"
    out = SRC / "probe_GE.json"
    subprocess.run([str(RSCRIPT), str(R_PROBE), str(rds), str(out)], check=True)
    r = json.loads(out.read_text())

    dim = r.get("dim") or [None, None]
    assays = r.get("assay_detail") or []
    counts = r.get("counts") or {}
    meta = r.get("meta") or {}
    meta_cols = r.get("meta_columns") or []
    guide_cols = [c for c in meta_cols
                  if any(k in c.lower() for k in ("guide", "grna", "sgrna", "target", "perturb", "gene"))]

    payload = {
        "source_id": SID,
        "accession": "E-MTAB-13148 / Zenodo 7083558",
        "object": rds.name,
        "class": r.get("class"),
        "n_genes": int(dim[0]) if dim and dim[0] else None,
        "n_cells": int(dim[1]) if dim and len(dim) > 1 and dim[1] else None,
        "assays": r.get("assays"),
        "assay_detail": assays,
        "reductions": r.get("reductions"),
        "gene_identifiers": {
            "example": (assays[0].get("feature_names_example") if assays else None) or r.get("rownames_example"),
            "note": "gene symbols as rownames" if assays and not str(
                (assays[0].get("feature_names_example") or [""])[0]).upper().startswith("ENS") else "Ensembl ids",
        },
        "counts": {"slot": "assays[[1]] counts", "evidence": counts},
        "obs_columns": meta_cols,
        "obs_stats": meta,
        "obs_n": r.get("meta_n"),
        "candidate_perturbation_columns": guide_cols,
        "controls": {
            "explicit_in_object": any(
                "control" in str(v).lower()
                for c in guide_cols for v in [x.get("value") for x in (meta.get(c) or {}).get("top", [])]
            ),
            "note": "look for CONTROL1/CONTROL2 or non-targeting labels in the guide columns above",
        },
        "notes": [
            "Seurat object; X is not an AnnData layer - the counts slot must be pulled by name.",
            "Only processed Seurat RDS are public; the scRNA FASTQ deposit (ENA ERP149311) is incomplete.",
        ],
    }
    dump(SID, payload)


if __name__ == "__main__":
    main()
