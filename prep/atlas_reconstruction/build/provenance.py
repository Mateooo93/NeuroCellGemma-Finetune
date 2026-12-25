"""Write the provenance.json that sits next to a built atlas object."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

from probe_common import RAW


def download_rows(source_id: str) -> list[dict]:
    p = RAW / source_id / "downloads.csv"
    if not p.exists():
        print(f"warning: no download log at {p}; input_files left empty")
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_provenance(
    out: Path,
    *,
    source_id: str,
    accession: str,
    license: str,
    record_url: str,
    build_script: str,
    pairing_rule: str,
    cells_per_condition: dict,
    validation: dict,
    dropped: dict,
    notes: list[str],
) -> Path:
    doc = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source_id": source_id,
        "accession": accession,
        "license": license,
        "record_url": record_url,
        "built_by": build_script,
        "input_files": download_rows(source_id),
        "pairing_rule": pairing_rule,
        "cells_per_condition": cells_per_condition,
        "validation": validation,
        "dropped": dropped,
        "notes": notes,
    }
    out.write_text(json.dumps(doc, indent=2, default=str) + "\n", encoding="utf-8")
    return out
