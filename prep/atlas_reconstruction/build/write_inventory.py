"""Assemble prep/atlas_reconstruction/inventory.{md,json} from the raw probes.

Inputs
  data/raw/atlas_reconstruction/<source>/downloads.csv     (checksums, sizes, dates)
  prep/atlas_reconstruction/inventory_raw/<source>.json    (probe payloads)

Outputs
  prep/atlas_reconstruction/inventory.md
  prep/atlas_reconstruction/inventory.json
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

from probe_common import INVENTORY_RAW, RAW, REPO

from sources import SOURCES

OUT_MD = REPO / "prep" / "atlas_reconstruction" / "inventory.md"
OUT_JSON = REPO / "prep" / "atlas_reconstruction" / "inventory.json"

ORDER = [
    "gse250378_asd_crispri",
    "gse319096_ndd_screen",
    "gse271853_asd_plus_crispri",
    "li2023_choose",
]

TITLES = {
    "gse250378_asd_crispri": "GSE250378 — ASD CRISPRi CROP-seq (Sun et al.)",
    "gse319096_ndd_screen": "GSE319096 — NDD CRISPR screen (Garcia et al.)",
    "gse271853_asd_plus_crispri": "GSE271853 — ASD hiPSC cohort + CRISPRi screen",
    "li2023_choose": "Li 2023 CHOOSE — E-MTAB-13148 / Zenodo 7083558",
}


def load_downloads(sid: str) -> list[dict]:
    p = RAW / sid / "downloads.csv"
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def human(n) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return f"{n:.1f} TB"


def fmt_counts_evidence(ev) -> str:
    if isinstance(ev, list):
        return "; ".join(fmt_counts_evidence(e) for e in ev)
    if not isinstance(ev, dict):
        return str(ev)
    if "all_integer" not in ev:
        return json.dumps(ev)
    return (f"`{ev.get('slot','X')}`: {ev.get('n_values_checked', ev.get('n_values','?'))} values, "
            f"min={ev.get('min')}, max={ev.get('max')}, all integers={ev.get('all_integer')}, "
            f"non-integer={ev.get('n_non_integer')}, negative={ev.get('negative')}")


def obs_table(stats: dict, limit: int = 18) -> list[str]:
    lines = ["| column | dtype | unique | top values |", "|---|---|---|---|"]
    for i, (col, info) in enumerate(stats.items()):
        if i >= limit:
            lines.append(f"| … {len(stats)-limit} more columns | | | |")
            break
        top = info.get("top") or []
        shown = ", ".join(f"{v} ({n})" for v, n in top[:6])
        lines.append(f"| `{col}` | {info.get('dtype','')} | {info.get('n_unique','')} | {shown} |")
    return lines


def main() -> None:
    payloads, downloads_all = {}, []
    for sid in ORDER:
        p = INVENTORY_RAW / f"{sid}.json"
        payloads[sid] = json.loads(p.read_text()) if p.exists() else None
        downloads_all.extend(load_downloads(sid))

    generated = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    doc = {"generated": generated, "sources": payloads, "downloads": downloads_all}
    OUT_JSON.write_text(json.dumps(doc, indent=2, default=str) + "\n", encoding="utf-8")

    md = [
        "# Atlas reconstruction — source inventory",
        "",
        f"Generated {generated} from `data/raw/atlas_reconstruction/*/downloads.csv` and the",
        "per-source probes in `build/probe_*.py`. Every byte count and sha256 below was",
        "computed on the downloaded file, not read from a record.",
        "",
        "| source | accession | cells (object) | genes | counts integer? | controls labelled? |",
        "|---|---|---|---|---|---|",
    ]
    for sid in ORDER:
        p = payloads[sid] or {}
        md.append("| {sid} | {acc} | {cells} | {genes} | {intg} | {ctrl} |".format(
            sid=sid,
            acc=p.get("accession", "?"),
            cells=p.get("n_cells", "?"),
            genes=p.get("n_genes", "?"),
            intg=_first_int(p),
            ctrl="yes" if (p.get("controls") or {}).get("explicit") else "no",
        ))
    md.append("")

    for n, sid in enumerate(ORDER, 1):
        p = payloads[sid]
        md += [f"## {n}. {TITLES[sid]}", ""]
        if p is None:
            md += ["_Probe pending._", ""]
            continue
        meta = SOURCES.get(sid, {})
        md += [f"**Accession:** {p.get('accession') or meta.get('accession','?')}  ",
               f"**Citation:** {meta.get('citation','')}  ",
               f"**Licence:** {meta.get('license','')}  ",
               f"**Record:** {meta.get('record_url','')}  ",
               f"**Object inspected:** `{p.get('object','?')}`", ""]
        if p.get("counts_location"):
            md += [f"**Counts location:** {p['counts_location']}", ""]
        md += [f"**Size:** {p.get('n_cells','?')} cells × {p.get('n_genes','?')} genes", ""]

        dl = load_downloads(sid)
        if dl:
            md += ["**Downloaded files**", "", "| file | bytes | sha256 | date |", "|---|---|---|---|"]
            for r in dl:
                md.append(f"| `{r['file']}` | {r['bytes']} | `{r['sha256']}` | {r['date'][:10]} |")
            md.append("")

        ev = p.get("counts_evidence") or p.get("counts")
        if ev:
            md += ["**Counts evidence:** " + fmt_counts_evidence(ev), ""]

        gi = p.get("gene_identifiers")
        if gi:
            md += [f"**Gene identifiers:** {json.dumps(gi, default=str)}", ""]

        stats = p.get("obs_stats") or {}
        if stats:
            md += ["**obs columns**", ""] + obs_table(stats) + [""]
        elif p.get("obs_note"):
            md += [f"**obs columns:** {p['obs_note']}", ""]

        ctrl = p.get("controls")
        if ctrl:
            md += ["**Controls:** " + json.dumps(ctrl, default=str), ""]

        if p.get("notes"):
            md += ["**Notes / open questions**", ""] + [f"- {x}" for x in p["notes"]] + [""]

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD} and {OUT_JSON}")


def _first_int(p: dict) -> str:
    ev = p.get("counts_evidence") or p.get("counts")
    if isinstance(ev, dict):
        return "yes" if ev.get("all_integer") else "no"
    if isinstance(ev, list) and ev:
        return "yes" if all(e.get("all_integer") for e in ev if isinstance(e, dict)) else "no"
    return "?"


if __name__ == "__main__":
    main()
