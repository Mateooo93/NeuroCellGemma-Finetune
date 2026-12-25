"""Resumable downloader with per-file sha256 and a disk guard.

Usage:  python download.py <source_id> [--min-free-gb 8]

Writes one row per file to data/raw/atlas_reconstruction/<source_id>/downloads.csv
(fields: source_id,url,file,bytes,sha256,date,expected_bytes,status).  A file is
only recorded after its size matches the expected size from the record.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from sources import SOURCES

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw" / "atlas_reconstruction"
CHUNK = 8 * 1024 * 1024


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch(url: str, dest: Path, expected: int) -> None:
    """Fill `part` until it reaches `expected` bytes (servers close early)."""
    part = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, 500):
        have = part.stat().st_size if part.exists() else 0
        if have >= expected:
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "atlas-reconstruction/1.0"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=120) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                t0 = time.time()
                got = 0
                with open(part, mode) as out:
                    while True:
                        b = resp.read(CHUNK)
                        if not b:
                            break
                        out.write(b)
                        got += len(b)
                dt_s = max(time.time() - t0, 1e-6)
                print(f"  {dest.name}: +{got/1e9:.3f} GB in {dt_s/60:.1f} min "
                      f"({got/1e6/dt_s:.1f} MB/s) -> {part.stat().st_size}/{expected}", flush=True)
            last_err = f"short read at {part.stat().st_size}/{expected}"
            if part.stat().st_size < expected:
                print(f"  short ({last_err}), resuming", flush=True)
                time.sleep(3)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last_err = e
            print(f"  retry {attempt}: {e}", flush=True)
            time.sleep(min(60, 3 * attempt))
    if not part.exists() or part.stat().st_size != expected:
        raise RuntimeError(f"download incomplete after retries: {url}: {last_err}")
    os.replace(part, dest)


def upsert(log: Path, row: dict) -> None:
    """Record one finished file immediately so an interrupted run is auditable."""
    fields = ["source_id", "url", "file", "bytes", "sha256", "date", "expected_bytes", "status"]
    existing = []
    if log.exists():
        with open(log, newline="", encoding="utf-8") as fh:
            existing = [r for r in csv.DictReader(fh) if r["file"] != row["file"]]
    existing.append(row)
    with open(log, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(existing)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source_id")
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    args = ap.parse_args()

    src = SOURCES[args.source_id]
    outdir = RAW / args.source_id
    outdir.mkdir(parents=True, exist_ok=True)
    need_gb = sum(s for _, s, _ in src["files"]) / 1e9

    print(f"{args.source_id}: need {need_gb:.2f} GB, free {free_gb(RAW):.2f} GB", flush=True)
    if free_gb(RAW) - need_gb < args.min_free_gb:
        print(f"REFUSING: would leave < {args.min_free_gb} GB free", file=sys.stderr)
        return 2

    rows = []
    for name, expected, url in src["files"]:
        dest = outdir / name
        if dest.exists() and dest.stat().st_size == expected:
            print(f"{name}: already complete ({expected} B)", flush=True)
        else:
            if free_gb(RAW) < args.min_free_gb + expected / 1e9:
                print(f"REFUSING {name}: free {free_gb(RAW):.2f} GB", file=sys.stderr)
                return 2
            print(f"GET {url}", flush=True)
            fetch(url, dest, expected)
        size = dest.stat().st_size
        if size != expected:
            print(f"SIZE MISMATCH {name}: {size} != {expected}", file=sys.stderr)
            return 3
        digest = sha256_file(dest)
        rows.append({
            "source_id": args.source_id,
            "url": url,
            "file": name,
            "bytes": size,
            "sha256": digest,
            "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "expected_bytes": expected,
            "status": "ok",
        })
        print(f"{name}: {size} B sha256={digest} free={free_gb(RAW):.2f} GB", flush=True)
        upsert(outdir / "downloads.csv", rows[-1])

    print(f"wrote {outdir / 'downloads.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
