"""Extract a GEO RAW.tar into <source>/extracted/ and record the member list.

Usage: python extract.py <source_id> <tar_name>
"""

from __future__ import annotations

import shutil
import sys
import tarfile
import time
from pathlib import Path

from probe_common import RAW


def main() -> int:
    sid, tar_name = sys.argv[1], sys.argv[2]
    src = RAW / sid
    tar = src / tar_name
    out = src / "extracted"
    out.mkdir(exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    with tarfile.open(tar) as tf:
        members = tf.getmembers()
        need = sum(m.size for m in members) / 1e9
        print(f"{len(members)} members, {need:.2f} GB uncompressed, {free:.2f} GB free")
        if free - need < 8:
            print("REFUSING: would leave < 8 GB free", file=sys.stderr)
            return 2
        (out / "_members.txt").write_text(
            "\n".join(f"{m.name}\t{m.size}" for m in members) + "\n", encoding="utf-8")
        t0 = time.time()
        for i, m in enumerate(members, 1):
            if not m.isfile():
                continue
            tf.extract(m, out, filter="data")
            if i % 6 == 0 or i == len(members):
                print(f"  {i}/{len(members)} {m.name} ({time.time()-t0:.0f}s)", flush=True)
    print(f"done -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
