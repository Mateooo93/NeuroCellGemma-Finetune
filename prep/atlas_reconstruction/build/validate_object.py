"""CLI validator for built atlas objects.

Usage: python validate_object.py <path.h5ad> [--min-cells 50]
Prints the validate_atlas report as JSON and exits non-zero if checks fail.
"""

from __future__ import annotations

import argparse
import json
import sys

import anndata as ad

from atlas_schema import validate_atlas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    a = ad.read_h5ad(args.path)
    rep = validate_atlas(a, min_cells=args.min_cells)
    text = json.dumps(rep, indent=2, default=str)
    if args.json_out:
        open(args.json_out, "w", encoding="utf-8").write(text + "\n")
    print(text)
    low = {k: v for k, v in rep.get("perturbations_below_min", {}).items()}
    if low:
        print(f"\n{len(low)} perturbations below {args.min_cells} cells:", file=sys.stderr)
        for k, v in low.items():
            print(f"  {k}: {v}", file=sys.stderr)
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
