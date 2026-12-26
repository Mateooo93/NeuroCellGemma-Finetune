#!/usr/bin/env python3
"""
Merge Kaggle baseline results with Modal 3-way eval results.

Usage:
    python merge_eval_results.py \
        --kaggle-metrics /path/to/eval_released_metrics.json \
        --kaggle-generations /path/to/eval_released_generations.csv \
        --modal-dir /path/to/base_v3_astra_v4_evaluation_v1 \
        --output /path/to/combined_results.md
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def merge_results(kaggle_metrics_path: str, kaggle_gen_path: str,
                  modal_dir: str, output_path: str):
    """Combine Kaggle baseline + Modal 3-way into a single report."""

    # Load Kaggle baseline
    with open(kaggle_metrics_path) as f:
        kaggle_metrics = json.load(f)
    kaggle_df = pd.read_csv(kaggle_gen_path)

    # Load Modal results
    modal_path = Path(modal_dir)
    modal_summary = None
    modal_eval = None

    if (modal_path / "summary.md").exists():
        modal_summary = (modal_path / "summary.md").read_text()
    if (modal_path / "evaluation.json").exists():
        with open(modal_path / "evaluation.json") as f:
            modal_eval = json.load(f)

    # Build combined report
    lines = [
        "# Combined Evaluation Results",
        "",
        "## Released Model Baseline (Kaggle — free T4)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]
    for k, v in kaggle_metrics.items():
        lines.append(f"| {k} | {v:.4f} |")

    lines.extend([
        "",
        f"Generations: {len(kaggle_df)} rows",
        f"Profiles: {kaggle_df['profile_id'].nunique()}",
        f"Perturbations: {kaggle_df['perturbation_id'].nunique()}",
        "",
        "## Fine-tuned Models (Modal H100)",
        "",
    ])

    if modal_summary:
        lines.append(modal_summary)
    elif modal_eval:
        lines.append(json.dumps(modal_eval, indent=2))
    else:
        lines.append("*Modal results not yet available*")

    lines.extend([
        "",
        "## Comparison Summary",
        "",
        "| Model | Source | Status |",
        "|-------|--------|--------|",
        "| Released (base) | Kaggle T4 (free) | Complete |",
        "| V3 | Modal H100 | See above |",
        "| V-Astra | Modal H100 | See above |",
        "| V4 | Modal H100 | See above |",
        "",
    ])

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    print(f"Combined results written to {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kaggle-metrics", required=True)
    p.add_argument("--kaggle-generations", required=True)
    p.add_argument("--modal-dir", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    merge_results(args.kaggle_metrics, args.kaggle_generations, args.modal_dir, args.output)
