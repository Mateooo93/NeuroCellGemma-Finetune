"""Rebuild all training examples from the downloaded data.

Run after ``scripts/fetch_data.py`` and, for archived sources, after unpacking
them. For every sample sheet in ``prep/samples/`` it calls
``prep/build_examples.py`` and then validates the result.

    python prep/build_all.py --data data/raw
    python prep/build_all.py --data data/raw --only GSE311173

A sample sheet is a CSV named after the dataset with columns:
    file, donor, treatment
where ``treatment`` is ``MG`` for the matched control and a perturbation name
(``IFN``, ``TNF``, ...) for treated samples of the same donor.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys


def validate(path: pathlib.Path) -> dict:
    """Check one JSONL file and return a summary."""
    rows = 0
    prompt_lengths = []
    target_lengths = []
    bad_mask = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            rows += 1
            labels = record["labels"]
            first_target = next((i for i, value in enumerate(labels) if value != -100), None)
            if (not first_target or first_target != record["n_prompt_tokens"]
                    or labels[first_target:] != record["input_ids"][first_target:]):
                bad_mask += 1
            prompt_lengths.append(record.get("n_prompt_tokens", 0))
            target_lengths.append(record.get("n_target_genes", 0))
    return {
        "file": path.name,
        "examples": rows,
        "bad_label_masks": bad_mask,
        "median_prompt_tokens": sorted(prompt_lengths)[len(prompt_lengths) // 2] if rows else 0,
        "median_target_genes": sorted(target_lengths)[len(target_lengths) // 2] if rows else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--only", default=None, help="dataset id to build; default all sheets")
    parser.add_argument("--kg", default=None)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--top-genes", type=int, default=500)
    parser.add_argument("--max-new-profiles", type=int, default=4)
    args = parser.parse_args()

    data = pathlib.Path(args.data)
    kg = pathlib.Path(args.kg) if args.kg else data / "meta" / "kg_sentences.json"
    if not kg.exists():
        sys.exit(f"missing {kg}; run scripts/fetch_data.py first")
    sheets = sorted((pathlib.Path(__file__).parent / "samples").glob("*.csv"))
    if args.only:
        sheets = [sheet for sheet in sheets if sheet.stem == args.only]
    if not sheets:
        sys.exit("no sample sheets found")

    processed = data / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    summaries = []
    for sheet in sheets:
        dataset = sheet.stem
        root = data / dataset
        if not root.exists():
            print(f"skip {dataset}: {root} not downloaded")
            continue
        out = processed / f"examples_{dataset.lower()}.jsonl"
        command = [
            sys.executable, str(pathlib.Path(__file__).parent / "build_examples.py"),
            "--samples", str(sheet),
            "--root", str(root),
            "--kg", str(kg),
            "--out", str(out),
            "--k", str(args.k),
            "--top-genes", str(args.top_genes),
            "--max-new-profiles", str(args.max_new_profiles),
        ]
        print(f"== {dataset}")
        result = subprocess.run(command, check=False)
        if result.returncode != 0 or not out.exists():
            sys.exit(f"failed: {dataset}")
        summary = validate(out)
        if summary["bad_label_masks"] or not summary["examples"]:
            sys.exit(f"Invalid dataset: {summary}")
        summaries.append(summary)
        print(f"   {summary}")

    report = processed / "build_report.md"
    with open(report, "w", encoding="utf-8") as handle:
        handle.write("# Example build report\n\n")
        if not summaries:
            handle.write("Nothing was built.\n")
        for summary in summaries:
            handle.write(
                f"- `{summary['file']}`: {summary['examples']} examples, "
                f"median prompt {summary['median_prompt_tokens']} tokens, "
                f"median target {summary['median_target_genes']} genes, "
                f"bad label masks: {summary['bad_label_masks']}\n"
            )
    print(f"report: {report}")


if __name__ == "__main__":
    main()
