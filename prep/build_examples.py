"""Build fine-tuning examples from 10x gene matrices.

Reads a sample sheet (file, donor, treatment), pools cells, computes a
dataset-wide mean shift from the treated/control pairs, and writes one JSONL
record per pair with the prompt and the target already tokenised.

    python prep/build_examples.py --samples prep/samples/GSE311173.csv \
        --root /data/GSE311173 --kg /data/meta/kg_sentences.json \
        --out /data/processed/examples_gse311173.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from neurocell import prompts
from neurocell.inputs import build_profiles

TREATMENT_TEXT = {
    "IFN": lambda kg: prompts.cytokine_text("IFNG", kg),
    "TNF": lambda kg: prompts.cytokine_text("TNF", kg),
}
TREATMENT_GENE = {"IFN": "IFNG", "TNF": "TNF"}


def load_profiles(path: pathlib.Path, genes: list[str], vocabulary: set[str], k: int) -> np.ndarray:
    """Pooled profiles for one sample, reindexed onto the shared gene order.

    Different samples can be missing different genes; a shared width is required
    because the mean shift and the baseline are computed across samples.
    """
    import scanpy as sc

    adata = sc.read_10x_h5(str(path), gex_only=True)
    adata.var_names_make_unique()
    sc.pp.filter_cells(adata, min_genes=500)
    present = [g for g in genes if g in set(adata.var_names)]
    adata = adata[:, present]
    returned, expression, _ = build_profiles(
        adata.X,
        list(adata.var_names),
        np.array(["mixed_glia_microglia"] * adata.n_obs),
        np.array(["dummy"] * adata.n_obs),
        vocabulary,
        cell_types=["mixed_glia_microglia"],
        k=k,
    )
    position = {gene: i for i, gene in enumerate(genes)}
    aligned = np.zeros((expression.shape[0], len(genes)), dtype=np.float32)
    for column, gene in enumerate(returned):
        aligned[:, position[gene]] = expression[:, column]
    missing = len(genes) - len(returned)
    if missing:
        print(f"    {missing} genes absent in this sample, filled with zero")
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--kg", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--top-genes", type=int, default=500)
    parser.add_argument("--min-delta", type=float, default=0.05)
    parser.add_argument("--max-new-profiles", type=int, default=None)
    args = parser.parse_args()

    root = pathlib.Path(args.root)
    samples = pd.read_csv(args.samples)
    with open(args.kg, encoding="utf-8") as handle:
        kg = json.load(handle)
    vocabulary = set(kg)

    # Gene order must match across samples; use the first sample's vocabulary genes.
    import scanpy as sc

    first = sc.read_10x_h5(str(root / samples.iloc[0]["file"]), gex_only=True)
    first.var_names_make_unique()
    genes = [g for g in first.var_names if g in vocabulary]
    del first
    print(f"genes in common vocabulary: {len(genes)}")

    profiles: dict[tuple[str, str], np.ndarray] = {}
    for row in samples.itertuples():
        key = (row.donor, row.treatment)
        if key in profiles:
            continue
        expression = load_profiles(root / row.file, genes, vocabulary, args.k)
        if args.max_new_profiles:
            expression = expression[: args.max_new_profiles]
        profiles[key] = expression
        print(f"  {row.donor:8s} {row.treatment:4s} -> {expression.shape[0]} profiles")

    # Mean expression per sample, on the common gene order.
    means = {key: value.mean(axis=0) for key, value in profiles.items()}
    pairs = [
        (row.donor, row.treatment)
        for row in samples.itertuples()
        if row.treatment in TREATMENT_TEXT
    ]
    deltas = [means[(donor, treatment)] - means[(donor, "MG")] for donor, treatment in pairs]
    mean_delta = np.mean(deltas, axis=0)
    print(f"mean shift: {len(mean_delta)} genes, range {mean_delta.min():.3f} to {mean_delta.max():.3f}")

    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained("google/cellgemma-e4b")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out, "w", encoding="utf-8") as sink:
        for donor, treatment in pairs:
            control_profiles = profiles[(donor, "MG")]
            treated_profiles = profiles[(donor, treatment)]
            for index, treated in enumerate(treated_profiles):
                control = control_profiles[index % len(control_profiles)]
                baseline = prompts.mean_global_expression(control, genes, dict(zip(genes, mean_delta)))
                delta = treated - baseline
                order = np.argsort(-np.abs(delta))
                chosen = [i for i in order if abs(delta[i]) >= args.min_delta][: args.top_genes]
                if not chosen:
                    continue
                target = " ".join(("+" if delta[i] > 0 else "-") + genes[i] for i in chosen)
                source = prompts.top_genes(control, genes)
                mean_text = prompts.top_genes(baseline, genes)
                pert = TREATMENT_TEXT[treatment](kg)
                body = prompts.build_prompt("global", pert, source, mean_text)
                prompt_ids = tokenizer(prompts.wrap_prompt(body), add_special_tokens=False)["input_ids"]
                target_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
                record = {
                    "input_ids": prompt_ids + target_ids,
                    "labels": [-100] * len(prompt_ids) + target_ids,
                    "cell_type": "mixed_glia_microglia",
                    "donor": donor,
                    "treatment": treatment,
                    "perturbation": TREATMENT_GENE[treatment],
                    "n_target_genes": len(chosen),
                    "n_prompt_tokens": len(prompt_ids),
                }
                sink.write(json.dumps(record) + "\n")
                written += 1
    print(f"wrote {written} examples to {out}")


if __name__ == "__main__":
    main()
