"""Evaluate fine-tuned vs released CellGemma on pilot brain cell profiles.

Builds the 6 pilot profiles from the Velmeshev 2023 atlas using the same
marker-gene classification as the original pilot (scripts/build_pilot_profiles.py),
then runs both models (released base + fine-tuned LoRA adapter) on the same
profiles/perturbations/seeds in the unconditioned regime.

Usage on Modal:
    modal run infra/modal_finetune.py::evaluate --adapter-path /runs/combined_v3_final/adapter
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CELL_TYPES = ["excitatory_neuron", "inhibitory_neuron", "microglia"]
EXCITATORY_MARKERS = ["SLC17A7", "SLC17A6", "TBR1", "SATB2", "NEUROD6"]
INHIBITORY_MARKERS = ["GAD1", "GAD2", "SLC32A1", "DLX1", "DLX2", "DLX5"]


def classify(atlas, gene_names: list[str], cell_type: pd.Series) -> np.ndarray:
    """Classify cells into excitatory/inhibitory neurons and microglia by markers."""
    index = {gene: i for i, gene in enumerate(gene_names)}
    exc = [index[g] for g in EXCITATORY_MARKERS if g in index]
    inh = [index[g] for g in INHIBITORY_MARKERS if g in index]
    label = np.full(atlas.n_obs, "other", dtype=object)
    neural = (cell_type == "neural cell").to_numpy()
    has_exc = np.zeros(atlas.n_obs, dtype=bool)
    has_inh = np.zeros(atlas.n_obs, dtype=bool)
    layer = atlas.count_layer()
    for start, stop, block in atlas.blocks(block_rows=50000, layer=layer):
        rows = np.flatnonzero(neural[start:stop])
        if len(rows):
            values = block[rows][:, exc + inh].toarray()
            has_exc[start + rows] = (values[:, : len(exc)] > 0).any(axis=1)
            has_inh[start + rows] = (values[:, len(exc):] > 0).any(axis=1)
    label[neural & has_exc & ~has_inh] = "excitatory_neuron"
    label[neural & has_inh & ~has_exc] = "inhibitory_neuron"
    label[(cell_type == "microglial cell").to_numpy()] = "microglia"
    return label


def build_pilot_profiles(atlas_path: Path, kg_path: Path, out_dir: Path,
                          cells_per_donor: int = 100, donors: int = 2,
                          profiles_per_type: int = 2, k: int = 20, seed: int = 0):
    """Build pilot profiles using the same logic as scripts/build_pilot_profiles.py."""
    sys.path.insert(0, "/src")
    from neurocell.cellxgene import Atlas
    from neurocell.inputs import build_profiles

    with open(kg_path, encoding="utf-8") as handle:
        vocabulary = set(json.load(handle))

    atlas = Atlas(str(atlas_path))
    layer = atlas.count_layer()
    if not layer:
        raise SystemExit("no whole-number counts in X or raw/X")
    gene_names = atlas.gene_symbols()
    print(f"atlas: {atlas.n_obs} nuclei, {len(gene_names)} genes, counts from {layer}")

    cell_type = atlas.obs("cell_type")
    donor = atlas.obs("donor_id")
    stage = atlas.obs("development_stage")
    prenatal = stage.str.contains("post-fertilization").to_numpy()
    label = classify(atlas, gene_names, cell_type)
    for name in CELL_TYPES:
        print(f"{name}: {int((label == name).sum())} nuclei")

    rng = np.random.default_rng(seed)
    expressions, metas, genes_out = [], [], None
    for name in CELL_TYPES:
        idx = np.flatnonzero(label == name)
        counts = pd.Series(donor[idx]).value_counts()
        big_enough = [d for d in counts.index if counts[d] >= cells_per_donor]
        after_birth = [d for d in big_enough if not prenatal[idx][donor[idx] == d].all()]
        usable = (after_birth if len(after_birth) >= donors else big_enough)[:donors]
        print(f"{name}: {len(big_enough)} donors with enough nuclei, {len(after_birth)} born already; using {usable}")
        if not usable:
            raise SystemExit(f"no donor has {cells_per_donor} nuclei of {name}")
        for donor_id in usable:
            rows = idx[donor[idx] == donor_id]
            chosen = rng.choice(rows, size=cells_per_donor, replace=False)
            genes, expression, meta = build_profiles(
                atlas.rows(chosen, layer=layer),
                gene_names,
                np.array([name] * len(chosen)),
                np.array([donor_id] * len(chosen)),
                vocabulary,
                cell_types=[name],
                k=k,
                seed=seed,
                target_total=10000.0,
            )
            if genes_out is None:
                genes_out = genes
            elif genes != genes_out:
                raise SystemExit("gene lists differ between cell types")
            meta["profile_id"] = [f"{name}__{donor_id}__{i}" for i in range(len(meta))]
            expressions.append(expression)
            metas.append(meta)

    atlas.close()

    meta_all = pd.concat(metas).reset_index(drop=True)
    expression_all = np.vstack(expressions)
    keep: list[int] = []
    for name in CELL_TYPES:
        first_pools = meta_all[(meta_all.cell_type == name) & meta_all.profile_id.str.endswith("__0")]
        keep += first_pools.index[:profiles_per_type].tolist()
    meta_final = meta_all.loc[keep].reset_index(drop=True)
    expression_final = expression_all[keep]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "profiles_expr.npz", genes=np.array(genes_out), expression=expression_final)
    meta_final.to_csv(out_dir / "profiles.csv", index=False)
    print(f"\n{len(meta_final)} profiles written to {out_dir}")
    print(meta_final.to_string(index=False))
    return out_dir


def load_model_with_adapter(base_model_id: str, adapter_path: str | None):
    """Load model, optionally with LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id, device_map="auto", dtype=torch.bfloat16
    ).eval()

    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        model.eval()
        print(f"Loaded adapter from {adapter_path}")

    return model, tokenizer


def pick_silent_gene(genes: list[str], expression: np.ndarray, meta: pd.DataFrame,
                     cell_type: str, exclude: set[str]) -> str:
    """A vocabulary gene with no counts in any profile of this cell type."""
    rows = np.flatnonzero(meta["cell_type"].to_numpy() == cell_type)
    silent = [g for i, g in enumerate(genes) if g not in exclude and expression[rows, i].max() == 0]
    if not silent:
        raise ValueError(f"no silent gene available for {cell_type}")
    return sorted(silent)[0]


def scramble_smiles(smiles: str, seed: int) -> str:
    """Character order shuffled; a different string, not a different molecule."""
    import random
    characters = list(smiles)
    random.Random(seed).shuffle(characters)
    return "".join(characters)


def generate_predictions(model, tokenizer, profiles_dir: Path, perturbations_csv: Path,
                          kg_path: Path, seeds: tuple = (0, 1, 2),
                          max_new_tokens: int = 2200) -> list[dict]:
    """Generate predictions for all (profile, perturbation, seed) combos."""
    sys.path.insert(0, "/src")
    from neurocell import prompts
    from neurocell.parse import parse_output, gene_vocabulary_from_added_tokens

    # Load profiles
    bundle = np.load(profiles_dir / "profiles_expr.npz", allow_pickle=False)
    genes = list(bundle["genes"])
    expression = bundle["expression"]
    meta = pd.read_csv(profiles_dir / "profiles.csv", dtype={"donor_id": str})

    # Load perturbations
    perturbations = pd.read_csv(perturbations_csv, dtype=str, keep_default_na=False)

    # Load kg sentences
    kg = json.loads(kg_path.read_text())

    vocabulary = gene_vocabulary_from_added_tokens(tokenizer.get_added_vocab())
    stop_ids = [tokenizer.eos_token_id]
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot is not None:
        stop_ids.append(eot)
    stop_ids = [i for i in stop_ids if i is not None]

    # Real targets (non-negative-control) for silent gene exclusion
    real_targets = {
        t for t in perturbations.loc[perturbations["role"] != "negative_control", "target"] if t
    }

    import torch
    results = []

    for idx, row in meta.iterrows():
        expr = expression[idx]
        source = prompts.top_genes(expr, genes)
        profile_id = row["profile_id"]
        cell_type = row["cell_type"]

        for pert in perturbations.itertuples():
            # Build perturbation text (same logic as original runner.py)
            if pert.type == "knockdown":
                if pert.target == "__SILENT__":
                    target = pick_silent_gene(genes, expression, meta, cell_type, real_targets)
                else:
                    target = pert.target
                if target in kg:
                    ptext = prompts.knockdown_text(target, kg)
                else:
                    ptext = f"Gene knockdown: {target}"
            elif pert.type == "cytokine":
                ptext = prompts.cytokine_text(pert.target, kg)
            elif pert.type == "drug":
                conc = float(pert.concentration_um) if pert.concentration_um else 1.0
                ptext = prompts.drug_text(pert.name, pert.smiles, conc)
            elif pert.type == "scrambled_smiles":
                parent_id = pert.perturbation_id.replace("_scrambled", "")
                parent = perturbations[perturbations["perturbation_id"] == parent_id].iloc[0]
                scrambled = scramble_smiles(parent["smiles"], 0)
                conc = float(pert.concentration_um) if pert.concentration_um else 1.0
                ptext = prompts.drug_text(pert.name, scrambled, conc)
            else:
                ptext = pert.name

            body = prompts.build_prompt("unconditioned", ptext, source)
            prompt_text = prompts.wrap_prompt(body)
            input_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            input_tensor = torch.tensor([input_ids], device=model.device)

            for seed in seeds:
                torch.manual_seed(seed)
                with torch.no_grad():
                    output = model.generate(
                        input_tensor,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=stop_ids,
                    )
                generated = output[0][len(input_ids):]
                text = tokenizer.decode(generated, skip_special_tokens=True)
                parsed = parse_output(text, vocabulary)

                results.append({
                    "profile_id": profile_id,
                    "cell_type": cell_type,
                    "donor_id": str(row["donor_id"]),
                    "perturbation_id": pert.perturbation_id,
                    "perturbation_type": pert.type,
                    "role": pert.role,
                    "seed": seed,
                    "output_text": text[:5000],
                    "n_up": len(parsed.up),
                    "n_down": len(parsed.down),
                    "n_invalid": parsed.n_invalid,
                    "up_genes": ",".join(parsed.up[:1000]),
                    "down_genes": ",".join(parsed.down[:1000]),
                })
                print(f"  {profile_id} / {pert.perturbation_id} / seed={seed}: {len(parsed.up)} up, {len(parsed.down)} down")

    return results


def compute_metrics(results: list[dict]) -> dict:
    """Compute comparison metrics from generation results."""
    df = pd.DataFrame(results)

    def gene_set(row, direction="up"):
        col = "up_genes" if direction == "up" else "down_genes"
        return set(str(row[col]).split(",")) - {"", "nan"}

    def overlap(a: set, b: set, top_n: int = 500) -> float:
        if not a or not b:
            return 0.0
        a = set(list(a)[:top_n])
        b = set(list(b)[:top_n])
        union = a | b
        return len(a & b) / len(union) if union else 0.0

    metrics = {}

    # Repeat agreement: same profile+perturbation, different seeds
    repeat_overlaps = []
    for (pid, pert), group in df.groupby(["profile_id", "perturbation_id"]):
        if len(group) < 2:
            continue
        gene_sets = [gene_set(r) for _, r in group.iterrows()]
        for i in range(len(gene_sets)):
            for j in range(i + 1, len(gene_sets)):
                repeat_overlaps.append(overlap(gene_sets[i], gene_sets[j]))
    metrics["repeat_agreement"] = float(np.mean(repeat_overlaps)) if repeat_overlaps else 0.0

    # Perturbation specificity: different perturbations, same profile
    spec_overlaps = []
    for pid, group in df.groupby("profile_id"):
        perts = group["perturbation_id"].unique()
        for i, p1 in enumerate(perts):
            for p2 in perts[i + 1:]:
                g1 = group[group["perturbation_id"] == p1].iloc[0]
                g2 = group[group["perturbation_id"] == p2].iloc[0]
                spec_overlaps.append(overlap(gene_set(g1), gene_set(g2)))
    metrics["perturbation_specificity"] = float(np.mean(spec_overlaps)) if spec_overlaps else 0.0

    # Knockdown vs negative control
    kd_vs_null = []
    for pid, group in df.groupby("profile_id"):
        null = group[group["perturbation_id"] == "kd_silent"]
        kds = group[group["perturbation_id"].isin(["kd_CHD8", "kd_SCN2A"])]
        if len(null) == 0 or len(kds) == 0:
            continue
        null_genes = gene_set(null.iloc[0])
        for _, kd_row in kds.iterrows():
            kd_vs_null.append(overlap(gene_set(kd_row), null_genes))
    metrics["knockdown_vs_null"] = float(np.mean(kd_vs_null)) if kd_vs_null else 0.0

    # IFNG response: check for textbook interferon genes
    ifng_genes = df[df["perturbation_id"] == "cy_IFNG"]
    textbook = {"CXCL9", "CXCL10", "GBP1", "GBP4", "GBP5", "IFITM1", "IFITM3",
                "IFI6", "STAT1", "IDO1", "TNFSF10", "WARS1", "SERPING1", "ISG15",
                "IFIT1", "IFIT3", "CD274"}
    ifng_hits = []
    for _, row in ifng_genes.iterrows():
        up = gene_set(row)
        ifng_hits.append(len(up & textbook))
    metrics["ifng_textbook_genes"] = float(np.mean(ifng_hits)) if ifng_hits else 0.0

    # Valid token share
    total_up = df["n_up"].sum()
    total_invalid = df["n_invalid"].sum()
    metrics["valid_token_share"] = float(total_up / (total_up + total_invalid)) if (total_up + total_invalid) > 0 else 0.0

    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atlas", type=Path, required=True)
    p.add_argument("--kg", type=Path, required=True)
    p.add_argument("--perturbations", type=Path, required=True)
    p.add_argument("--profiles-dir", type=Path, required=True)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-id", type=str, default="google/cellgemma-e4b")
    p.add_argument("--skip-profile-build", action="store_true")
    args = p.parse_args()

    # Build profiles if needed
    if not args.skip_profile_build:
        build_pilot_profiles(args.atlas, args.kg, args.profiles_dir)

    # Run released model
    print("=== Released model ===")
    model, tokenizer = load_model_with_adapter(args.model_id, None)
    released_results = generate_predictions(
        model, tokenizer, args.profiles_dir, args.perturbations, args.kg
    )
    released_metrics = compute_metrics(released_results)
    print(f"Released metrics: {json.dumps(released_metrics, indent=2)}")
    del model
    import torch
    torch.cuda.empty_cache()

    # Run fine-tuned model
    if args.adapter_path:
        print("=== Fine-tuned model ===")
        model, tokenizer = load_model_with_adapter(args.model_id, args.adapter_path)
        finetuned_results = generate_predictions(
            model, tokenizer, args.profiles_dir, args.perturbations, args.kg
        )
        finetuned_metrics = compute_metrics(finetuned_results)
        print(f"Fine-tuned metrics: {json.dumps(finetuned_metrics, indent=2)}")
    else:
        finetuned_results = []
        finetuned_metrics = {}

    # Save results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    comparison = {
        "released": released_metrics,
        "finetuned": finetuned_metrics,
    }
    args.output.write_text(json.dumps(comparison, indent=2))

    # Save raw generations
    pd.DataFrame(released_results).to_csv(
        args.output.with_suffix(".released.csv"), index=False
    )
    if finetuned_results:
        pd.DataFrame(finetuned_results).to_csv(
            args.output.with_suffix(".finetuned.csv"), index=False
        )

    print(f"\n=== Comparison ===")
    print(f"{'Metric':<30} {'Released':>10} {'Fine-tuned':>10}")
    for key in released_metrics:
        r = released_metrics.get(key, 0)
        f = finetuned_metrics.get(key, 0)
        print(f"{key:<30} {r:>10.4f} {f:>10.4f}")


if __name__ == "__main__":
    main()
