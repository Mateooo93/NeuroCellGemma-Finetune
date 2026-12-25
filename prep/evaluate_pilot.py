"""Evaluate fine-tuned vs released CellGemma on pilot brain cell profiles.

Builds the 6 pilot profiles from the Velmeshev 2023 atlas, runs both models
(released base + fine-tuned LoRA adapter) on the same profiles/perturbations/
seeds in the unconditioned regime, and computes comparison metrics.

Pilot profiles (from pilot_generations.csv):
  excitatory_neuron: donors 4396, RL1612
  inhibitory_neuron: donors 4396, RL2122
  microglia: donors RL2105, RL2128

Perturbations (from config/pilot_perturbations.csv):
  kd_CHD8, kd_SCN2A, kd_MYC, cy_IFNG, dr_metyrosine, dr_methylphenidate,
  dr_fluoxetine, dr_fluoxetine_scrambled, kd_silent

Usage on Modal:
    modal run infra/modal_finetune.py::evaluate --adapter-path /runs/combined_v3_final/adapter
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Pilot profile definitions (cell_type, donor_id)
PILOT_PROFILES = [
    ("excitatory_neuron", "4396"),
    ("excitatory_neuron", "RL1612"),
    ("inhibitory_neuron", "4396"),
    ("inhibitory_neuron", "RL2122"),
    ("microglia", "RL2105"),
    ("microglia", "RL2128"),
]

# Map our cell type names to atlas cell type values
CELLTYPE_MAP = {
    "excitatory_neuron": ["Excitatory neuron", "excitatory_neuron", "ExN", "glutamatergic"],
    "inhibitory_neuron": ["Inhibitory neuron", "inhibitory_neuron", "InN", "GABAergic", "interneuron"],
    "microglia": ["Microglia", "microglia", "Microglial cell"],
}


def build_pilot_profiles(atlas_path: Path, kg_path: Path, out_dir: Path,
                          k: int = 20, target_total: float = 10000.0):
    """Build the 6 pilot profiles from the Velmeshev atlas."""
    sys.path.insert(0, "/src")
    from neurocell.inputs import build_profiles
    import scanpy as sc

    kg = json.loads(kg_path.read_text())
    vocab = set(kg.keys())

    print(f"Loading atlas: {atlas_path}")
    adata = sc.read_h5ad(atlas_path)
    print(f"Atlas: {adata.n_obs} cells x {adata.n_vars} genes")
    print(f"obs columns: {list(adata.obs.columns)[:20]}")

    # Auto-detect columns
    obs_cols = list(adata.obs.columns)
    celltype_col = None
    donor_col = None
    for col in obs_cols:
        col_lower = col.lower()
        if any(x in col_lower for x in ["cell_type", "celltype", "cluster", "annotation"]):
            if celltype_col is None:
                celltype_col = col
        if any(x in col_lower for x in ["donor", "individual", "sample_id", "patient"]):
            if donor_col is None:
                donor_col = col

    print(f"Using celltype_col={celltype_col}, donor_col={donor_col}")

    if celltype_col is None or donor_col is None:
        raise ValueError(f"Could not auto-detect columns. Available: {obs_cols}")

    # Show unique values to help debug
    print(f"Unique cell types: {adata.obs[celltype_col].unique()[:20]}")
    print(f"Unique donors (sample): {adata.obs[donor_col].unique()[:20]}")

    # Build mask for pilot cells
    ct_values = adata.obs[celltype_col].astype(str).values
    dn_values = adata.obs[donor_col].astype(str).values

    pilot_mask = np.zeros(adata.n_obs, dtype=bool)
    mapped_ct = np.array(ct_values, dtype=object)

    for our_name, donor_id in PILOT_PROFILES:
        atlas_names = CELLTYPE_MAP.get(our_name, [our_name])
        ct_match = np.isin(ct_values, atlas_names)
        dn_match = dn_values == str(donor_id)
        match = ct_match & dn_match
        n = match.sum()
        print(f"  {our_name}/{donor_id}: {n} cells (atlas names: {atlas_names})")
        if n > 0:
            pilot_mask |= match
            mapped_ct[ct_match] = our_name

    n_pilot = pilot_mask.sum()
    print(f"Total pilot cells: {n_pilot}")
    if n_pilot == 0:
        raise ValueError("No pilot cells found. Check CELLTYPE_MAP and donor IDs.")

    # Subset to pilot cells only
    adata_pilot = adata[pilot_mask]
    X = adata_pilot.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    genes = [str(g).upper() for g in adata_pilot.var_names]
    ct_arr = mapped_ct[pilot_mask]
    dn_arr = dn_values[pilot_mask]

    # Build profiles
    names, expr, meta = build_profiles(
        X, genes, ct_arr, dn_arr, vocab,
        k=k, target_total=target_total,
    )

    print(f"Built {expr.shape[0]} profiles x {expr.shape[1]} genes")
    print(meta.to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "profiles_expr.npz", genes=np.array(names), expression=expr)
    meta.to_csv(out_dir / "profiles.csv", index=False)
    print(f"Saved to {out_dir}")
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

    import torch
    results = []

    for idx, row in meta.iterrows():
        expr = expression[idx]
        source = prompts.top_genes(expr, genes)
        profile_id = row["profile_id"]

        for pert in perturbations.itertuples():
            # Build perturbation text
            if pert.type == "knockdown":
                target = pert.target if pert.target != "__SILENT__" else "MYC"
                if target in kg:
                    ptext = prompts.knockdown_text(target, kg)
                else:
                    ptext = f"Gene knockdown: {target}"
            elif pert.type == "cytokine":
                ptext = prompts.cytokine_text(pert.target, kg)
            elif pert.type in ("drug", "scrambled_smiles"):
                conc = float(pert.concentration_um) if pert.concentration_um else 1.0
                ptext = prompts.drug_text(pert.name, pert.smiles, conc)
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
                    "cell_type": row["cell_type"],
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
