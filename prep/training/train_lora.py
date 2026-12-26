"""LoRA fine-tuning for CellGemma on neural perturbation data.

Supports multi-perturbation training with perturbation-balanced sampling.
Each perturbation contributes equally to training regardless of example count.

    python prep/training/train_lora.py \
        --examples data/processed/examples_combined.jsonl \
        --out runs/scn2a_v1 \
        --epochs 2 --learning-rate 1e-4 --rank 16
"""
import argparse
import hashlib
import json
from pathlib import Path

EXCLUDED_DONORS = {"4396", "RL1612", "RL2122", "RL2128", "RL2105"}


def validate_record(r):
    """Check one example record for structural validity."""
    n, ids = r["n_prompt_tokens"], r["input_ids"]
    if not (0 < n < len(ids) and all(type(i) is int and i >= 0 for i in ids)
            and r["labels"] == [-100] * n + ids[n:]):
        raise ValueError("Invalid target or label mask")
    if r["donor"] in EXCLUDED_DONORS:
        raise ValueError(f"Excluded pilot donor: {r['donor']}")


def partitions(rows):
    """Group examples by split and validate no leakage.

    Split semantics:
    - train: seen donor + seen perturbation (identical prompt)
    - donor: held-out donor + seen perturbation
    - perturbation: seen donor + held-out perturbation (different prompt)
    - both: held-out donor + held-out perturbation
    - dose_transfer: same perturbation text, different dose/strength target
      (e.g. SCN2A KO train vs SCN2A G1744X eval). NOT generalization to
      unseen perturbations — measures dose-response transfer only.
    - replicate: held-out replicate of same donor+cell_type (not donor transfer)
    """
    VALID_SPLITS = ("train", "donor", "perturbation", "both", "dose_transfer", "replicate")
    groups = {s: [] for s in VALID_SPLITS}
    for r in rows:
        validate_record(r)
        split = r.get("split", "train")
        if split not in groups:
            raise ValueError(f"Unknown split: {split}")
        groups[split].append(r)

    if not groups["train"]:
        raise ValueError("No training examples")

    # STRICT perturbation-level leakage: no perturbation string may appear in
    # both train and perturbation/both splits. The prompt text is derived from
    # the perturbation name, so same perturbation = same prompt = leakage.
    train_perts = {r["perturbation"] for r in groups["train"]}
    # The perturbation-only split also denotes a seen donor.
    train_donors = {r["donor"] for s in ("train", "perturbation") for r in groups[s]}

    for split_name in ("perturbation", "both"):
        for r in groups[split_name]:
            if r["perturbation"] in train_perts:
                raise ValueError(
                    f"Perturbation leakage: '{r['perturbation']}' in both train and {split_name}. "
                    f"Same perturbation produces identical prompt text."
                )

    for split_name in ("donor", "both"):
        for r in groups[split_name]:
            if r["donor"] in train_donors:
                raise ValueError(
                    f"Donor leakage: '{r['donor']}' in seen and held-out donor splits"
                )

    # dose_transfer and replicate are informational splits — they share
    # perturbations/donors with train by design. No leakage check needed,
    # but they must NEVER be reported as unseen-perturbation or unseen-donor
    # generalization.
    return groups


def balance_by_perturbation(rows, seed=42):
    """Oversample underrepresented perturbations so each contributes equally.

    Returns a new list where each perturbation has approximately the same
    number of examples as the most-represented perturbation.
    """
    import random

    by_pert = {}
    for r in rows:
        by_pert.setdefault(r["perturbation"], []).append(r)

    counts = {p: len(examples) for p, examples in by_pert.items()}
    max_count = max(counts.values())
    rng = random.Random(seed)

    balanced = []
    for pert, examples in sorted(by_pert.items()):
        n = len(examples)
        # How many total examples this perturbation should have
        target = max_count
        # Keep all original examples
        balanced.extend(examples)
        # Oversample the remainder with replacement
        needed = target - n
        if needed > 0:
            balanced.extend(rng.choices(examples, k=needed))

    rng.shuffle(balanced)
    return balanced


def attach(model, rank):
    from peft import LoraConfig, get_peft_model
    model.config.use_cache = False
    model.enable_input_require_grads()
    return get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                        "up_proj", "down_proj"]))


def load_with_warm_start(model, init_from, rank):
    """Load a previous LoRA adapter, merge into base, attach fresh adapter.

    This allows changing LoRA rank between runs (e.g., V3 rank 16 → V4 rank 32).
    The previous adapter's weights are merged into the base model, then a new
    adapter with the specified rank is attached on top.
    """
    from peft import PeftModel
    print(f"Warm start: loading adapter from {init_from}")
    model = PeftModel.from_pretrained(model, str(init_from))
    print("Merging previous adapter into base weights...")
    model = model.merge_and_unload()
    print(f"Attaching fresh LoRA adapter (rank={rank})...")
    return attach(model, rank)


def run(args, model=None):
    import torch
    from transformers import (AutoModelForCausalLM, Trainer, TrainingArguments,
                              set_seed)
    from transformers.trainer_utils import get_last_checkpoint

    raw = args.examples.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    groups = partitions(rows)

    train_rows = groups["train"]
    n_perturbations = len({r["perturbation"] for r in train_rows})
    print(f"Training on {len(train_rows)} examples, {n_perturbations} perturbations")

    if args.balance and n_perturbations > 1:
        train_rows = balance_by_perturbation(train_rows, seed=42)
        print(f"After balancing: {len(train_rows)} examples")

    cpu_test = model is not None
    set_seed(42)
    if not cpu_test:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requires a bfloat16 GPU")
        model = AutoModelForCausalLM.from_pretrained(
            "google/cellgemma-e4b", dtype=torch.bfloat16)

    init_from = getattr(args, "init_from", None)
    info = dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        rank=args.rank, lr=args.learning_rate,
        revision=getattr(model.config, "_commit_hash", None),
        seed=42, epochs=args.epochs,
        n_examples=len(train_rows),
        n_perturbations=n_perturbations,
        balanced=args.balance,
        init_from=str(init_from) if init_from else None,
        gpu="test" if cpu_test else torch.cuda.get_device_name(),
    )
    if init_from:
        model = load_with_warm_start(model, init_from, args.rank)
    else:
        model = attach(model, args.rank)
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = args.out / "experiment.json"
    checkpoint = get_last_checkpoint(str(args.out))
    if any(args.out.iterdir()) and not (
        args.resume and checkpoint and metadata.exists()
        and json.loads(metadata.read_text()) == info
    ):
        raise ValueError("Use a fresh output directory or resume a matching checkpoint")
    metadata.write_text(json.dumps(info, indent=2))

    def tensors(data):
        return [{k: r[k] for k in ("input_ids", "labels")} for r in data]

    eval_dict = {}
    for s in ("donor", "perturbation", "both", "dose_transfer", "replicate"):
        if groups[s]:
            eval_dict[s] = tensors(groups[s])

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out),
            learning_rate=args.learning_rate,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation,
            lr_scheduler_type="cosine",
            bf16=not cpu_test,
            use_cpu=cpu_test,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            save_strategy="epoch",
            save_total_limit=2,
            eval_strategy="epoch" if eval_dict else "no",
            prediction_loss_only=True,
            logging_steps=1,
            logging_nan_inf_filter=False,
            report_to="none",
            seed=42,
        ),
        train_dataset=tensors(train_rows),
        eval_dataset=eval_dict if eval_dict else None,
    )

    first = next(iter(trainer.get_train_dataloader()))
    with torch.no_grad():
        loss = trainer.model(**first).loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite initial loss")
        print("Initial loss", loss.item())

    result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(args.out / "adapter"))
    trainer.save_metrics("train", result.metrics)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--gradient-accumulation", type=int, default=8)
    p.add_argument("--balance", action="store_true", default=True,
                   help="Balance examples across perturbations (default: True)")
    p.add_argument("--no-balance", dest="balance", action="store_false")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-from", type=Path, default=None,
                   help="Warm start: merge adapter from this path into base, "
                        "then attach fresh LoRA with --rank. Allows rank changes.")
    run(p.parse_args())
