"""Bounded paired generation audit. Keep full-response and residual scores separate."""
import csv
import hashlib
import itertools
import json
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import mean

from neurocell import prompts
from neurocell.generate import DEFAULT_MAX_NEW_TOKENS, stop_token_ids
from neurocell.metrics import jaccard
from neurocell.parse import parse_output
from neurocell.runner import scramble_smiles
from prep.score_pairs import top

K = 50
MODELS = ("base", "v3", "astra")
SEEDS = (0, 1)


def _context(r):
    # A study ID or cell type alone cannot establish that the source was identical.
    return (r["dataset"], r["context"], r["donor"], r["source"])


def _order(r):
    key = [r[k] for k in ("dataset", "context", "perturbation", "profile_id")]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def _controls(r, tokenizer, kg, config):
    with config.open() as f:
        specs = {s["perturbation_id"]: s for s in csv.DictReader(f)}
    drug = specs["dr_fluoxetine"]
    scrambled = specs["dr_fluoxetine_scrambled"]
    shuffled = scramble_smiles(drug["smiles"], 0)
    if not shuffled or shuffled == drug["smiles"]:
        raise ValueError("Invalid scrambled SMILES")
    descriptions = {
        "silent": prompts.knockdown_text(r["silent_gene"], kg),
        "scrambled": prompts.drug_text(scrambled["name"], shuffled, float(scrambled["concentration_um"])),
        "fluoxetine": prompts.drug_text(drug["name"], drug["smiles"], float(drug["concentration_um"])),
    }
    for role, description in descriptions.items():
        prompt = prompts.wrap_prompt(prompts.build_prompt("unconditioned", description, r["source"]))
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        yield dict(r, role=role, perturbation=role, input_ids=ids, n_prompt_tokens=len(ids),
                   measured="", mean_prediction="", v3_seen=None, kind="control", split="control")


def select(rows, tokenizer, kg, config=Path("/root/config/pilot_perturbations.csv")):
    """Choose from metadata only, before seeing predictions or measured rankings."""
    eligible = sorted((r for r in rows if r["regime"] == "unconditioned"
                       and r["split"] in ("test", "donor", "replicate", "both")), key=_order)
    groups = defaultdict(dict)
    for r in eligible:
        if r["split"] == "test" and not r["v3_seen"] and r["kind"] == "knockdown":
            groups[_context(r)].setdefault(r["perturbation"], r)
    selected, studies, targets = [], set(), set()
    # Four distinct targets per source where available. Prioritize study diversity.
    for _ in range(3):
        groups = {k: v for k, v in groups.items() if len(v) >= 2}
        if not groups:
            break
        key = max(groups, key=lambda x: (x[0] not in studies, len(set(groups[x]) - targets), len(groups[x])))
        by_gene = groups.pop(key)
        chosen = sorted(by_gene.values(), key=lambda r: r["perturbation"] in targets)[:4]
        if chosen[0]["silent_gene"] in by_gene:
            raise ValueError("Negative-control gene overlaps a test target")
        studies.add(key[0])
        targets.update(r["perturbation"] for r in chosen)
        selected.extend(dict(r, role="test_kd") for r in chosen)
        selected.extend(_controls(chosen[0], tokenizer, kg, config))

    for role, limit in (("tnf", 2), ("donor", 4), ("replicate", 4)):
        if role == "tnf":
            pool = [r for r in eligible if r["perturbation"] == "TNF"
                    and not r["v3_seen"] and r["split"] in ("test", "both")]
        else:
            pool = [r for r in eligible if r["split"] == role]
        # Include IFNG and SCN2A when present. Then favor distinct datasets and targets.
        seen, datasets = set(), set()
        def priority(r):
            gene = r["perturbation"]
            return (gene in ("IFNG", "SCN2A") and gene not in seen,
                    r["dataset"] not in datasets, gene not in seen,
                    gene == "SCN2A" and r["dataset"] == "GSE292644")

        for _ in range(min(limit, len(pool))):
            row = max(pool, key=priority)
            pool.remove(row)
            seen.add(row["perturbation"])
            datasets.add(row["dataset"])
            selected.append(dict(row, role=role))
    return selected


def _sample(model, tok, batch, seed, vocab, deadline, *, k=K, max_tokens=DEFAULT_MAX_NEW_TOKENS):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    prompts_only = [list(r["input_ids"][:r["n_prompt_tokens"]]) for r in batch]
    width = max(map(len, prompts_only))
    inputs = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts_only], device=model.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts_only], device=model.device)

    keep_sampling = torch.zeros(len(batch), dtype=torch.bool, device=model.device)

    class StopAtK(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if time.time() >= deadline:
                raise TimeoutError("V Astra generation budget reached")
            if (input_ids.shape[1] - width) % 16:
                return keep_sampling
            texts = tok.batch_decode(input_ids[:, width:].tolist(), skip_special_tokens=True)
            # Omit the last word as it may still be under construction.
            done = [len(top(" ".join(t.split()[:-1]), vocab, k)) >= k for t in texts]
            return torch.tensor(done, device=input_ids.device)

    torch.manual_seed(seed)
    with torch.inference_mode():
        output = model.generate(
            input_ids=inputs, attention_mask=mask, max_new_tokens=max_tokens,
            do_sample=True, temperature=0.7, use_cache=True, pad_token_id=tok.pad_token_id,
            eos_token_id=stop_token_ids(tok), stopping_criteria=StoppingCriteriaList([StopAtK()]),
        )
    return tok.batch_decode(output[:, width:].tolist(), skip_special_tokens=True)


def _prediction(text, vocab):
    valid, count, genes = 0, 0, {}
    for word in text.split():
        count += 1
        parsed = parse_output(word, vocab).signed_tokens()
        if parsed:
            valid += 1
            genes.setdefault(parsed[0][1:], parsed[0])
        if len(genes) == K:
            break
    return set(genes.values()), valid / max(count, 1)


def _average(values):
    return mean(values) if values else None


def summarize(jobs, generations, vocab):
    """Report only fully paired predictions. Short lists pay the full denominator."""
    results = {}
    for name in MODELS:
        groups, context = defaultdict(lambda: defaultdict(list)), defaultdict(list)
        for i, job in enumerate(jobs):
            role, gene = job["role"], job["perturbation"]
            context[_context(job)].append(i)
            truth = top(job["measured"], vocab, K)
            baseline = top(job["mean_prediction"], vocab, K)
            if job["split"] != "control" and len(truth) < K:
                raise ValueError("Insufficient measured genes")
            for seed in SEEDS:
                pred, valid = _prediction(generations[name, i, seed], vocab)
                groups[role][gene].append((pred, valid, len(pred & truth) / K,
                                           len(baseline & truth) / K if baseline else None))
        metrics = {}
        for role, by_gene in groups.items():
            items = list(itertools.chain.from_iterable(by_gene.values()))
            repeats = [jaccard(a[0], b[0]) for a, b in zip(items[::2], items[1::2])]
            metrics[role] = dict(prompts=len(items) // len(SEEDS), targets=len(by_gene),
                                 repeat_jaccard=mean(repeats), short_rate=mean(int(len(x[0]) < K) for x in items),
                                 valid_share=mean(x[1] for x in items))
            if role in ("silent", "scrambled", "fluoxetine"):
                continue
            precision = {g: mean(v[2] for v in group) for g, group in by_gene.items()}
            paired = [[x for x in group if x[3] is not None] for group in by_gene.values()]
            paired = [group for group in paired if group]
            metrics[role].update(
                macro_precision=mean(precision.values()), per_target=precision,
                mean_baseline_prompts=sum(map(len, paired)) // len(SEEDS),
                mean_baseline_precision=_average([mean(x[3] for x in g) for g in paired]),
                matched_model_precision=_average([mean(x[2] for x in g) for g in paired]),
                up_share=_average([int(t.startswith("+")) for x in items for t in x[0]]),
            )
        overlaps, margins = defaultdict(list), []
        for indices in context.values():
            sets = {i: [_prediction(generations[name, i, s], vocab)[0] for s in SEEDS] for i in indices}
            kds = [i for i in indices if jobs[i]["role"] == "test_kd"]
            for i, j in itertools.combinations(indices, 2):
                roles = sorted([jobs[i]["role"], jobs[j]["role"]])
                if roles in [["test_kd", "test_kd"], ["silent", "test_kd"], ["scrambled", "test_kd"],
                             ["fluoxetine", "scrambled"]]:
                    overlaps["_vs_".join(roles)].extend(jaccard(a, b) for a in sets[i] for b in sets[j])
            # Generic responses can achieve high precision. Compare to the wrong target on this same source.
            truth = {i: top(jobs[i]["measured"], vocab, K) for i in kds}
            for i, j in itertools.permutations(kds, 2):
                margins.extend((len(p & truth[i]) - len(p & truth[j])) / K for p in sets[i])
        metrics["jaccard"] = {key: mean(values) for key, values in overlaps.items()}
        metrics["correct_minus_swapped_precision"] = _average(margins)
        results[name] = metrics
    return results


def evaluate(model, tokenizer, rows, kg, out: Path, deadline: float):
    """Audit the final selected adapter once. No model selection or automatic promotion here."""
    jobs = select(rows, tokenizer, kg)
    vocab, generations = set(kg), {}
    report = dict(k=K, seeds=SEEDS, regime="unconditioned", planned_prompts=len(jobs),
                  max_new_tokens=DEFAULT_MAX_NEW_TOKENS, temperature=0.7,
                  complete=False, status="no eligible comparisons")
    model.eval()
    try:
        with (out / "generations.jsonl").open("w") as f:
            for start in range(0, len(jobs), 6):
                batch = jobs[start:start + 6]
                for seed in SEEDS:
                    for name in MODELS:
                        if time.time() >= deadline:
                            raise TimeoutError("V Astra generation budget reached")
                        model.set_adapter("v3" if name == "v3" else "default")
                        model.eval()
                        with model.disable_adapter() if name == "base" else nullcontext():
                            texts = _sample(model, tokenizer, batch, seed, vocab, deadline)
                        for i, (job, text) in enumerate(zip(batch, texts, strict=True), start):
                            generations[name, i, seed] = text
                            row = {k: job[k] for k in ("dataset", "context", "donor", "profile_id", "split", "role",
                                    "perturbation", "v3_seen", "measured", "mean_prediction", "silent_gene")}
                            row.update(model=name, job=i, seed=seed, text=text,
                                       prompt_ids=job["input_ids"][:job["n_prompt_tokens"]])
                            f.write(json.dumps(row) + "\n")
                        f.flush()
                print("Paired evaluation prompts", start + len(batch), "/", len(jobs), flush=True)
        if jobs:
            report["metrics"] = summarize(jobs, generations, vocab)
            report["complete"] = {"test_kd", "replicate", "donor"} <= {r["role"] for r in jobs}
            report["status"] = "paired screen" if report["complete"] else "missing comparison strata"
    except TimeoutError:
        report["status"] = "deadline reached, partial generations only"
    finally:
        model.set_adapter("default")
        report["generations"] = len(generations)
        (out / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report
