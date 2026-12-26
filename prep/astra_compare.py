"""Full three-way evaluation with deterministic selection and resumable matched batches."""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from neurocell import runner
from neurocell.generate import DEFAULT_MAX_NEW_TOKENS
from neurocell.metrics import jaccard
from neurocell.parse import parse_output
from prep.astra_data import MODEL, REV
from prep.astra_eval import MODELS, _sample
from prep.astra_train import validate

SEEDS = (0, 1, 2)
SPLITS = {"test", "both", "replicate", "donor"}
PILOT = {
    "kd_CHD8", "kd_SCN2A", "kd_MYC", "cy_IFNG", "dr_fluoxetine",
    "dr_fluoxetine_scrambled", "dr_metyrosine", "dr_methylphenidate", "kd_silent",
}
IFNG = set("CXCL9 CXCL10 GBP1 GBP4 GBP5 IFITM1 IFITM3 IFI6 STAT1 IDO1 TNFSF10 WARS1 "
           "SERPING1 ISG15 IFIT1 IFIT3 CD274".split())
PILOT_HASHES = {
    "profiles.csv": "bb94bd6e63b0f240bb6bf194619a4cbc6718ac1cffdab545fb56f67a72b78cf4",
    "profiles_expr.npz": "f30e2e30cd4a317baf989a827e9b8726ba55ced5aa8a082a50591d40655e5f5f",
}
V3 = "b5e5056be22a987ad9cdda3c02e12af7eea77580570b340e829e3a6192f65e7c"
DATA = "4b6f6045ba5141b1c5b736f451c1a9e82b24ebe2cc31298f77f0ebf4d4b33b3a"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_panel(examples, pilot, csv, tok, kg):
    opener = gzip.open if examples.suffix == ".gz" else open
    with opener(examples, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != DATA or any(sha(pilot/name) != h for name, h in PILOT_HASHES.items()):
        raise ValueError("Unrecognized V Astra build or six-profile pilot")
    with opener(examples, "rb") as f:
        rows = list(map(json.loads, f))
    train = validate(rows)
    excluded = {r["perturbation"] for r in rows if r["split"] in ("train", "dev", "dev_both")}
    trained = {r["perturbation"] for r in train}
    jobs = []
    for r in rows:
        if r["split"] not in SPLITS:
            continue
        if r["split"] in {"test", "both"} and r["perturbation"] in excluded:
            raise ValueError("Training/development target in final test")
        n = r["n_prompt_tokens"]
        if tok.decode(r["input_ids"][n:-1]).split() != r["measured"].split():
            raise ValueError("Label decode mismatch")
        if len(r["measured"].split()) != 200:
            raise ValueError("Invalid measured ranking")
        # Strip the answers before constructing ANY model input.
        fields = ("dataset", "context", "donor", "perturbation", "kind", "regime",
                  "split", "profile_id", "v3_seen", "measured", "mean_prediction")
        jobs.append(dict({k:r[k] for k in fields}, uid=r["profile_id"], cutoff=50,
                         n_prompt_tokens=n, input_ids=r["input_ids"][:n],
                         source_id=fingerprint(r["source"]), astra_seen=r["perturbation"] in trained))
    del rows, train
    genes, x, meta = runner.load_profiles(pilot)
    specs = pd.read_csv(csv, dtype=str, keep_default_na=False)
    if len(meta) != 6 or set(specs.perturbation_id) != PILOT or len(specs) != 9:
        raise ValueError("Expected six profiles and nine perturbations")
    original = runner.build_jobs(genes, x, meta, specs, kg, None, regimes=("unconditioned",), seeds=(0,))
    for j in original:
        ids = tok.encode(j["prompt"], add_special_tokens=False)
        key = j["profile_id"] + "/" + j["perturbation_id"]
        jobs.append(dict(uid=key, cutoff=500, profile_id=j["profile_id"], dataset="pilot",
                         context=j["cell_type"], donor=str(j["donor_id"]), regime=j["regime"],
                         split="pilot", perturbation=j["perturbation_id"], kind=j["perturbation_type"],
                         actual=j["perturbation"], input_ids=ids, n_prompt_tokens=len(ids),
                         measured="", mean_prediction="", v3_seen=None, astra_seen=None))
    if (len(jobs) != 579 or len({j["uid"] for j in jobs}) != len(jobs)
            or len({fingerprint(j["input_ids"]) for j in jobs}) != len(jobs)):
        raise ValueError("Incomplete panel or duplicated prompts")
    if any(len(j["input_ids"])+DEFAULT_MAX_NEW_TOKENS > 16384 for j in jobs):
        raise ValueError("Prompt exceeds model context")
    return jobs


def plan(jobs, size=6):
    # Length buckets are identical across models, interruptions and seeds.
    for cutoff in sorted({j["cutoff"] for j in jobs}):
        rows = sorted((j for j in jobs if j["cutoff"] == cutoff),
                      key=lambda j:(j["n_prompt_tokens"], j["uid"]))
        for start in range(0, len(rows), size):
            for seed in SEEDS:
                yield seed, rows[start:start+size]


def panel_info(jobs):
    primary = [r for r in jobs if primary_kd(r)]
    return dict(prompts=len(jobs), seeds=list(SEEDS), models=list(MODELS),
                generations=len(jobs)*len(SEEDS)*len(MODELS), batches=sum(1 for _ in plan(jobs)),
                primary_prompts=len(primary), primary_targets=len({r["perturbation"] for r in primary}),
                by_split=dict(Counter(r["split"]+"/"+r["regime"] for r in jobs)),
                by_dataset=dict(Counter(r["dataset"] for r in jobs)))


def primary_kd(r):
    return (r["split"] == "test" and r["kind"] == "knockdown" and not r["v3_seen"]
            and not r["astra_seen"] and r["regime"] == "unconditioned")


def weights(runs):
    astra = runs/"v_astra"
    history = [json.loads(line) for line in (astra/"history.jsonl").read_text().splitlines()]
    if not history or history[-1].get("event") != "finished":
        raise RuntimeError("Training is not complete. Refusing to compare a moving checkpoint.")
    selection = json.loads((astra/"selected.json").read_text())
    experiment = json.loads((astra/"experiment.json").read_text())
    if (experiment["revision"] != REV or experiment["dataset"]["sha256"] != DATA
            or not any(e.get("event") == "dev" and e["step"] == selection["step"]
                       and e["score"] == selection["score"] for e in history)):
        raise ValueError("Inconsistent Astra run metadata")
    paths = {"v3":runs/"combined_v3_final/adapter", "astra":astra/"adapter"}
    hashes = {}
    for name, path in paths.items():
        cfg = json.loads((path/"adapter_config.json").read_text())
        if cfg["base_model_name_or_path"] != MODEL or cfg["r"] != {"v3":16,"astra":32}[name]:
            raise ValueError(f"Wrong adapter configuration for {name}")
        hashes[name] = {f:sha(path/f) for f in ("adapter_config.json", "adapter_model.safetensors")}
    if hashes["v3"]["adapter_model.safetensors"] != V3:
        raise ValueError("Wrong V3 weights")
    return paths, dict(hashes=hashes, selected=selection)


def attach_both(base, paths):
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, str(paths["v3"]), adapter_name="v3", is_trainable=False)
    model.load_adapter(str(paths["astra"]), adapter_name="astra", is_trainable=False)
    if set(model.peft_config) != {"v3", "astra"}:
        raise ValueError("Both adapters are required")
    model.config.use_cache = True
    return model.eval()


def sample_three(model, tok, batch, seed, vocab, deadline, max_tokens=DEFAULT_MAX_NEW_TOKENS):
    import torch
    outputs = {}
    try:
        for name in MODELS:
            if time.time() >= deadline:
                raise TimeoutError("Evaluation time limit")
            model.set_adapter("v3" if name == "base" else name)
            model.eval()
            with model.disable_adapter() if name == "base" else nullcontext():
                outputs[name] = _sample(model, tok, batch, seed, vocab, deadline,
                                        k=batch[0]["cutoff"], max_tokens=max_tokens)
        return outputs
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    # Redo ALL models with the same smaller batches. Leave the except block
    # first so the failing frame no longer holds the large tensors.
    torch.cuda.empty_cache()
    mid = len(batch)//2
    halves = [sample_three(model, tok, part, seed, vocab, deadline, max_tokens)
              for part in (batch[:mid],batch[mid:])]
    return {name:halves[0][name]+halves[1][name] for name in MODELS}


def check_manifest(jobs, run_identity, out):
    identity = dict(run_identity, panel=panel_info(jobs), panel_hash=fingerprint(jobs),
                    sampling=dict(max_tokens=DEFAULT_MAX_NEW_TOKENS, temperature=.7, batch=6))
    run_id = fingerprint(identity)
    manifest = out/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Evaluation inputs changed. Refusing to mix different runs.")
    return identity, run_id, manifest


def collect(jobs, run_identity, out, generate, commit, deadline):
    """Persist complete matched batches only. Missing or corrupt shards cannot produce final metrics."""
    out.mkdir(parents=True, exist_ok=True)
    identity, run_id, manifest = check_manifest(jobs, run_identity, out)
    if not manifest.exists():
        save(manifest, identity)
        commit()
    batches = list(plan(jobs))
    results = {}
    for i,(seed, batch) in enumerate(batches):
        uids = [r["uid"] for r in batch]
        path = out/f"batch_{i:04d}.json"
        key = fingerprint([run_id, seed, uids])
        if path.exists():
            stored = json.loads(path.read_text())
            texts = stored["texts"]
            if stored["key"] != key or stored["sha256"] != fingerprint(texts):
                raise ValueError(f"Corrupt or mismatched shard {path.name}")
        else:
            if time.time() >= deadline:
                raise TimeoutError("Time limit reached. Resume with the same inputs.")
            texts = generate(batch, seed)
        if set(texts) != set(MODELS) or any(
            not isinstance(v, list) or len(v) != len(batch) or any(not isinstance(x,str) for x in v)
            for v in texts.values()
        ):
            raise ValueError("Unpaired predictions")
        if not path.exists():
            save(path, dict(key=key, seed=seed, uids=uids, sha256=fingerprint(texts), texts=texts))
            commit()
            print(f"Saved {i+1}/{len(batches)} matched batches", flush=True)
        for name in MODELS:
            for uid, text in zip(uids,texts[name],strict=True):
                results[name,uid,seed] = text
    if len(results) != identity["panel"]["generations"]:
        raise ValueError("Missing or repeated generation IDs")
    return results


def ranked(text, vocab, k):
    """Keep the first valid direction per gene, in order, and count malformed words."""
    words = valid = 0
    genes = {}
    for word in text.split():
        words += 1
        parsed = parse_output(word, vocab).signed_tokens()
        if parsed:
            valid += 1
            genes.setdefault(parsed[0][1:], parsed[0])
        if len(genes) == k:
            break
    return list(genes.values()), valid/max(1,words)


def _mean(values):
    values = list(values)
    return mean(values) if values else None


def repeat(predictions):
    return mean(jaccard(a,b) for a,b in itertools.combinations(predictions,2))


def cross(left, right):
    return mean(jaccard(a,b) for a in left for b in right)


def pilot_metrics(jobs, predictions, cutoff):
    by_profile = defaultdict(dict)
    for job in jobs:
        by_profile[job["profile_id"]][job["perturbation"]] = [
            set(p[:cutoff]) for p in predictions[job["uid"]]]
    detail = {}
    for pid, m in by_profile.items():
        if set(m) != PILOT:
            raise ValueError(f"Incomplete pilot {pid}")
        kd = [m["kd_CHD8"],m["kd_SCN2A"]]
        detail[pid] = dict(
            repeat_jaccard=mean(repeat(ps) for ps in m.values()),
            different_perturbation_jaccard=mean(cross(a,b) for a,b in itertools.combinations(m.values(),2)),
            kd_repeat=mean(repeat(ps) for ps in kd),
            chd8_vs_scn2a=cross(*kd),
            kd_vs_silent=mean(cross(ps,m["kd_silent"]) for ps in kd),
            kd_vs_scrambled=mean(cross(ps,m["dr_fluoxetine_scrambled"]) for ps in kd),
            drug_vs_scrambled=cross(m["dr_fluoxetine"],m["dr_fluoxetine_scrambled"]),
            metyrosine_vs_methylphenidate=cross(m["dr_metyrosine"],m["dr_methylphenidate"]),
            ifng_up_hits=mean(len({g[1:] for g in p if g.startswith("+")} & IFNG) for p in m["cy_IFNG"]),
            short_rate=mean(int(len(p)<cutoff) for ps in m.values() for p in ps))
    return dict(by_profile=detail, average={k:mean(r[k] for r in detail.values())
                                           for k in next(iter(detail.values()))})


def paired_interval(a, b):
    """Paired bootstrap over perturbations, not seeds or cells."""
    if set(a) != set(b) or not a:
        raise ValueError("Unpaired perturbation scores")
    delta = np.array([a[g]-b[g] for g in sorted(a)], dtype=float)
    means = np.random.default_rng(42).choice(delta, size=(4000,len(delta))).mean(axis=1)
    return dict(delta=float(delta.mean()), ci95=np.quantile(means,[.025,.975]).tolist(), targets=len(a))


def summarize(jobs, results, vocab):
    if len(results) != len(jobs)*len(MODELS)*len(SEEDS):
        raise ValueError("Incomplete evaluation")
    pilot = [j for j in jobs if j["split"]=="pilot"]
    measured = [j for j in jobs if j["split"]!="pilot"]
    truth = {j["uid"]:set(ranked(j["measured"],vocab,50)[0]) for j in measured}
    if any(len(x)!=50 for x in truth.values()):
        raise ValueError("Incomplete measured ranking")
    groups = defaultdict(list)
    contexts = defaultdict(list)
    for j in measured:
        key = j["split"]+"/"+j["regime"]
        groups[key].append(j)
        groups[key+"/"+j["dataset"]].append(j)
        overlap = "v3_seen" if j["v3_seen"] else "v3_unseen"
        groups[key+"/"+overlap].append(j)
        if j["kind"] == "cytokine":
            groups["cytokine/"+j["perturbation"]+"/"+j["regime"]].append(j)
        if primary_kd(j):
            groups["primary"].append(j)
            contexts[j["dataset"],j["context"],j["source_id"]].append(j["uid"])
        if j["split"] == "test" and j["regime"] == "unconditioned" and not j["v3_seen"]:
            groups["common_unseen/"+j["kind"]].append(j)
    if not groups["primary"] or not pilot:
        raise ValueError("Missing pilot or shared test targets")
    primary = groups["primary"]
    baseline = defaultdict(list)
    for j in primary:
        guess = set(ranked(j["mean_prediction"],vocab,50)[0])
        if len(guess) != 50:
            raise ValueError("Missing primary training-mean baseline")
        baseline[j["perturbation"]].append(len(guess & truth[j["uid"]])/50)
    scores = {"mean":{g:mean(v) for g,v in baseline.items()}}
    models = {}
    for name in MODELS:
        preds, row_stats = {}, {}
        for j in jobs:
            uid = j["uid"]
            parsed = [ranked(results[name,uid,s],vocab,j["cutoff"]) for s in SEEDS]
            preds[uid] = [p for p,_ in parsed]
            sets = list(map(set,preds[uid]))
            row_stats[uid] = dict(repeat=repeat(sets), valid=mean(v for _,v in parsed),
                                  short=mean(int(len(p)<j["cutoff"]) for p in sets),
                                  up_share=mean(sum(t.startswith("+") for t in p)/max(1,len(p)) for p in sets))
            if uid in truth:
                row_stats[uid]["precision50"] = mean(len(p & truth[uid])/50 for p in sets)
        metrics = {}
        for key, group in groups.items():
            bucket = defaultdict(list)
            for j in group:
                bucket[j["perturbation"]].append(row_stats[j["uid"]])
            # Macro average over targets after averaging seeds and contexts.
            metrics[key] = dict(prompts=len(group), targets=len(bucket),
                                **{k:mean(mean(row[k] for row in rows) for rows in bucket.values())
                                   for k in row_stats[group[0]["uid"]]})
            if key=="primary":
                scores[name] = {g:mean(s["precision50"] for s in rows) for g,rows in bucket.items()}
        margins, overlaps = [], []
        for uids in contexts.values():
            if len(uids)<2:
                continue
            sets = {uid:list(map(set,preds[uid])) for uid in uids}
            margins.append(mean((len(p & truth[x])-len(p & truth[y]))/50
                                for x,y in itertools.permutations(uids,2) for p in sets[x]))
            overlaps.append(mean(cross(sets[x],sets[y]) for x,y in itertools.combinations(uids,2)))
        models[name] = dict(measured=metrics,
                            specificity=dict(shared_sources=len(margins), correct_minus_swapped=_mean(margins),
                                             different_kd_jaccard=_mean(overlaps)),
                            pilot_valid_share=mean(row_stats[j["uid"]]["valid"] for j in pilot),
                            pilot={str(k):pilot_metrics(pilot,preds,k) for k in (50,500)})
    return dict(complete=True, panel=panel_info(jobs), models=models, primary_per_target=scores,
                mean_precision50=mean(scores["mean"].values()),
                astra_minus={name:paired_interval(scores["astra"],scores[name])
                             for name in ("base","v3","mean")})


def report(out, jobs, results, vocab):
    import csv
    data = summarize(jobs, results, vocab)
    lines = ["# CellGemma comparison", "",
             "Signed precision at 50 on knockdowns unseen by both adapters. "
             "Scores give each target equal weight. Short outputs count missing genes as misses.", "",
             "| Model | Precision | Repeat Jaccard | Short outputs | Valid share |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name in MODELS:
        m = data["models"][name]["measured"]["primary"]
        lines.append(f"| {name} | {m['precision50']:.3%} | {m['repeat']:.3f} | {m['short']:.2%} | {m['valid']:.2%} |")
    lines += [f"| Training mean | {data['mean_precision50']:.3%} | | | |", "",
              "## Paired precision differences", "",
              "The 95% intervals resample targets. They do not measure donor uncertainty.", ""]
    for name,v in data["astra_minus"].items():
        lo,hi = v["ci95"]
        lines.append(f"- Astra minus {name} {v['delta']:+.3%} (95% interval {lo:+.3%} to {hi:+.3%})")
    lines += ["", "## Specificity on identical source profiles", "",
              "The margin compares precision against the correct target and a different target. "
              "Higher margins and lower overlap across knockdowns favor specificity.", "",
              "| Model | Sources | Correct minus swapped | Different KD Jaccard |",
              "| --- | ---: | ---: | ---: |"]
    for name in MODELS:
        spec = data["models"][name]["specificity"]
        if spec["shared_sources"]:
            lines.append(f"| {name} | {spec['shared_sources']} | {spec['correct_minus_swapped']:+.3%} | "
                         f"{spec['different_kd_jaccard']:.3f} |")
        else:
            lines.append(f"| {name} | 0 | n/a | n/a |")
    lines += ["", "## Secondary full-response precision at 50", "",
              "These groups can overlap. Donor and replicate holdouts refer to Astra's split. "
              "Some targets were seen by V3 or Astra during training.", "",
              "| Group | Prompts | Targets | Base | V3 | Astra |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    measured = data["models"]["base"]["measured"]
    for key in sorted(measured):
        if not (key.endswith("/unconditioned") or key.endswith("/unconditioned/v3_seen")):
            continue
        row = measured[key]
        cells = " | ".join(f"{data['models'][m]['measured'][key]['precision50']:.3%}" for m in MODELS)
        lines.append(f"| {key} | {row['prompts']} | {row['targets']} | {cells} |")
    lines += ["", "## Six-profile pilot at 50", "",
              "These are control checks. They do not establish accuracy on measured responses.", "",
              "| Model | KD repeat | CHD8 vs SCN2A | KD vs silent | Drug vs scrambled | IFNG hits |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in MODELS:
        p = data["models"][name]["pilot"]["50"]["average"]
        lines.append(f"| {name} | {p['kd_repeat']:.3f} | {p['chd8_vs_scn2a']:.3f} | "
                     f"{p['kd_vs_silent']:.3f} | {p['drug_vs_scrambled']:.3f} | {p['ifng_up_hits']:.2f} |")
    lines += ["", "See evaluation.json for both pilot cutoffs, target overlap with V3 training "
              "and per-study results. Global rankings measure residuals and are reported separately. "
              "Require better measured agreement and preserved specificity before claiming improvement."]
    with (out/"target_precision.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", *MODELS, "mean"])
        for g in sorted(data["primary_per_target"]["astra"]):
            writer.writerow([g, *[data["primary_per_target"][m][g] for m in (*MODELS,"mean")]])
    with (out/"generations.jsonl").open("w") as f:
        for j in jobs:
            metadata = {k:v for k,v in j.items() if k != "input_ids"}
            for model in MODELS:
                for seed in SEEDS:
                    print(json.dumps(dict(metadata, model=model, seed=seed,
                                          text=results[model,j["uid"],seed])), file=f)
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    save(out/"evaluation.json",data)
    return data
