"""Rebuild V Astra labels from paired counts. Split genes before estimating any priors."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from neurocell import prompts
from neurocell.inputs import build_profiles
from neurocell.runner import pick_silent_gene
from prep.training.train_lora import validate_record, EXCLUDED_DONORS

MODEL = "google/cellgemma-e4b"
REV = "6212145e0131d3744171739ea5232afc6aaa7c76"
SEED = 42
STUDIES = {"GSE250378", "GSE319096", "GSE292644", "GSE311173", "GSE309354", "GSE186301", "IGVF"}
LOCKED = set(("ADNP ARID1B BCL11A CHD2 CREBBP DYRK1A GRIN2B KDM6B MED13L NRXN1 "
              "PTEN SETD5 SHANK2 STXBP1 SYNGAP1 TCF4 WAC ASXL3 TNF").split())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def quality(x, genes):
    mito = [i for i, g in enumerate(genes) if g.upper().startswith("MT-")]
    n = np.asarray((x > 0).sum(axis=1)).ravel()
    total = np.asarray(x.sum(axis=1)).ravel()
    mt = np.asarray(x[:, mito].sum(axis=1)).ravel()
    return x[(n >= 500) & (mt <= .2 * total)]


def pool(x, genes, vocab, k):
    # Same library size and number of cells per pool on both sides.
    if x.shape[0] > 120:
        x = x[np.random.default_rng(SEED).choice(x.shape[0], 120, replace=False)]
    groups = np.repeat("matched", x.shape[0])
    names, values, _ = build_profiles(x, genes, groups, groups, vocab, k=k,
                                      target_total=10000, seed=SEED)
    return names, values.mean(axis=0), len(values)


def collect(pairs, vocab):
    cache = {}
    counts = Counter()
    skipped = Counter()
    for pair in pairs:
        dataset, context = pair["dataset"], pair["context"]
        if dataset not in STUDIES or pair["donor"] in EXCLUDED_DONORS:
            raise ValueError(f"Ineligible {dataset} or pilot donor")
        genes = pair.pop("genes")
        raw = pair.pop("ctrl")
        # Cache only the most recent control and its different adaptive pool sizes.
        if cache.get("raw") is not raw:
            cache = {"raw": raw, "qc": quality(raw, genes)}
        treated = quality(pair.pop("treated"), genes)
        ctrl = cache["qc"]
        k = min(20, min(ctrl.shape[0], treated.shape[0]) // 2)
        if k < 3:
            skipped[dataset] += 1
            continue
        if k not in cache:
            cache[k] = pool(ctrl, genes, vocab, k)
        names, source, nc = cache[k]
        other, expr, nt = pool(treated, genes, vocab, k)
        if names != other or len(names) < 5000 or np.count_nonzero(source) < 1000:
            raise ValueError(f"Bad gene axis or sparse source in {context}")
        # A single label per condition. V3 gave one prompt conflicting targets
        # and compared individual treated pools to averaged control pools.
        counts[dataset] += 1
        if counts[dataset] == 1 or counts[dataset] % 100 == 0:
            print("Matched", dataset, counts[dataset], "QC skips", dict(skipped), flush=True)
        yield dict(pair, genes=cache.setdefault("names", names), ctrl=source, expr=expr, k=k, pools=[nc, nt])
    print("Paired totals", counts, "QC skipped", skipped, flush=True)


def assign(records):
    # Preserve the old unseen-gene lists. Use one assignment across all screens.
    by_study = defaultdict(set)
    for r in records:
        by_study[r["dataset"]].add(r["perturbation"])
    held = LOCKED.copy()
    for study in sorted(by_study):
        targets = by_study[study]
        if len(targets) < 2:
            continue
        missing = max(0, math.ceil(.2 * len(targets)) - len(held & targets))
        eligible = targets - held - {"SCN2A", "IFNG", "LPS_IFNG"}
        held.update(sorted(eligible, key=digest)[:missing])
    targets = set.union(*by_study.values())
    if len(held & targets) < .20 * len(targets):
        raise ValueError("Too few unseen targets")
    # Keep half the legacy holdouts for final testing even for small studies.
    dev = set()
    for subset in (held & targets & LOCKED - {"TNF"}, (held & targets) - LOCKED):
        dev.update(sorted(subset, key=digest)[1::2])
    for r in records:
        p = r["perturbation"]
        if p in held:
            split = "dev" if p in dev else "test"
            if r["held_unit"]:
                split = "dev_both" if p in dev else "both"
        else:
            split = r["unit_type"] if r["held_unit"] else "train"
        r["split"] = split
    return targets


def priors(records, vocab):
    # Average within target first, then across targets. Zero-fill only when
    # applying to a gene not measured in a study's training partition.
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["split"] == "train":
            groups[r["dataset"]][r["perturbation"]].append(r)
    result = {}
    for study, targets in groups.items():
        total, count = np.zeros((2, len(vocab)))
        for rows in targets.values():
            sums, n = np.zeros_like(total), np.zeros_like(count)
            for r in rows:
                idx = [vocab[g] for g in r["genes"]]
                sums[idx] += r["expr"] - r["ctrl"]
                n[idx] += 1
            total += sums / np.maximum(n, 1)
            count += n > 0
        result[study] = {g: float(total[i]/count[i]) for g, i in vocab.items() if count[i]}
    return result, {s for s, t in groups.items() if len(t) >= 2}


def ranking(delta, genes):
    order = np.argsort(-np.abs(delta), kind="stable")[:200]
    return " ".join(("+" if delta[i] > 0 else "-") + genes[i] for i in order if delta[i] != 0)


def encode(tok, body, target):
    prefix = tok.encode(prompts.wrap_prompt(body), add_special_tokens=False)
    suffix = tok.encode(target, add_special_tokens=False)
    eot = tok.convert_tokens_to_ids("<turn|>")
    if (len(suffix) != 400 or tok.decode(suffix).split() != target.split()
            or eot in (None, tok.unk_token_id) or len(prefix) + 401 > 16384):
        raise ValueError(f"Invalid target or context: {len(prefix)}+{len(suffix)}")
    tail = suffix + [eot]
    return dict(input_ids=prefix + tail, labels=[-100]*len(prefix) + tail,
                n_prompt_tokens=len(prefix), n_target_genes=200)


def examples(records, tok, targets, means, multi, seen):
    silent = {}
    prompts_seen = set()
    for r in records:
        genes, ctrl, expr = r["genes"], r["ctrl"], r["expr"]
        data = {k: v for k, v in r.items() if k not in ("genes", "ctrl", "expr", "text")}
        study, p = r["dataset"], r["perturbation"]
        source = prompts.top_genes(ctrl, genes)
        key = (study, r["context"], r["k"])
        if key not in silent:
            silent[key] = pick_silent_gene(genes, ctrl[None], pd.DataFrame({"cell_type":["x"]}),
                                           "x", targets | {"MYC"})
        prior = means[study]
        global_expr = prompts.mean_global_expression(ctrl, genes, prior)
        mean_prediction = ranking(global_expr - ctrl, genes)
        uid = digest(str(key) + r["text"] + source)[:20]
        regimes = ["unconditioned"]
        if study in multi and int(uid, 16) % 2 == 0:
            regimes.append("global")
        for regime in regimes:
            global_mode = regime == "global"
            baseline = global_expr if global_mode else ctrl
            target = ranking(expr - baseline, genes)
            body = prompts.build_prompt(regime, r["text"], source,
                                        prompts.top_genes(baseline, genes) if global_mode else None)
            h = digest(body)
            if h in prompts_seen:
                raise ValueError(f"Duplicate prompt {key} {p}")
            prompts_seen.add(h)
            row = dict(data, **encode(tok, body, target), source=source, regime=regime,
                       measured=target, mean_prediction="" if global_mode else mean_prediction,
                       silent_gene=silent[key], profile_id=uid + "-" + regime, v3_seen=p in seen,
                       kind="knockdown" if r["text"].startswith("Gene knockdown:") else "cytokine")
            validate_record(row)
            yield row


def build(root: Path, out: Path):
    from itertools import chain
    from transformers import AutoTokenizer
    from prep import astra_geo, astra_igvf
    kg_file = root / "meta/kg_sentences.json"
    kg = json.loads(kg_file.read_bytes())
    checks = {str(kg_file): hashlib.sha256(kg_file.read_bytes()).hexdigest()}
    v3 = root / "processed/examples_combined_v3.jsonl"
    checks[str(v3)] = hashlib.sha256(v3.read_bytes()).hexdigest()
    if checks[str(v3)] != "c6dde5740882e001f90832e98458ba51d7187b81bcd87acc765e166ddd335860":
        raise ValueError("V3 source does not match adapter manifest")
    seen = {r["perturbation"] for r in map(json.loads, v3.open()) if r["split"] == "train"}
    seen = {"LPS_IFNG" if g.startswith("LPS_IFNG_") else g for g in seen}
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    records = list(collect(chain(astra_geo.pairs(root, kg, checks),
                                 astra_igvf.pairs(root, kg, checks)), set(kg)))
    targets = assign(records)
    means, multi = priors(records, {g: i for i,g in enumerate(sorted(kg))})
    if set(means) != STUDIES:
        raise ValueError(f"No training examples for {STUDIES - set(means)}")
    write(out/"checksums.json", checks)
    write(out/"mean_delta.json", means)
    counts, train, splits, lengths, up = Counter(), set(), defaultdict(list), [], []
    path = out/"examples.jsonl"
    with path.open("w") as f:
        for i, r in enumerate(examples(records, tok, targets, means, multi, seen)):
            n = r["n_prompt_tokens"]
            if not i:
                print("Example", r["dataset"], r["perturbation"], n,
                      tok.convert_ids_to_tokens(r["input_ids"][n:n+10]), flush=True)
            lengths.append(n)
            s = r["split"]
            if s == "train":
                train.add(r["perturbation"])
                up.append(r["measured"].count("+") / 200)
            counts[r["dataset"] + "/" + s] += 1
            splits[r["dataset"]].append({k:r[k] for k in ("profile_id", "context","perturbation",
                                                           "donor","unit_type","split","regime")})
            print(json.dumps(r, separators=(",",":")), file=f)
    if not 1500 <= np.median(lengths) <= 3500 or not .25 < np.mean(up) < .75:
        raise ValueError(f"Unexpected prompt length or sign bias {np.median(lengths)} {np.mean(up)}")
    for study, items in splits.items():
        d = out/"processed"/study
        d.mkdir(parents=True, exist_ok=True)
        write(d/"splits.json", items)
    with path.open("rb") as f:
        summary = dict(sha256=hashlib.file_digest(f, "sha256").hexdigest(), revision=REV,
                       counts=counts, examples=len(lengths), train_targets=len(train),
                       all_targets=len(targets), median_prompt=float(np.median(lengths)),
                       train_up_fraction=float(np.mean(up)), v3_train=sorted(seen))
    write(out/"data.json", summary)
    print(summary, flush=True)
