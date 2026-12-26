"""Training only. Fresh LoRA with a finite-loss gate and development-loss early stopping."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from statistics import mean

from prep.astra_data import MODEL, REV, SEED, STUDIES, write, digest
from prep.training.train_lora import validate_record

RANK, LR, EPOCHS, ACCUM = 32, 6e-5, 3, 8


def validate(rows):
    train = [r for r in rows if r["split"] == "train"]
    if {r["dataset"] for r in train} != STUDIES:
        raise ValueError("Unexpected training studies")
    trained = {r["perturbation"] for r in train}
    dev = {r["perturbation"] for r in rows if r["split"] in ("dev", "dev_both")}
    test = {r["perturbation"] for r in rows if r["split"] in ("test", "both")}
    if not dev or not test or trained & (dev | test) or dev & test:
        raise ValueError("Invalid target partition")
    donors = {r["donor"] for r in train}
    contexts = {r["context"] for r in train}
    prefixes = set()
    for r in rows:
        validate_record(r)
        if r["split"] not in ("train", "dev", "dev_both", "test", "both", "replicate", "donor"):
            raise ValueError("Invalid split")
        if r["held_unit"] and (r["context"] in contexts or
                               (r["unit_type"] == "donor" and r["donor"] in donors)):
            raise ValueError("Held donor/context in training")
        prefix = tuple(r["input_ids"][:r["n_prompt_tokens"]])
        if prefix in prefixes or len(r["input_ids"]) - len(prefix) != 401:
            raise ValueError("Duplicate prompt or malformed supervision")
        prefixes.add(prefix)
    return train


def losses(model, r, other=None, accuracy=False):
    """Shift once. Keep only the logits that predict the 400 target tokens and EOT."""
    import torch
    from torch.nn import functional as F
    n = r["n_prompt_tokens"]
    tail = r["input_ids"][n:]
    prefix = r if other is None else other
    ids = prefix["input_ids"][:prefix["n_prompt_tokens"]] + tail[:-1]
    x = torch.tensor([ids], device=model.device)
    y = torch.tensor(tail, device=model.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
        logits = model(input_ids=x, use_cache=False, logits_to_keep=len(tail)).logits[0]
        ce = F.cross_entropy(logits.float(), y, reduction="none")
    if accuracy:
        return ce.mean().item(), (logits.argmax(-1) == y).float().mean().item()
    return ce


def update(opt, params, lr):
    import torch
    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    opt.param_groups[0]["lr"] = lr
    opt.step()
    opt.zero_grad(set_to_none=True)


def gate(model, train, params, log, stop):
    """Use disposable adapter weights. No gate gradients or optimizer state enter training."""
    import torch
    ordered = sorted((r for r in train if r["regime"] == "unconditioned"),
                     key=lambda r: (r["n_prompt_tokens"], r["profile_id"]))
    chosen = list({r["perturbation"]: r for r in reversed(ordered)}.values())[-20:]
    if len(chosen) != 20:
        raise ValueError("Need 20 distinct prompts")
    initial = [p.detach().cpu().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0., fused=True)
    model.eval()
    with torch.no_grad():
        first = losses(model, chosen[0]).mean().item()
    if not math.isfinite(first):
        raise ValueError("Nonfinite initial loss")
    log(event="finite_forward", loss=first)
    rng = random.Random(SEED)
    for epoch in range(1, 81):
        # Disable dropout only during this disposable memorization check.
        model.train()
        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.eval()
        rng.shuffle(chosen)
        for i, r in enumerate(chosen, 1):
            if time.time() >= stop:
                raise TimeoutError("Memorization gate exceeded budget")
            (losses(model, r).mean()/4).backward()
            if i % 4 == 0:
                update(opt, params, 3e-4 if epoch <= 30 else 1e-4)
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                scores = [losses(model, r, accuracy=True) for r in chosen]
            loss, acc = map(mean, zip(*scores))
            log(event="memorization", epoch=epoch, loss=loss, token_accuracy=acc,
                exact_sequences=sum(a == 1 for _, a in scores))
            if loss < .08 and acc >= .99:
                with torch.no_grad():
                    for p, original in zip(params, initial):
                        p.copy_(original)
                opt.zero_grad(set_to_none=True)
                return
    raise ValueError("20-example gate failed. Full training blocked.")


def panel(rows, split, limit):
    """Fixed sample, round-robin by study and never more than one example per target."""
    by_study = defaultdict(list)
    for r in sorted(rows, key=lambda x: digest(x["profile_id"])):
        if r["split"] == split and r["regime"] == "unconditioned":
            by_study[r["dataset"]].append(r)
    result = {}
    while any(by_study.values()) and len(result) < limit:
        for study in sorted(by_study):
            group = by_study[study]
            if group:
                row = group.pop()
                result.setdefault(row["perturbation"], row)
    return list(result.values())[:limit]


def check(model, records):
    import torch
    model.eval()
    with torch.no_grad():
        scores = [losses(model, r) for r in records]
        # Early ranks matter most. Report ordinary CE alongside top-50 gene CE.
        return dict(n=len(scores), loss=mean(t.mean().item() for t in scores),
                    gene50=mean(t[1:100:2].mean().item() for t in scores))


def fit(model, rows, train, params, log, out, commit, stop):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import set_seed
    set_seed(SEED)
    rng = random.Random(SEED)
    dev = panel(rows, "dev", 8)
    freq = Counter(r["perturbation"] for r in train)
    # Dampen large studies without replicating scarce, noisy conditions.
    weights = [1 / math.sqrt(freq[r["perturbation"]]) for r in train]
    normalizer = mean(weights)
    matched = defaultdict(list)
    for r in train:
        if r["kind"] == "knockdown" and r["regime"] == "unconditioned":
            matched[r["context"], r["source"]].append(r)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=.01, fused=True)
    steps = math.ceil(len(train)/ACCUM)
    warm = max(1, round(steps*EPOCHS*.06))
    best, best_state, stale, step = math.inf, None, 0, 0
    window = []
    for epoch in range(EPOCHS):
        order = list(zip(train, weights))
        rng.shuffle(order)
        for batch in range(steps):
            if time.time() >= stop:
                if best_state is None:
                    raise TimeoutError("Training deadline before first validation")
                break
            block = order[batch*ACCUM:(batch+1)*ACCUM]
            model.train()
            for r, weight in block:
                ce = losses(model, r)
                window.append(ce.detach().mean().item())
                # Give the first 50 gene identities extra weight. Occasionally ask
                # if the correct target explains them better than a swapped target.
                objective = .75 * ce.mean() + .25 * ce[1:100:2].mean()
                others = matched.get((r["context"], r["source"]), [])
                if r["regime"] == "unconditioned" and len(others) > 1 and rng.random() < .25:
                    candidates = [s for s in others if s["perturbation"] != r["perturbation"]]
                    if candidates:
                        wrong = losses(model, r, rng.choice(candidates))
                        objective = objective + .1 * torch.relu(.08 + ce[1:100:2].mean()
                                                               - wrong[1:100:2].mean())
                        del wrong
                (objective * weight / normalizer / len(block)).backward()
                del ce, objective
            step += 1
            progress = max(0, step-warm) / max(1, steps*EPOCHS-warm)
            lr = LR * min(1.,step/warm) * (.55 + .45 * math.cos(math.pi*progress))
            update(opt, params, lr)
            if step % 10 == 0 or step == 1:
                log(event="train", step=step, total=steps*EPOCHS, lr=lr, ce=mean(window[-80:]))
            if (batch+1) % max(1, math.ceil(steps/2)) == 0 or batch+1 == steps:
                val = check(model, dev)
                score = .5 * val["loss"] + .5 * val["gene50"]
                log(event="dev", step=step, score=score, recent_train=mean(window[-80:]), **val)
                if score < best:
                    best, stale = score, 0
                    best_state = {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
                    model.save_pretrained(out/"adapter", safe_serialization=True)
                    write(out/"selected.json", dict(step=step, score=best, **val))
                    commit()
                else:
                    stale += 1
                    if stale >= 2 or mean(window[-80:]) < .2:
                        log(event="early_stop", step=step)
                        break
        if stale >= 2 or time.time() >= stop or (stale and mean(window[-80:]) < .2):
            break
    if best_state is None:
        raise RuntimeError("No valid checkpoint")
    set_peft_model_state_dict(model, best_state)
    log(event="selected", steps_run=step, best_score=best)


def run(out, commit, deadline):
    import torch
    import transformers, peft
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from prep.training.train_lora import attach
    def log(**metrics):
        metrics["time"] = time.time()
        print(metrics, flush=True)
        with (out/"history.jsonl").open("a") as f:
            print(json.dumps(metrics, allow_nan=False), file=f)

    manifest = json.loads((out/"data.json").read_text())
    path = out/"examples.jsonl"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["sha256"] or manifest["revision"] != REV:
            raise ValueError("Data or model revision mismatch")
    with path.open() as f:
        rows = list(map(json.loads, f))
    train = validate(rows)
    set_seed(SEED)
    write(out/"experiment.json", dict(model=MODEL, revision=REV, dataset=manifest,
        seed=SEED, rank=RANK, alpha=2*RANK, dropout=.05, lr=LR, epochs=EPOCHS,
        batch=1, grad_accumulation=ACCUM, optimizer="AdamW", gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, local_files_only=True,
                                              dtype=torch.bfloat16, device_map={"":0}, use_kernels=False)
    model = attach(base, RANK)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any("lora_" not in k for k,p in model.named_parameters() if p.requires_grad):
        raise ValueError("Unexpected trainable layers")
    gate(model, train, params, log, min(deadline-4800, time.time()+3600))
    commit()
    fit(model, rows, train, params, log, out, commit, deadline-90)
    log(event="finished", mode="training_only", adapter=str(out/"adapter"))
    commit()


def vocabulary(out):
    from huggingface_hub import hf_hub_download
    from pathlib import Path
    raw = Path(hf_hub_download(MODEL, "kg_sentences.json", revision=REV, local_files_only=True)).read_bytes()
    checks = json.loads((out/"checksums.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != checks["/data/meta/kg_sentences.json"]:
        raise ValueError("Interactome differs from original build")
    return json.loads(raw)


def smoke():
    """Compare the optimized causal objective and gradient path with the full masked loss."""
    import torch
    from transformers import Gemma4TextConfig, Gemma4ForCausalLM
    from prep.training.train_lora import attach
    torch.manual_seed(SEED)
    net = attach(Gemma4ForCausalLM(Gemma4TextConfig(vocab_size=64, hidden_size=32,
             intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
             num_key_value_heads=1, head_dim=16, global_head_dim=16,
             hidden_size_per_layer_input=0, layer_types=["sliding_attention","full_attention"])), 2)
    net.eval()
    r = dict(input_ids=[2, 3, 4, 5, 6, 7], n_prompt_tokens=3)
    with torch.no_grad():
        ref = net(input_ids=torch.tensor([r["input_ids"]]), labels=torch.tensor([[-100]*3+[5,6,7]])).loss
    ce = losses(net, r).mean()
    torch.testing.assert_close(ce, ref, rtol=1e-4, atol=1e-5)
    ce.backward()
    if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()):
        raise RuntimeError("No LoRA gradient")
    print("Causal loss and gradient test passed", flush=True)
