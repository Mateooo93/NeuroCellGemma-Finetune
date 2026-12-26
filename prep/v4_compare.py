"""Four-way evaluation: Base vs V3 vs V-Astra vs V4.

Extends prep/astra_compare.py with V4 support. V4 uses a warm-start
architecture (base + V3 merged + rank-32 delta), so it requires its own
model instance separate from the base/v3/astra shared instance.

This module monkey-patches MODELS at runtime to include "v4" without
modifying Astra's original files.

Usage:
    modal run -d infra/modal_compare_v4.py::start --minutes 120 --profile gaming-oars
"""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path

# Monkey-patch MODELS — can be overridden via set_models() before importing astra_compare
import prep.astra_eval as _ae

_DEFAULT_MODELS = ("base", "v3", "astra", "v4")
_ae.MODELS = _DEFAULT_MODELS

import prep.astra_compare as _ac
_ac.MODELS = _DEFAULT_MODELS

from prep.astra_compare import (
    MODEL, REV, V3, DATA, SEEDS, SPLITS, PILOT, IFNG, PILOT_HASHES,
    sha, fingerprint, save, panel_info, plan, collect, report,
    load_panel, check_manifest, DEFAULT_MAX_NEW_TOKENS,
)
from prep.astra_eval import _sample
from prep.astra_train import vocabulary

# Now MODELS includes v4 (monkey-patched above)
MODELS = _ae.MODELS

# V4 adapter path (relative to /runs)
V4_PATH = "combined_v4/adapter"


def set_models(models: tuple[str, ...]):
    """Override which models to evaluate. Call BEFORE importing astra_compare.

    Example: set_models(("v3", "astra", "v4"))  # 3-way, skip base
    """
    global MODELS
    _ae.MODELS = models
    _ac.MODELS = models
    MODELS = models


def weights_v4(runs: Path):
    """Verify all four model weights and return paths + identity."""
    from prep.astra_compare import weights as astra_weights
    
    # Get base/v3/astra paths and identity from Astra's code
    paths, identity = astra_weights(runs)
    
    # Add V4
    v4 = runs / V4_PATH
    if not (v4 / "adapter_model.safetensors").exists():
        raise RuntimeError(f"V4 adapter not found at {v4}. Train V4 first.")
    
    # Verify V4 adapter config
    cfg = json.loads((v4 / "adapter_config.json").read_text())
    if cfg["base_model_name_or_path"] != MODEL or cfg["r"] != 32:
        raise ValueError(f"Wrong V4 adapter configuration: r={cfg['r']}, expected 32")
    
    paths["v4"] = v4
    identity["hashes"]["v4"] = {
        f: sha(v4 / f) for f in ("adapter_config.json", "adapter_model.safetensors")
    }
    
    # Verify V4 training is complete
    experiment_path = runs / "combined_v4" / "experiment.json"
    if experiment_path.exists():
        experiment = json.loads(experiment_path.read_text())
        identity["v4_experiment"] = {
            "rank": experiment.get("rank"),
            "init_from": experiment.get("init_from"),
            "n_examples": experiment.get("n_examples"),
        }
    
    return paths, identity


def attach_all(base, paths):
    """Attach adapters based on which models are in MODELS.

    Returns (main_model, v4_model). Either can be None if not needed.
    """
    from peft import PeftModel
    import torch

    need_main = any(m in MODELS for m in ("base", "v3", "astra"))
    need_v4 = "v4" in MODELS

    main = None
    v4_model = None

    if need_main:
        main = PeftModel.from_pretrained(
            base, str(paths["v3"]), adapter_name="v3", is_trainable=False
        )
        if "astra" in MODELS:
            main.load_adapter(str(paths["astra"]), adapter_name="astra", is_trainable=False)
        main.config.use_cache = True
        main.eval()

    if need_v4:
        from transformers import AutoModelForCausalLM
        base_v4 = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, local_files_only=True, use_kernels=False,
            device_map={"": 0}, dtype=torch.bfloat16,
        )
        v4_model = PeftModel.from_pretrained(
            base_v4, str(paths["v3"]), adapter_name="v3_merge", is_trainable=False
        )
        v4_model = v4_model.merge_and_unload()
        v4_model = PeftModel.from_pretrained(
            v4_model, str(paths["v4"]), adapter_name="v4", is_trainable=False
        )
        v4_model.config.use_cache = True
        v4_model.eval()

    return main, v4_model


def sample_all(main_model, v4_model, tok, batch, seed, vocab, deadline,
               max_tokens=DEFAULT_MAX_NEW_TOKENS):
    """Sample from models in MODELS. Handles two model instances."""
    import torch

    outputs = {}
    try:
        for name in MODELS:
            if time.time() >= deadline:
                raise TimeoutError("Evaluation time limit")

            if name == "v4":
                model = v4_model
                model.set_adapter("v4")
                ctx = nullcontext()
            else:
                model = main_model
                if name == "base":
                    model.set_adapter("v3")
                    ctx = model.disable_adapter()
                else:
                    model.set_adapter(name)
                    ctx = nullcontext()

            model.eval()
            with ctx:
                outputs[name] = _sample(
                    model, tok, batch, seed, vocab, deadline,
                    k=batch[0]["cutoff"], max_tokens=max_tokens,
                )
        return outputs
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    halves = [
        sample_all(main_model, v4_model, tok, part, seed, vocab, deadline, max_tokens)
        for part in (batch[:mid], batch[mid:])
    ]
    return {name: halves[0][name] + halves[1][name] for name in MODELS}
