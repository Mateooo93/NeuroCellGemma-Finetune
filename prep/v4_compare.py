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

# Monkey-patch MODELS before importing astra_compare (which imports it from astra_eval)
import prep.astra_eval as _ae
_ae.MODELS = ("base", "v3", "astra", "v4")

import prep.astra_compare as _ac
_ac.MODELS = ("base", "v3", "astra", "v4")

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
    """Attach all adapters. Returns (main_model, v4_model).
    
    main_model: clean base + v3 adapter + astra adapter (shared instance)
    v4_model: base + v3 MERGED + v4 adapter (separate instance, warm-start)
    """
    from peft import PeftModel
    import torch
    
    # Main model: clean base with v3 and astra as switchable adapters
    main = PeftModel.from_pretrained(
        base, str(paths["v3"]), adapter_name="v3", is_trainable=False
    )
    main.load_adapter(str(paths["astra"]), adapter_name="astra", is_trainable=False)
    if set(main.peft_config) != {"v3", "astra"}:
        raise ValueError("v3 and astra adapters are required on main model")
    main.config.use_cache = True
    main.eval()
    
    # V4 model: needs base + V3 MERGED first, then V4 adapter on top
    # We need a fresh base model instance for this
    from transformers import AutoModelForCausalLM
    base_v4 = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, local_files_only=True, use_kernels=False,
        device_map={"": 0}, dtype=torch.bfloat16,
    )
    # Merge V3 into base
    v4_model = PeftModel.from_pretrained(
        base_v4, str(paths["v3"]), adapter_name="v3_merge", is_trainable=False
    )
    v4_model = v4_model.merge_and_unload()
    # Now load V4 adapter on the merged model
    v4_model = PeftModel.from_pretrained(
        v4_model, str(paths["v4"]), adapter_name="v4", is_trainable=False
    )
    v4_model.config.use_cache = True
    v4_model.eval()
    
    return main, v4_model


def sample_all(main_model, v4_model, tok, batch, seed, vocab, deadline,
               max_tokens=DEFAULT_MAX_NEW_TOKENS):
    """Sample from all four models. Handles two model instances."""
    import torch
    
    outputs = {}
    try:
        for name in MODELS:
            if time.time() >= deadline:
                raise TimeoutError("Evaluation time limit")
            
            if name == "v4":
                # V4 uses its own model instance (base+V3 merged + V4 adapter)
                model = v4_model
                model.set_adapter("v4")
                ctx = nullcontext()
            else:
                # base/v3/astra share the main model instance
                model = main_model
                model.set_adapter("v3" if name == "base" else name)
                ctx = model.disable_adapter() if name == "base" else nullcontext()
            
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
    # Redo ALL models with smaller batches
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    halves = [
        sample_all(main_model, v4_model, tok, part, seed, vocab, deadline, max_tokens)
        for part in (batch[:mid], batch[mid:])
    ]
    return {name: halves[0][name] + halves[1][name] for name in MODELS}
