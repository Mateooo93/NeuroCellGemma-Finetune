"""Four-way comparison: Base vs V3 vs V-Astra vs V4.

Extends Astra's three-way comparison with V4 (warm-start architecture).

Usage:
    modal run -d infra/modal_compare_v4.py::start --minutes 120 --profile gaming-oars
"""
from pathlib import Path
import time

import modal

app = modal.App("neurocell-v4-compare")
ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT/"data/processed/pilot_v2"
RUNS = Path("/runs")
OUTPUT = RUNS/"base_v3_astra_v4_evaluation_v1"
volume = modal.Volume.from_name("ncft-runs")
hf = modal.Volume.from_name("ncft-hf")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.16.0", "transformers==5.27.1", "peft==0.22.0",
                    "accelerate", "safetensors", "numpy==2.5.5", "scipy==1.18.1", "pandas==3.1.2")
    .env({"PYTHONPATH":"/src:/root", "HF_HUB_OFFLINE":"1", "OMP_NUM_THREADS":"1",
          "HF_HUB_DISABLE_PROGRESS_BARS":"1"})
    .add_local_dir(ROOT.parent/"src/neurocell", "/src/neurocell", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT/"prep", "/root/prep", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT.parent/"config/pilot_perturbations.csv", "/root/config/pilot_perturbations.csv")
    .add_local_file(PILOT/"profiles_expr.npz", "/root/pilot/profiles_expr.npz")
    .add_local_file(PILOT/"profiles.csv", "/root/pilot/profiles.csv")
)
mounts = {"/runs": volume, "/root/.cache/huggingface": hf}


def inputs():
    import peft, torch, transformers
    from transformers import AutoTokenizer
    from prep import v4_compare as vc
    from prep import astra_compare as ac
    from prep.astra_train import vocabulary

    paths, identity = vc.weights_v4(RUNS)
    kg = vocabulary(RUNS/"v_astra")
    tok = AutoTokenizer.from_pretrained(vc.MODEL, revision=vc.REV, local_files_only=True)
    tok.padding_side = "left"
    jobs = ac.load_panel(RUNS/"v_astra/examples.jsonl", Path("/root/pilot"),
                         Path("/root/config/pilot_perturbations.csv"), tok, kg)
    identity.update(revision=vc.REV, data=vc.DATA, torch=str(torch.__version__),
                    transformers=transformers.__version__, peft=peft.__version__,
                    sources={p: vc.sha(Path("/root/prep")/p)
                             for p in ("v4_compare.py", "astra_compare.py", "astra_eval.py")})
    return paths, identity, jobs, tok, set(kg)


@app.function(image=image, volumes=mounts, gpu="H100", cpu=(2,4), memory=(49152,65536),
              timeout=4*3600, startup_timeout=600, retries=0, max_containers=1,
              single_use_containers=True)
def compare(deadline: float, expected: str, model_list: tuple = ("base", "v3", "astra", "v4")):
    """Only invoked by the CPU coordinator after validation."""
    import torch
    from transformers import AutoModelForCausalLM
    from prep import v4_compare as vc
    from prep import astra_compare as ac

    # Ensure models are set in this container too
    vc.set_models(model_list)

    volume.reload()
    if time.time() >= deadline or (OUTPUT/"evaluation.json").exists():
        return
    paths, identity, jobs, tok, vocab = inputs()
    if ac.fingerprint(identity) != expected:
        raise ValueError("Adapters or runtime changed after preflight")
    
    main_model = None
    v4_model = None

    def generate(batch, seed):
        nonlocal main_model, v4_model
        if main_model is None:
            base = AutoModelForCausalLM.from_pretrained(
                vc.MODEL, revision=vc.REV, local_files_only=True, use_kernels=False,
                device_map={"": 0}, dtype=torch.bfloat16)
            main_model, v4_model = vc.attach_all(base, paths)
        return vc.sample_all(main_model, v4_model, tok, batch, seed, vocab, deadline)

    try:
        results = ac.collect(jobs, identity, OUTPUT, generate, volume.commit, deadline)
    except TimeoutError:
        print("Paused. Completed batches are saved. Repeat the command to resume.", flush=True)
        return
    report = ac.report(OUTPUT, jobs, results, vocab)
    volume.commit()
    print("Completed four-way comparison", report["panel"], flush=True)


@app.function(image=image, volumes=mounts, cpu=(1,2), memory=(4096,12288),
              timeout=4*3600+900, max_containers=1, retries=0)
def start(minutes: int = 0, models: str = "base,v3,astra,v4"):
    """An explicit time allowance is required for every paid GPU session.

    Args:
        minutes: Time allowance (5-240)
        models: Comma-separated list of models to eval.
                Options: base,v3,astra,v4
                Example: "v3,astra,v4" for 3-way (skip base, run base on Kaggle)
    """
    from prep import v4_compare as vc
    from prep import astra_compare as ac

    # Parse and validate models
    model_list = tuple(m.strip() for m in models.split(","))
    valid = {"base", "v3", "astra", "v4"}
    if not all(m in valid for m in model_list):
        raise ValueError(f"Invalid models. Choose from: {valid}")
    if not model_list:
        raise ValueError("At least one model required")

    # Set models before any other imports trigger MODELS caching
    vc.set_models(model_list)

    if not 5 <= minutes <= 240:
        raise ValueError("Choose --minutes from 5 through 240 for this session")
    volume.reload()
    if (OUTPUT/"evaluation.json").exists():
        print("Already complete", OUTPUT, flush=True)
        return
    _, identity, jobs, _, _ = inputs()
    ac.check_manifest(jobs, identity, OUTPUT)
    print(f"Verified {ac.panel_info(jobs)} — models: {model_list}", flush=True)
    compare.remote(time.time()+60*minutes-90, ac.fingerprint(identity), model_list)
