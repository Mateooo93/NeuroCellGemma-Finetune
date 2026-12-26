"""V Astra. Run from cellgemma-finetune via modal run -d infra/modal_astra.py::launch."""
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("neurocell-v-astra")
data = modal.Volume.from_name("ncft-data")
runs = modal.Volume.from_name("ncft-runs")
hf = modal.Volume.from_name("ncft-hf")
volumes = {"/data": data, "/runs": runs, "/root/.cache/huggingface": hf}
# Reuse the V3 environment layer. astra_data pins the locally cached model snapshot.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch", "transformers>=5.5,<6", "peft", "datasets", "accelerate",
                    "safetensors", "huggingface_hub", "scanpy", "anndata", "h5py",
                    "numpy", "pandas", "scipy", "requests")
    .env({"PYTHONPATH":"/src:/root", "HF_HUB_OFFLINE":"1", "OMP_NUM_THREADS":"1",
          "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "HF_HUB_DISABLE_PROGRESS_BARS":"1"})
    .add_local_dir(ROOT.parent/"src"/"neurocell", "/src/neurocell", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT/"prep", "/root/prep", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT.parent/"config/pilot_perturbations.csv", "/root/config/pilot_perturbations.csv")
)
OUT = Path("/runs/v_astra")


@app.function(image=image, volumes=volumes, cpu=(2,4), memory=(12288,32768),
              max_containers=1, timeout=3600, retries=0)
def prepare():
    from prep.astra_data import build
    runs.reload()
    if (OUT/"data.json").exists() or (OUT/"gpu_started").exists():
        raise FileExistsError("V Astra already built")
    OUT.mkdir(exist_ok=True)
    build(Path("/data"), OUT)
    runs.commit()


@app.function(image=image, env={"HF_HUB_OFFLINE":"0"}, volumes={"/root/.cache/huggingface":hf},
              timeout=1800, cpu=(2,4), memory=(8192,16384), retries=0, max_containers=1)
def cache_model():
    """Fetch only the pinned public snapshot on a new workspace, without a GPU."""
    from huggingface_hub import snapshot_download
    from prep.astra_data import MODEL, REV
    folder = Path(snapshot_download(MODEL, revision=REV, max_workers=3,
                                    allow_patterns=["*.safetensors", "*.json", "tokenizer.model"]))
    weights = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
    if weights < 10_000_000_000 or not (folder/"kg_sentences.json").is_file():
        raise ValueError("Incomplete CellGemma download")
    print("CellGemma", REV, weights, flush=True)
    hf.commit()


@app.function(image=image, volumes=volumes, timeout=360, cpu=(1,2), memory=(4096,12288),
              retries=0, max_containers=1)
def preflight(check_data: bool = True):
    """Run on CPU before provisioning the GPU."""
    import hashlib
    import json
    from transformers import AutoTokenizer
    from prep.astra_train import smoke, validate, vocabulary
    from prep.astra_data import MODEL, REV
    smoke()
    if not check_data:
        return
    runs.reload()
    if already_started():
        raise FileExistsError("Astra has already started")
    path = OUT/"examples.jsonl"
    manifest = json.loads((OUT/"data.json").read_bytes())
    # Optional compressed transfer between the data and training workspaces.
    if not path.exists() and (OUT/"examples.jsonl.gz").exists():
        import gzip
        import shutil
        tmp = OUT/"examples.pending"
        with gzip.open(OUT/"examples.jsonl.gz", "rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != manifest["sha256"]:
                raise ValueError("Invalid compressed transfer")
        tmp.replace(path)
        runs.commit()
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["sha256"]:
            raise ValueError("Incomplete data transfer")
        f.seek(0)
        rows = list(map(json.loads, f))
    train = validate(rows)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    vocabulary(OUT)
    if tok.convert_tokens_to_ids("<turn|>") != train[0]["input_ids"][-1]:
        raise ValueError("Unexpected tokenizer")
    print("Training only", len(train), "rows", manifest["train_targets"], "targets", flush=True)


# $4.29/hour for H100 + four CPU cores and 48 GiB at their maximum
# ($0.0473/core-hour, $0.008/GiB-hour). Five hours cost about $24.32
# at the checked rates, leaving >$5 for CPU work, startup and overhead.
GPU_SECONDS = 5 * 3600 - 180
lock = modal.Dict.from_name("ncft-v-astra-budget", create_if_missing=True)


def already_started():
    # A previous offline Hub-kernel lookup stopped during from_pretrained.
    # Preserve its timestamps. Never repeat any run that reached the first step.
    if any((OUT/file).exists() for file in ("native_started", "history.jsonl", "adapter")):
        return True
    if not (OUT/"gpu_started").exists():
        return False
    elapsed = OUT/"gpu_elapsed_seconds"
    return not elapsed.exists() or float(elapsed.read_text()) > 180


@app.function(image=image, volumes=volumes, gpu="H100", cpu=(2,4), memory=(24576,49152),
              timeout=GPU_SECONDS, startup_timeout=600, retries=0, max_containers=1,
              single_use_containers=True)
def train():
    start = time.time()
    from prep.astra_train import run
    runs.reload()
    if already_started() or not lock.put("v_astra_native", start, skip_if_exists=True):
        raise RuntimeError("Refusing to restart a billed run")
    (OUT/"native_started").write_text(str(start))
    runs.commit()
    try:
        run(OUT, runs.commit, start + GPU_SECONDS - 150)
    finally:
        (OUT/"native_elapsed_seconds").write_text(str(time.time()-start))
        runs.commit()


@app.function(image=image, volumes={"/runs":runs}, timeout=24000, cpu=(.125,.25),
              memory=(256,1024), retries=0, max_containers=1)
def launch():
    """Detached coordinator. Existing prepared files are verified and reused."""
    runs.reload()
    if not (OUT/"data.json").is_file():
        prepare.remote()
    preflight.remote()
    train.remote()
