"""Run the fine-tune's data work and training on Modal.

The point: downloads and training happen on Modal's network and GPUs, so
nothing large has to cross a slow home connection.

    modal run infra/modal_finetune.py::fetch --groups smoke
    modal run infra/modal_finetune.py::extract
    modal run infra/modal_finetune.py::build
    modal run infra/modal_finetune.py::du
    modal run infra/modal_finetune.py::train --out /runs/lora-1

Volumes (created on first use):
* ``ncft-data``  mounted at ``/data``: raw downloads and processed examples.
* ``ncft-runs``  mounted at ``/runs``: adapters, logs and checkpoints.
* ``ncft-hf``    mounted at the Hugging Face cache: the base model, downloaded once.

Nothing here trains a model by itself: ``train`` calls ``training/train_lora.py``
in this repository, which is where the loss masking and LoRA setup live.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "google/cellgemma-e4b"
DATA_MOUNT = "/data"
RUNS_MOUNT = "/runs"
HF_MOUNT = "/root/.cache/huggingface"

app = modal.App("neurocell-finetune")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers>=5.5,<6",
        "peft",
        "datasets",
        "accelerate",
        "safetensors",
        "huggingface_hub",
        "scanpy",
        "anndata",
        "h5py",
        "numpy",
        "pandas",
        "scipy",
        "requests",
    )
    .env({"PYTHONPATH": "/src:/root/scripts"})
    # The parent project holds the neurocell package used by the prep scripts.
    .add_local_dir(ROOT.parent / "src", "/src")
    .add_local_dir(ROOT / "scripts", "/root/scripts")
    .add_local_dir(ROOT / "prep", "/root/prep")
    .add_local_dir(ROOT.parent / "config", "/root/config")
)

data = modal.Volume.from_name("ncft-data", create_if_missing=True)
runs = modal.Volume.from_name("ncft-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("ncft-hf", create_if_missing=True)


def run_script(name: str, arguments: list[str]) -> None:
    """Run a script by bare name (in /root/scripts) or by absolute path."""
    path = name if name.startswith("/") else f"/root/scripts/{name}"
    # Add the script's directory to sys.path so sibling imports work
    script_dir = str(Path(path).parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = [Path(path).name, *arguments]
    runpy.run_path(path, run_name="__main__")


@app.function(
    image=image,
    volumes={DATA_MOUNT: data},
    timeout=60 * 60 * 6,
    memory=8192,
)
def fetch(groups: str = "smoke", checksums: bool = True) -> None:
    """Download the datasets into the data volume, resuming where possible."""
    arguments = ["--dest", DATA_MOUNT, "--groups", groups]
    if checksums:
        arguments.append("--checksums")
    run_script("fetch_data.py", arguments)
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 60 * 2, memory=8192)
def extract(patterns: str = "GSE311173_RAW.tar,GSE292644_RAW.tar,GSE319096_RAW.tar,GSE250378_RAW.tar") -> None:
    """Unpack the archives inside the data volume, keeping the archives."""
    import tarfile

    target = Path(DATA_MOUNT)
    archives = {
        "GSE311173_RAW.tar": target / "GSE311173",
        "GSE292644_RAW.tar": target / "GSE292644" / "extracted",
        "GSE319096_RAW.tar": target / "atlas_reconstruction" / "extracted_GSE319096",
        "GSE250378_RAW.tar": target / "atlas_reconstruction" / "extracted_GSE250378",
    }
    for name in patterns.split(","):
        name = name.strip()
        path = next(iter(target.rglob(name)), None) if name else None
        if path is None:
            print(f"missing archive: {name}")
            continue
        destination = archives.get(name, target / "extracted" / path.stem)
        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path) as archive:
            archive.extractall(destination, filter="data")
        print(f"extracted {path} -> {destination}")
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 30, memory=4096)
def du() -> None:
    """Print the size of the main folders in the data volume."""
    import os

    for entry in sorted(os.scandir(DATA_MOUNT), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        total = sum(
            os.path.getsize(os.path.join(root, file))
            for root, _, files in os.walk(entry.path)
            for file in files
        )
        print(f"{total / 1e9:8.2f} GB  {entry.name}")
    data.commit()


@app.function(
    image=image,
    gpu="H100",
    memory=65536,
    timeout=60 * 60 * 4,
    volumes={DATA_MOUNT: data, RUNS_MOUNT: runs, HF_MOUNT: hf_cache},
)
def train(
    examples: str = f"{DATA_MOUNT}/processed/examples_gse311173.jsonl",
    out: str = f"{RUNS_MOUNT}/lora-1",
    epochs: float = 1.0,
    learning_rate: float = 1e-4,
    rank: int = 16,
    resume: bool = True,
    init_from: str = "",
) -> None:
    """LoRA training on H100 (80 GB). Requires ``training/train_lora.py``."""
    script = Path("/root/prep/training/train_lora.py")
    if not script.exists():
        raise SystemExit(
            "training/train_lora.py is missing. Build the examples first and add the "
            "training script; see AGENTS.md sections 6-7."
        )
    args = [
        "--examples", examples,
        "--out", out,
        "--epochs", str(epochs),
        "--learning-rate", str(learning_rate),
        "--rank", str(rank),
    ]
    if resume:
        args.append("--resume")
    if init_from:
        args.extend(["--init-from", init_from])
    run_script(str(script), args)
    runs.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 60 * 2, memory=16384)
def convert(dataset: str = "GSE186301") -> None:
    """Run a super-agent converter script for one dataset.

    Available: GSE186301, GSE250378, GSE292644, GSE319096
    """
    script_map = {
        "GSE186301": "/root/prep/atlas_reconstruction/build/convert_gse186301.py",
        "GSE250378": "/root/prep/atlas_reconstruction/build/convert_gse250378.py",
        "GSE292644": "/root/prep/atlas_reconstruction/build/convert_gse292644.py",
        "GSE319096": "/root/prep/atlas_reconstruction/build/convert_gse319096.py",
    }
    # Map dataset to its raw data directory (accounting for extract subdirs)
    raw_dir_map = {
        "GSE186301": f"{DATA_MOUNT}/GSE186301",
        "GSE250378": f"{DATA_MOUNT}/atlas_reconstruction/extracted_GSE250378",
        "GSE292644": f"{DATA_MOUNT}/GSE292644/extracted",
        "GSE319096": f"{DATA_MOUNT}/atlas_reconstruction/extracted_GSE319096",
    }
    if dataset not in script_map:
        raise SystemExit(f"Unknown dataset: {dataset}. Choose from {list(script_map)}")
    script = script_map[dataset]
    raw_dir = raw_dir_map[dataset]
    out_dir = f"{DATA_MOUNT}/processed/{dataset}"
    sheet = f"/root/prep/samples/{dataset}.csv"
    run_script(script, [
        "--raw-dir", raw_dir,
        "--out-dir", out_dir,
        "--sheet", sheet,
    ])
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 60 * 3, memory=16384)
def build(
    samples: str = "/root/prep/samples/GSE311173.csv",
    root: str = f"{DATA_MOUNT}/GSE311173",
    out: str = f"{DATA_MOUNT}/processed/examples_gse311173.jsonl",
    top_genes: int = 500,
    k: int = 20,
    max_new_profiles: int = 4,
) -> None:
    """Build tokenised training examples from one dataset."""
    run_script(
        "/root/prep/build_examples.py",
        [
            "--samples", samples,
            "--root", root,
            "--kg", f"{DATA_MOUNT}/meta/kg_sentences.json",
            "--out", out,
            "--top-genes", str(top_genes),
            "--k", str(k),
            "--max-new-profiles", str(max_new_profiles),
        ],
    )
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 60 * 2, memory=16384)
def build_scn2a() -> None:
    """Build GSE292644 examples using the simple hardcoded script."""
    run_script("/root/prep/build_scn2a_simple.py", [
        "--root", f"{DATA_MOUNT}/processed/GSE292644",
        "--kg", f"{DATA_MOUNT}/meta/kg_sentences.json",
        "--out", f"{DATA_MOUNT}/processed/examples_gse292644.jsonl",
    ])
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 60 * 2, memory=16384)
def build_gse186301() -> None:
    """Build GSE186301 examples using the simple hardcoded script."""
    run_script("/root/prep/build_gse186301_simple.py", [
        "--root", f"{DATA_MOUNT}/processed/GSE186301",
        "--kg", f"{DATA_MOUNT}/meta/kg_sentences.json",
        "--out", f"{DATA_MOUNT}/processed/examples_gse186301.jsonl",
    ])
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 60 * 4, memory=32768)
def build_gse250378(max_genes: int = 0) -> None:
    """Build GSE250378 examples. max_genes=0 means all genes."""
    args = [
        "--root", f"{DATA_MOUNT}/processed/GSE250378",
        "--kg", f"{DATA_MOUNT}/meta/kg_sentences.json",
        "--out", f"{DATA_MOUNT}/processed/examples_gse250378.jsonl",
    ]
    if max_genes > 0:
        args.extend(["--max-genes", str(max_genes)])
    run_script("/root/prep/build_gse250378_simple.py", args)
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 60 * 2, memory=16384)
def build_gse319096() -> None:
    """Build GSE319096 examples using the simple hardcoded script."""
    run_script("/root/prep/build_gse319096_simple.py", [
        "--root", f"{DATA_MOUNT}/processed/GSE319096",
        "--kg", f"{DATA_MOUNT}/meta/kg_sentences.json",
        "--out", f"{DATA_MOUNT}/processed/examples_gse319096.jsonl",
    ])
    data.commit()


@app.function(
    image=image,
    gpu="H100",
    memory=65536,
    timeout=60 * 60 * 8,
    volumes={DATA_MOUNT: data, RUNS_MOUNT: runs, HF_MOUNT: hf_cache},
)
def evaluate(
    adapter_path: str = f"{RUNS_MOUNT}/combined_v3_final/adapter",
    atlas_path: str = f"{DATA_MOUNT}/atlas/velmeshev2023_developing_cortex.h5ad",
    kg_path: str = f"{DATA_MOUNT}/meta/kg_sentences.json",
    perturbations_path: str = "/root/config/pilot_perturbations.csv",
    profiles_dir: str = f"{DATA_MOUNT}/pilot_profiles",
    output_path: str = f"{RUNS_MOUNT}/eval_comparison.json",
    skip_profile_build: bool = False,
) -> None:
    """Evaluate fine-tuned vs released model on pilot brain cell profiles.

    Builds 6 pilot profiles from the Velmeshev atlas, runs both models in the
    unconditioned regime, and computes comparison metrics.
    """
    args = [
        "--atlas", atlas_path,
        "--kg", kg_path,
        "--perturbations", perturbations_path,
        "--profiles-dir", profiles_dir,
        "--adapter-path", adapter_path,
        "--output", output_path,
    ]
    if skip_profile_build:
        args.append("--skip-profile-build")
    run_script("/root/prep/evaluate_pilot.py", args)
    runs.commit()
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 30, memory=8192)
def build_gene_map() -> None:
    """Download GENCODE GTF and build Ensembl ID -> gene symbol mapping."""
    run_script("/root/prep/build_gene_map.py", ["/data/meta/ensembl_to_symbol.tsv"])
    data.commit()


@app.function(image=image, volumes={DATA_MOUNT: data}, timeout=60 * 30, memory=8192)
def merge_v4(out: str = f"{DATA_MOUNT}/processed/examples_combined_v4.jsonl") -> None:
    """Merge all per-dataset example files into combined_v4 training set."""
    run_script("/root/prep/merge_v4.py", ["--out", out])
    data.commit()


@app.function(
    image=image,
    gpu="H100",
    memory=65536,
    timeout=60 * 60 * 8,
    volumes={DATA_MOUNT: data, RUNS_MOUNT: runs, HF_MOUNT: hf_cache},
)
def train_v4(
    out: str = f"{RUNS_MOUNT}/combined_v4",
    epochs: float = 2.0,
    rank: int = 32,
    learning_rate: float = 1e-4,
    init_from: str = f"{RUNS_MOUNT}/combined_v3_final/adapter",
    skip_merge: bool = False,
) -> None:
    """One-command V4: merge datasets + warm-start training from V3 on H100.

    Defaults: rank 32, 2 epochs, warm start from combined_v3_final.
    H100 (80 GB) is ~3x faster than L40S for bf16 training.
    """
    examples = f"{DATA_MOUNT}/processed/examples_combined_v4.jsonl"
    if not skip_merge:
        run_script("/root/prep/merge_v4.py", ["--out", examples])
        data.commit()
    run_script("/root/prep/training/train_lora.py", [
        "--examples", examples,
        "--out", out,
        "--epochs", str(epochs),
        "--learning-rate", str(learning_rate),
        "--rank", str(rank),
        "--init-from", init_from,
    ])
    runs.commit()
