"""Transfer data between Modal accounts using Modal's internal network.

Runs ON thegoat123's Modal infrastructure. Data flows:
  thegoat123 volume -> Modal container -> gaming-oars volume

Your PC is never involved.

Usage:
    modal run infra/transfer_to_gaming.py::transfer
"""
import modal

app = modal.App("v4-transfer")

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("modal")

old_data = modal.Volume.from_name("ncft-data", create_if_missing=False)

GAMING_TOKEN_ID = "ak-uAStEYlKiQZYl5ANmymccn"
GAMING_TOKEN_SECRET = "as-D64hmW3KfeSeZhQbUAAiGe"

TRANSFERS = [
    ("/processed/examples_gse250378.jsonl", "/processed/examples_gse250378.jsonl"),
    ("/processed/examples_gse319096.jsonl", "/processed/examples_gse319096.jsonl"),
    ("/processed/examples_gse292644.jsonl", "/processed/examples_gse292644.jsonl"),
    ("/processed/examples_gse186301.jsonl", "/processed/examples_gse186301.jsonl"),
    ("/meta/kg_sentences.json", "/meta/kg_sentences.json"),
    ("/meta/ensembl_to_symbol.tsv", "/meta/ensembl_to_symbol.tsv"),
]


@app.function(
    image=image,
    volumes={"/old_data": old_data},
    timeout=60 * 30,
    memory=4096,
)
def transfer():
    import subprocess
    import os

    gaming_env = {
        "MODAL_TOKEN_ID": GAMING_TOKEN_ID,
        "MODAL_TOKEN_SECRET": GAMING_TOKEN_SECRET,
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/root"),
    }

    for src_path, dst_path in TRANSFERS:
        fname = os.path.basename(src_path)
        src_full = f"/old_data{src_path}"
        print(f"\n=== {fname} ===", flush=True)

        if not os.path.exists(src_full):
            print(f"  SKIP: not found", flush=True)
            continue

        size = os.path.getsize(src_full)
        print(f"  Size: {size / 1e6:.1f} MB", flush=True)

        result = subprocess.run(
            ["modal", "volume", "put", "ncft-data", src_full, dst_path],
            capture_output=True,
            text=True,
            env=gaming_env,
            timeout=300,
        )
        status = "OK" if result.returncode == 0 else "FAIL"
        print(f"  {status}: {(result.stdout or result.stderr).strip()[:200]}", flush=True)

    print("\nDone!", flush=True)
