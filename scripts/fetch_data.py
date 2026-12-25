"""Download every dataset the fine-tune needs.

Works the same on a laptop or inside a container, so `infra/modal_finetune.py`
calls exactly this code. Files are written under ``--dest`` with resume, and a
file only counts as complete when it is at least the expected size.

    python scripts/fetch_data.py --dest data/raw --groups smoke
    python scripts/fetch_data.py --dest data/raw --dry-run
    python scripts/fetch_data.py --dest data/raw --checksums
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from dataclasses import dataclass

import requests

GB = 1_000_000_000


@dataclass(frozen=True)
class Item:
    group: str
    path: str
    url: str
    min_bytes: int


def gse309354_files() -> list[Item]:
    items = []
    for gsm, name in [
        (9266091, "GSM9266091_KO_INF1"),
        (9266093, "GSM9266093_KO_INF2"),
        (9266095, "GSM9266095_KO_INF3"),
        (9266097, "GSM9266097_KO_UNT1"),
        (9266099, "GSM9266099_KO_UNT2"),
        (9266101, "GSM9266101_KO_UNT3"),
        (9266103, "GSM9266103_WT_INF1"),
        (9266105, "GSM9266105_WT_INF2"),
        (9266107, "GSM9266107_WT_INF3"),
        (9266109, "GSM9266109_WT_UNT1"),
        (9266111, "GSM9266111_WT_UNT2"),
        (9266113, "GSM9266113_WT_UNT3"),
    ]:
        items.append(
            Item(
                "core",
                f"GSE309354/{name}_arc_filtered_feature_bc_matrix.h5",
                f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9266nnn/GSM{gsm}/suppl/"
                f"{name}_arc_filtered_feature_bc_matrix.h5",
                100_000_000,
            )
        )
    return items


ITEMS: list[Item] = gse309354_files() + [
    Item("core", "GSE292644/GSE292644_RAW.tar",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE292nnn/GSE292644/suppl/GSE292644_RAW.tar",
         1_700_000_000),
    Item("core", "igvf/IGVFFI6916RLYF.h5",
         "https://api.data.igvf.org/tabular-files/IGVFFI6916RLYF/@@download/IGVFFI6916RLYF.h5",
         4_900_000_000),
    Item("core", "igvf/IGVFFI7085MUTI.csv.gz",
         "https://api.data.igvf.org/tabular-files/IGVFFI7085MUTI/@@download/IGVFFI7085MUTI.csv.gz",
         200_000),
    Item("core", "GSE311173/GSE311173_RAW.tar",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE311nnn/GSE311173/suppl/GSE311173_RAW.tar", 400_000_000),
    Item("core", "GSE186301/GSE186301_Counts_ProteinCodingGenes.txt.gz",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186301/suppl/GSE186301_Counts_ProteinCodingGenes.txt.gz",
         40_000_000),
    Item("core", "GSE186301/GSE186301_Metadata.txt.gz",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186301/suppl/GSE186301_Metadata.txt.gz", 500_000),
    Item("validation", "GSE309355/GSE309355_HBS_donor1and2untifn_clustered_named.Rdata.gz",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE309nnn/GSE309355/suppl/"
         "GSE309355_HBS_donor1and2untifn_clustered_named.Rdata.gz", 1_800_000_000),
    Item("validation", "valproate/GSE_organoids_VPA.h5ad",
         "https://datasets.cellxgene.cziscience.com/3b8876a1-3652-47b4-833f-ac468b3e4770.h5ad", 550_000_000),
    Item("atlas", "atlas/velmeshev2023_developing_cortex.h5ad",
         "https://datasets.cellxgene.cziscience.com/44aa77ee-b420-4aaf-9d8c-4874b558faa7.h5ad", 5_800_000_000),
    Item("recon", "atlas_reconstruction/GSE319096_RAW.tar",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE319nnn/GSE319096/suppl/GSE319096_RAW.tar", 4_800_000_000),
    Item("recon", "atlas_reconstruction/GSE250378_RAW.tar",
         "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250378/suppl/GSE250378_RAW.tar", 6_500_000_000),
    Item("predictions", "nocap_predictions/Telen-NOCAP.h5ad",
         "https://zenodo.org/api/records/20077911/files/Telen-NOCAP.h5ad/content", 1_350_000_000),
]


def fetch_interactome(dest: str) -> bool:
    """Download the gene-interactome file used by every knockdown and cytokine prompt."""
    target = os.path.join(dest, "meta", "kg_sentences.json")
    if os.path.exists(target) and os.path.getsize(target) > 20_000_000:
        print(f"skip   meta/kg_sentences.json ({human(os.path.getsize(target))})")
        return True
    try:
        from huggingface_hub import hf_hub_download
        import shutil

        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy(hf_hub_download("google/cellgemma-e4b", "kg_sentences.json"), target)
    except Exception as error:  # network or disk
        print(f"FAIL   meta/kg_sentences.json: {error}")
        return False
    print(f"ok     meta/kg_sentences.json ({human(os.path.getsize(target))})")
    return True


def human(n: int) -> str:
    return f"{n / GB:.2f} GB"


def download(item: Item, dest: str, chunk: int = 8 << 20, timeout: int = 120) -> bool:
    target = os.path.join(dest, item.path)
    part = target + ".part"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target) and os.path.getsize(target) >= item.min_bytes:
        print(f"skip   {item.path} ({human(os.path.getsize(target))})")
        return True
    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    started = time.time()
    try:
        with requests.get(item.url, headers=headers, stream=True, timeout=timeout) as response:
            if response.status_code not in (200, 206):
                print(f"FAIL   {item.path}: HTTP {response.status_code}")
                return False
            mode = "ab" if have and response.status_code == 206 else "wb"
            if mode == "wb":
                have = 0
            with open(part, mode) as handle:
                for block in response.iter_content(chunk_size=chunk):
                    handle.write(block)
    except requests.RequestException as error:
        print(f"FAIL   {item.path}: {error}")
        return False
    size = os.path.getsize(part)
    rate = size / max(time.time() - started, 1e-9) / 1e6
    if size >= item.min_bytes:
        os.replace(part, target)
        print(f"ok     {item.path} ({human(size)}, {rate:.1f} MB/s)")
        return True
    print(f"short  {item.path} ({human(size)} of at least {human(item.min_bytes)})")
    return False


def checksums(dest: str) -> None:
    out = os.path.join(dest, "checksums.sha256")
    with open(out, "w", encoding="utf-8") as listing:
        for item in ITEMS:
            path = os.path.join(dest, item.path)
            if not os.path.exists(path):
                continue
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 22), b""):
                    digest.update(block)
            listing.write(f"{digest.hexdigest()}  {item.path}\n")
    print(f"checksums written to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data/raw")
    parser.add_argument("--groups", default="smoke")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--checksums", action="store_true")
    args = parser.parse_args()
    wanted = {group.strip() for group in args.groups.split(",") if group.strip()}
    filters = {"smoke": "GSE311173/", "asd": "atlas_reconstruction/GSE250378_",
               "tier1": "GSE292644/", "scn2a": "GSE292644/", "igvf": "igvf/"}
    if wanted - set(filters) - {item.group for item in ITEMS}:
        parser.error("Unknown download group")
    items = [item for item in ITEMS if item.group in wanted or
             any(item.path.startswith(filters[g]) for g in wanted & filters.keys())]
    total = sum(item.min_bytes for item in items)
    print(f"{len(items)} files, at least {human(total)}")
    if args.dry_run:
        for item in items:
            print(f"  {item.group:11s} {item.path:70s} {human(item.min_bytes)}")
        return
    if not fetch_interactome(args.dest):
        failures = ["meta/kg_sentences.json"]
    else:
        failures = []
    failures += [item.path for item in items if not download(item, args.dest)]
    if args.checksums:
        checksums(args.dest)
    if failures:
        print("incomplete:", ", ".join(failures))
        sys.exit(1)
    print("all files complete")


if __name__ == "__main__":
    main()
