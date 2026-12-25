"""Create Ensembl ID -> gene symbol mapping from GENCODE GTF.

Downloads the GENCODE basic annotation GTF (~25MB compressed) and extracts
gene_id -> gene_name pairs. Strips version numbers from Ensembl IDs.

Usage on Modal:
    modal run infra/modal_finetune.py::build_gene_map
"""
import gzip
import re
import sys
from pathlib import Path

GENCODE_URL = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/gencode.v44.basic.annotation.gtf.gz"


def build_gene_map(out_path: str = "/data/meta/ensembl_to_symbol.tsv") -> None:
    """Download GENCODE GTF and extract Ensembl ID -> symbol mapping."""
    import requests

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {GENCODE_URL}...")
    resp = requests.get(GENCODE_URL, stream=True, timeout=120)
    resp.raise_for_status()

    mapping: dict[str, str] = {}
    # Parse GTF line by line from the compressed stream
    import io
    with io.TextIOWrapper(resp.raw, encoding="utf-8") as f:
        # Read through gzip
        with gzip.GzipFile(fileobj=resp.raw) as gz:
            for line in io.TextIOWrapper(gz, encoding="utf-8"):
                if line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 9 or fields[2] != "gene":
                    continue
                attrs = fields[8]
                # Extract gene_id and gene_name from attributes
                gid_match = re.search(r'gene_id "([^"]+)"', attrs)
                gname_match = re.search(r'gene_name "([^"]+)"', attrs)
                if gid_match and gname_match:
                    gid = gid_match.group(1)
                    # Strip version suffix (e.g., ENSG00000001460.18 -> ENSG00000001460)
                    gid_clean = gid.split(".")[0]
                    gname = gname_match.group(1)
                    mapping[gid_clean] = gname

    print(f"Extracted {len(mapping)} gene mappings")

    # Also add versioned IDs
    versioned = {}
    for gid, gname in mapping.items():
        versioned[gid] = gname

    with open(out, "w") as f:
        f.write("ensembl_id\tgene_symbol\n")
        for gid, gname in sorted(mapping.items()):
            f.write(f"{gid}\t{gname}\n")

    print(f"Wrote {len(mapping)} mappings to {out}")


def load_gene_map(path: str = "/data/meta/ensembl_to_symbol.tsv") -> dict[str, str]:
    """Load Ensembl ID -> symbol mapping from TSV."""
    mapping = {}
    with open(path) as f:
        next(f)  # skip header
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2:
                mapping[parts[0]] = parts[1]
    return mapping


def map_ensembl_to_symbols(ensembl_ids: list[str], mapping: dict[str, str]) -> list[str]:
    """Map Ensembl IDs (with or without version) to gene symbols."""
    result = []
    for eid in ensembl_ids:
        # Strip version suffix
        clean = eid.split(".")[0]
        symbol = mapping.get(clean, eid)  # fallback to original if not found
        result.append(symbol)
    return result


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/data/meta/ensembl_to_symbol.tsv"
    build_gene_map(out)
