"""End-to-end verification tests for convert_gse292644, convert_gse250378, convert_gse319096.

Uses real live-fetched schema files where tiny:
  - GSE292644: real GSM8862765_CTRL_1_features.tsv.gz (37,143 rows incl. DEPRECATED_ENSG*)
  - GSE250378: real GSM7978117/123/129 *_pcr.h5ad.gz (D0/D2/D4 Lib1, 91 guides)
  - GSE319096: real GSM9510622_MG1_GDO_genes.txt.gz (115 guides incl. _GRNA, SUV420H1, negCONTROL)
"""

from __future__ import annotations

import csv
import gzip
import pathlib
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp

SCRATCH = pathlib.Path("/home/mateo/.gemini/antigravity/brain/b27f8bd2-fc79-4a77-8b5a-fe684e076cd8/scratch")
BUILD = SCRATCH / "NeuroCellGemma-Finetune" / "prep" / "atlas_reconstruction" / "build"
META = SCRATCH / "geo_meta"
SMALL = SCRATCH / "data_small"
PY = sys.executable

sys.path.insert(0, str(BUILD))
from sample_sheet_utils import check_integer_counts, read_h5ad_raw_minimal, write_h5ad_minimal  # noqa: E402
from convert_gse319096 import parse_guide_target  # noqa: E402


def verify_h5ad_and_csv(csv_path: pathlib.Path, h5ad_dir: pathlib.Path) -> list[dict[str, str]]:
    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, f"empty CSV {csv_path}"
    for r in rows[:5]:
        fp = h5ad_dir / r["file"]
        assert fp.exists(), f"missing h5ad {fp}"
        X, bcs, genes, slot = read_h5ad_raw_minimal(fp, prefer_barcode_col=False)
        assert slot == "X", f"expected X slot, got {slot}"
        assert X.shape == (len(bcs), len(genes)), f"shape mismatch in {fp}"
        assert check_integer_counts(X), f"non-integer counts in {fp}"
        assert all(g == g.upper() for g in genes), f"non-uppercase gene in {fp}"
        assert len(set(genes)) == len(genes), f"dup genes in {fp}"
        assert not any(g.startswith("DEPRECATED_") for g in genes), f"DEPRECATED gene leaked in {fp}"
        assert int(r["n_cells"]) == X.shape[0]
    return rows


def test_gse292644(tmp: pathlib.Path) -> None:
    raw_dir = tmp / "raw_292644"
    out_dir = tmp / "out_292644"
    sheet = tmp / "GSE292644.csv"
    raw_dir.mkdir(parents=True)

    feat_src = META / "GSM8862765_CTRL_1_features.tsv.gz"
    with gzip.open(feat_src, "rt") as fh:
        n_feat = sum(1 for _ in fh)
    rng = np.random.default_rng(42)
    # Include 45 good cells (>600 genes, low MT) + 55 empty droplets (2-10 UMIs)
    n_good, n_empty = 45, 55
    n_bc = n_good + n_empty
    # Ensure MT-ND1 gene row if present is kept low
    with gzip.open(feat_src, "rt") as fh:
        syms = [ln.split("\t")[1] for ln in fh]
    non_mt = [i for i, s in enumerate(syms) if not s.startswith("MT-") and not s.startswith("DEPRECATED_")]

    for batch in (1, 2, 3):
        for cond in ("CTRL", "SCN2A_G1744X", "SCN2A_KO"):
            pref = f"GSM8862765_{cond}_{batch}"
            shutil.copy(feat_src, raw_dir / f"{pref}_features.tsv.gz")
            bcs = [f"AAACAAGC{batch}{cond[0]}{i:014d}-1" for i in range(n_bc)]
            with gzip.open(raw_dir / f"{pref}_barcodes.tsv.gz", "wt") as fh:
                fh.write("\n".join(bcs) + "\n")
            rows, cols, vals = [], [], []
            for c in range(n_good):
                gidx = rng.choice(non_mt, size=620, replace=False)
                rows.append(gidx)
                cols.append(np.full(gidx.size, c, dtype=np.int32))
                vals.append(rng.integers(1, 5, size=gidx.size, dtype=np.int32))
            for c in range(n_good, n_bc):
                gidx = rng.choice(non_mt, size=3, replace=False)
                rows.append(gidx)
                cols.append(np.full(gidx.size, c, dtype=np.int32))
                vals.append(np.ones(gidx.size, dtype=np.int32))
            m = sp.coo_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(n_feat, n_bc),
                dtype=np.int32,
            )
            with gzip.open(raw_dir / f"{pref}_matrix.mtx.gz", "wb") as fh:
                scipy.io.mmwrite(fh, m)

    subprocess.run(
        [PY, str(BUILD / "convert_gse292644.py"), "--raw-dir", str(raw_dir), "--out-dir", str(out_dir), "--sheet", str(sheet)],
        check=True,
    )
    rows = verify_h5ad_and_csv(sheet, out_dir)
    assert len(rows) == 9, f"expected 9 rows, got {len(rows)}"
    assert all(int(r["n_cells"]) == n_good for r in rows), f"filter mismatch: {[r['n_cells'] for r in rows]}"
    print(f"PASS GSE292644: {len(rows)} files, {rows[0]['n_cells']} kept/sample (filtered out {n_empty} empty droplets)")


def test_gse250378_real_pcr(tmp: pathlib.Path) -> None:
    raw_dir = tmp / "raw_250378"
    out_dir = tmp / "out_250378"
    sheet = tmp / "GSE250378.csv"
    raw_dir.mkdir(parents=True)

    # Use REAL D0_Lib1, D2_Lib1, D4_Lib1 PCR h5ads!
    real_pairs = [
        ("D0_Lib1", "7978114", "7978117"),
        ("D2_Lib1", "7978120", "7978123"),
        ("D4_Lib1", "7978126", "7978129"),
    ]
    rng = np.random.default_rng(7)
    genes = [f"GENE{i}" for i in range(600)]
    for lib, gsm_10x, gsm_pcr in real_pairs:
        pcr_src = SMALL / f"GSM{gsm_pcr}_{lib}_pcr.h5ad"
        pcr_dst = raw_dir / f"GSM{gsm_pcr}_{lib}_pcr.h5ad"
        shutil.copy(pcr_src, pcr_dst)
        # Pick 1,500 real PCR barcodes that actually have unambiguous singlets (>=3, 2x)
        with h5py.File(pcr_src, "r") as f:
            shape = tuple(f["X"].attrs["shape"])
            pX = sp.csr_matrix((f["X"]["data"][:], f["X"]["indices"][:], f["X"]["indptr"][:]), shape=shape)
            pbc = [x.decode() if isinstance(x, bytes) else str(x) for x in f["obs"]["barcode"][:]]
            pgenes = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var"]["gene_id"][:]]
        # Pick up to 25 barcodes per guide with umi >= 3
        chosen = []
        for gi in range(len(pgenes)):
            col = pX[:, gi].toarray().ravel()
            hits = np.flatnonzero(col >= 3)[:25]
            chosen.extend(hits.tolist())
        chosen = sorted(set(chosen))
        # Append "-1" suffix to test cross-library suffix stripping!
        tx_bcs = [f"{pbc[i]}-1" for i in chosen]
        tx_X = sp.csr_matrix(rng.integers(1, 4, size=(len(tx_bcs), len(genes)), dtype=np.int32))
        write_h5ad_minimal(raw_dir / f"GSM{gsm_10x}_{lib}_10X.h5ad", tx_X, tx_bcs, genes)

    code = f"""
import pathlib, sys
sys.path.insert(0, {str(BUILD)!r})
import convert_gse250378 as m
m.LIBRARY_PAIRS = {real_pairs!r}
sys.argv = ["convert_gse250378.py", "--raw-dir", {str(raw_dir)!r}, "--out-dir", {str(out_dir)!r}, "--sheet", {str(sheet)!r}, "--min-cells-per-arm", "1"]
m.main()
"""
    subprocess.run([PY, "-c", code], check=True)
    rows = verify_h5ad_and_csv(sheet, out_dir)
    treatments = {r["treatment"] for r in rows}
    assert "NTC" in treatments, "missing NTC"
    assert "KMT5B" in treatments and "SUV420H1" not in treatments, "SUV420H1 alias not normalized to KMT5B"
    for must in ("MAP1A", "SCN2A", "SPAST", "TRIP12"):
        assert must in treatments, f"missing expected panel gene {must}"
    print(f"PASS GSE250378 (real PCR D0/D2/D4 Lib1 + mock 10X): {len(rows)} rows, {len(treatments)} targets, KMT5B/MAP1A/SCN2A/SPAST/TRIP12/NTC verified")


def test_gse319096_real_guide_names(tmp: pathlib.Path) -> None:
    raw_dir = tmp / "raw_319096"
    out_dir = tmp / "out_319096"
    sheet = tmp / "GSE319096.csv"
    raw_dir.mkdir(parents=True)

    # Unit checks on regex bug fix
    assert parse_guide_target("CHD8_GRNA1") == "CHD8"
    assert parse_guide_target("SUV420H1_GRNA3") == "KMT5B"
    assert parse_guide_target("negCONTROL_GRNA1") == "NTC"
    assert parse_guide_target("SCN2A_4") == "SCN2A"
    assert parse_guide_target("Scrambled") == "NTC"

    with gzip.open(META / "GSM9510622_MG1_GDO_genes.txt.gz", "rt") as fh:
        guides = [ln.strip() for ln in fh if ln.strip()]
    n_guides = len(guides)
    n_genes = 550
    n_cells = 30
    rng = np.random.default_rng(123)
    bcs = [f"ACGT{i:012d}-1" for i in range(n_cells)]

    # Test MG1 with (cells x guides) orientation and MG9 with transposed (guides x cells) orientation!
    for mg, gsm_gex, gsm_gdo, transpose in [("MG1", "9510606", "9510622", False), ("MG9", "9510614", "9510630", True)]:
        with gzip.open(raw_dir / f"GSM{gsm_gex}_{mg}_barcodes.tsv.gz", "wt") as fh:
            fh.write("\n".join(bcs) + "\n")
        with gzip.open(raw_dir / f"GSM{gsm_gex}_{mg}_features.tsv.gz", "wt") as fh:
            for g in range(n_genes):
                fh.write(f"ENSG{g:011d}\tSYM{g}\tGene Expression\n")
        gex_m = sp.csr_matrix(rng.integers(1, 3, size=(n_genes, n_cells), dtype=np.int32))
        with gzip.open(raw_dir / f"GSM{gsm_gex}_{mg}_matrix.mtx.gz", "wb") as fh:
            scipy.io.mmwrite(fh, gex_m)

        # Assign first 12 cells to negCONTROL_GRNA1, next 10 to CHD8_GRNA1, last 8 to SUV420H1_GRNA2
        g_idx_map = {g: i for i, g in enumerate(guides)}
        gdo = np.zeros((n_cells, n_guides), dtype=np.int32)
        gdo[:12, g_idx_map["negCONTROL_GRNA1"]] = 15
        gdo[12:22, g_idx_map["CHD8_GRNA1"]] = 12
        gdo[12:22, g_idx_map["negCONTROL_GRNA1"]] = 2  # runner-up < 1/2
        gdo[22:, g_idx_map["SUV420H1_GRNA2"]] = 10
        gdo_m = sp.csr_matrix(gdo.T if transpose else gdo)
        pref = raw_dir / f"GSM{gsm_gdo}_{mg}_GDO_cells_x_features"
        with gzip.open(f"{pref}.barcodes.txt.gz", "wt") as fh:
            fh.write("\n".join([b[:-2] for b in bcs]) + "\n")  # strip -1 to test normalization!
        with gzip.open(f"{pref}.genes.txt.gz", "wt") as fh:
            fh.write("\n".join(guides) + "\n")
        with gzip.open(f"{pref}.mtx.gz", "wb") as fh:
            scipy.io.mmwrite(fh, gdo_m)

    # Create empty warning skips for remaining libs by catching FileNotFound -> only run on MG1/MG9 via monkeypatch
    code = f"""
import pathlib, sys
sys.path.insert(0, {str(BUILD)!r})
import convert_gse319096 as m
m.SAMPLES = [s for s in m.SAMPLES if s[0] in ("MG1", "MG9")]
sys.argv = ["convert_gse319096.py", "--raw-dir", {str(raw_dir)!r}, "--out-dir", {str(out_dir)!r}, "--sheet", {str(sheet)!r}, "--min-cells-per-arm", "5"]
m.main()
"""
    subprocess.run([PY, "-c", code], check=True)
    rows = verify_h5ad_and_csv(sheet, out_dir)
    assert len(rows) == 6, f"expected 6 rows (2 libs x 3 arms), got {len(rows)}"
    assert {r["treatment"] for r in rows} == {"NTC", "CHD8", "KMT5B"}
    assert {r["donor"] for r in rows} == {"3182__MG1_R1", "553__MG9_R1"}
    print(f"PASS GSE319096 (real GDO guide names, both MTX orientations): {len(rows)} rows, targets={sorted({r['treatment'] for r in rows})}")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ncg_conv_test_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        test_gse292644(tmp)
        test_gse250378_real_pcr(tmp)
        test_gse319096_real_guide_names(tmp)
    print("ALL MOCK + REAL-SCHEMA CONVERTER TESTS PASSED")


if __name__ == "__main__":
    main()
