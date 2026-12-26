"""Matched raw-count pairs for V Astra. No previously tokenized labels are reused.

The processed h5ads are outputs of prep/atlas_reconstruction/build/convert_gse*.py.
The two 10x sources are read directly. Only the six named GEO datasets are eligible.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from neurocell import prompts
from prep.atlas_reconstruction.build.sample_sheet_utils import (
    canonical_gene, read_h5ad_raw_minimal,
)

# Marker-positive subsets are proxies for broad lineages, not annotations.
# Use the pilot excitatory/inhibitory markers for the forebrain organoids.
MARKERS = {
    "GSE292644": {
        "exc_like": ("SLC17A7", "SLC17A6", "TBR1", "SATB2", "NEUROD6"),
        "inh_like": ("GAD1", "GAD2", "SLC32A1", "DLX1", "DLX2", "DLX5"),
    },
    "GSE311173": {
        "astro_like": ("AQP4", "ALDH1L1", "GFAP", "SLC1A3", "SLC1A2"),
        "microglia_like": ("AIF1", "P2RY12", "CX3CR1", "CSF1R", "C1QA"),
        "neuron_like": ("SNAP25", "RBFOX3", "SYT1", "MAP2", "SYN1"),
        "oligo_like": ("OLIG1", "OLIG2", "SOX10", "PLP1", "MBP"),
    },
}


def _tenx(source):
    """10x stores features x cells CSC. Interpret the transpose as CSR."""
    with h5py.File(source, "r") as f:
        m = f["matrix"]
        features = m["features"]
        use = features["feature_type"].asstr()[:] == "Gene Expression"
        names = features["name"].asstr()[:]
        ids = features["id"].asstr()[:]
        use &= np.array([not (name.startswith("DEPRECATED_") or gid.startswith("DEPRECATED_"))
                         for name, gid in zip(names, ids)])
        if not use.any():
            raise ValueError("Missing RNA expression features")
        # Match duplicated names by feature ID order, independent of responses.
        indices = sorted(np.flatnonzero(use), key=lambda i: ids[i])
        unique = {}
        for i in indices:
            unique.setdefault(names[i].strip().upper(), i)
        counts = sparse.csr_matrix(
            (m["data"][:], m["indices"][:], m["indptr"][:]),
            shape=tuple(m["shape"][:][::-1]),
        )
        return counts[:, list(unique.values())], list(unique)


def _read(path, checked_files):
    raw = path.read_bytes()
    if checked_files is not None:
        checked_files[str(path)] = hashlib.sha256(raw).hexdigest()
    with io.BytesIO(raw) as stream:
        if path.suffix == ".h5ad":
            x, _, genes, _ = read_h5ad_raw_minimal(stream)
            genes = [g.strip().upper() for g in genes]
        else:
            x, genes = _tenx(stream)
    if len(genes) != x.shape[1] or len(set(genes)) != len(genes):
        raise ValueError(f"Ambiguous gene axis for {path.name}")
    if not np.issubdtype(x.dtype, np.integer) or not x.nnz or x.data.min() < 0:
        raise ValueError(f"Expected nonnegative integer counts in {path.name}")
    x.eliminate_zeros()
    return x, genes


def _subsets(dataset, x, genes):
    if dataset not in MARKERS:
        return {"": np.arange(x.shape[0])}
    index = {g: i for i, g in enumerate(genes)}
    scores = []
    for markers in MARKERS[dataset].values():
        cols = [index[g] for g in markers if g in index]
        scores.append(np.asarray((x[:, cols] > 0).sum(axis=1)).ravel())
    # Require two different detected markers and no second qualifying lineage.
    positive = np.stack(scores) >= 2
    unique = positive.sum(axis=0) == 1
    return {f"_{label}": np.flatnonzero(positive[i] & unique)
            for i, label in enumerate(MARKERS[dataset])}


def _cap(x, rows, key):
    if len(rows) > 400:
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        rows = np.sort(np.random.default_rng(seed).choice(rows, 400, replace=False))
    return x[rows]


def _group(dataset, context, donor, unit_type, held, control, arms, checks):
    """Read one control once. Every arm must have the same measured genes."""
    control_x, genes = _read(control, checks)
    controls = {suffix: _cap(control_x, rows, control.name + suffix)
                for suffix, rows in _subsets(dataset, control_x, genes).items()}
    del control_x
    for target, text, path in arms:
        x, other = _read(path, checks)
        if genes != other:
            if set(genes) != set(other):
                raise ValueError(f"Incompatible measured genes in {control.name}, {path.name}")
            index = {g: i for i, g in enumerate(other)}
            x = x[:, [index[g] for g in genes]]
        for suffix, rows in _subsets(dataset, x, genes).items():
            ctrl = controls[suffix]
            if min(ctrl.shape[0], len(rows)) < 6:
                print(f"Skipping {path.name}{suffix}: <6 cells on one side", flush=True)
                continue
            yield dict(dataset=dataset, context=f"{dataset}_{context}{suffix}", donor=donor,
                       held_unit=held, unit_type=unit_type, perturbation=target, text=text,
                       genes=genes, ctrl=ctrl, treated=_cap(x, rows, path.name + suffix))


def _screen(root, kg, dataset, checks):
    folder = root / "processed" / dataset
    by_context = defaultdict(dict)
    for path in sorted(folder.glob(f"{dataset}_*.h5ad")):
        context, label = path.stem.removeprefix(dataset + "_").rsplit("_", 1)
        gene = canonical_gene(label)
        if gene in by_context[context]:
            raise ValueError(f"Duplicate target {gene} in {context}")
        by_context[context][gene] = path

    for context, paths in sorted(by_context.items()):
        if dataset == "GSE250378":
            if not re.fullmatch(r"D[024]_Lib[123]", context):
                raise ValueError(f"Unknown GSE250378 context {context}")
            donor, unit, held = "AICS-0090_cl391", "replicate", context == "D4_Lib3"
        else:
            # GSE319096 series matrix, also documented in convert_gse319096.SAMPLES.
            mg, cell = context.split("_", 1)
            n = int(mg.removeprefix("MG"))
            expected = {**dict.fromkeys(range(1, 5), "NPC"),
                        **dict.fromkeys(range(5, 9), "iGLUTs_D7"),
                        **dict.fromkeys(range(9, 13), "iGABAs_D36"),
                        **dict.fromkeys(range(28, 32), "iGLUTs_D21")}
            if expected.get(n) != cell:
                raise ValueError(f"Unknown GSE319096 context {context}")
            # Line 553 also changes lineage. This holdout is confounded.
            held = 9 <= n <= 12
            donor, unit = ("553" if held else "3182"), "donor"
        if "NTC" not in paths:
            raise ValueError(f"Missing NTC for {context}")
        ctrl = paths.pop("NTC")
        arms = []
        for g, path in paths.items():
            if g not in kg:
                print(f"Skipping {path.name}: no KG entry", flush=True)
                continue
            arms.append((g, prompts.knockdown_text(g, kg), path))
        print(f"{dataset} {context}: {len(arms)} matched arms", flush=True)
        yield from _group(dataset, context, donor, unit, held, ctrl, arms, checks)


def _organoids(root, kg, checks):
    dataset = "GSE292644"
    folder = root / "processed" / dataset
    prompt = prompts.knockdown_text("SCN2A", kg)
    for batch in (1, 2, 3):
        ctrl = folder / f"GSM8862765_CTRL_{batch}.h5ad"
        arms = [("SCN2A", f"{prompt}\nGenotype: {desc}",
                 folder / f"GSM8862765_SCN2A_{variant}_{batch}.h5ad")
                for variant, desc in [("KO", "knockout"), ("G1744X", "heterozygous G1744X")]]
        yield from _group(dataset, f"H1_batch{batch}", "H1", "replicate", batch == 3,
                          ctrl, arms, checks)


def _microglia(root, kg, checks):
    dataset = "GSE186301"
    folder = root / "processed" / dataset
    print(f"{dataset}: excluding ATPgS and PGE2 arms without verified structure labels")
    for ctrl in sorted(folder.glob(f"{dataset}_*__Pool_*_Control.h5ad")):
        prefix = ctrl.stem.removesuffix("_Control")
        context = prefix.removeprefix(dataset + "_")
        donor = context.split("__")[0]
        arms = []
        for time in ("24h", "48h"):
            text = (f"Treatment: Lipopolysaccharide (LPS), {time} exposure\n"
                    f"{prompts.cytokine_text('IFNG', kg)} ({time} exposure)")
            # Keep both time points in one perturbation family for splitting.
            arms.append(("LPS_IFNG", text, folder / f"{prefix}_LPSIFNg_{time}.h5ad"))
        yield from _group(dataset, context, donor, "donor", donor == "SFC856-03-04",
                          ctrl, arms, checks)


def _mixed(root, kg, checks):
    dataset = "GSE311173"
    folder = root / dataset
    sheet = Path(__file__).parent / "samples" / f"{dataset}.csv"
    samples = defaultdict(dict)
    with sheet.open(newline="") as src:
        for row in csv.DictReader(src):
            samples[row["donor"]][row["treatment"]] = folder / row["file"]
    # Use one library per condition as in the sample sheet. BQ0045_TNF_2
    # is also on the volume but not verified as independent of BQ0045_TNF_1.
    for donor, paths in sorted(samples.items()):
        arms = [(g, prompts.cytokine_text(g, kg), paths[label])
                for label, g in [("IFN", "IFNG"), ("TNF", "TNF")]]
        yield from _group(dataset, donor, donor, "donor", donor == "BQ0045",
                          paths["MG"], arms, checks)


def _multiome(root, kg, checks):
    dataset = "GSE309354"
    folder = root / dataset
    samples = {}
    for path in folder.glob("GSM*_arc_filtered_feature_bc_matrix.h5"):
        match = re.fullmatch(r"GSM\d+_(KO|WT)_(INF|UNT)([123])_arc_filtered_feature_bc_matrix.h5",
                             path.name)
        if match:
            if match.groups() in samples:
                raise ValueError(f"Duplicate multiome arm {path.name}")
            samples[match.groups()] = path
    for genotype in ("KO", "WT"):
        for rep in ("1", "2", "3"):
            # Never mix KO and WT backgrounds or use accessibility as RNA.
            ctrl = samples[genotype, "UNT", rep]
            arms = [("IFNG", prompts.cytokine_text("IFNG", kg), samples[genotype, "INF", rep])]
            yield from _group(dataset, f"{genotype}_{rep}", "GSE309354_unknown_line",
                              "replicate", rep == "3", ctrl, arms, checks)


def pairs(root: Path, kg: dict, checked_files=None):
    """Yield matched pairs. Caller applies QC, pooling and global target holdouts."""
    root = Path(root)
    for dataset in ("GSE250378", "GSE319096"):
        yield from _screen(root, kg, dataset, checked_files)
    yield from _organoids(root, kg, checked_files)
    yield from _microglia(root, kg, checked_files)
    yield from _mixed(root, kg, checked_files)
    yield from _multiome(root, kg, checked_files)
