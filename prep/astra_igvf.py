"""Read IGVFDS9825FOBP directly, without deserializing untrusted Python objects.

Only the observed release is supported. The hosted CSV sample omits 160 guides.
Selecting singlets on that sample could misclassify cells carrying other guides.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import pickletools
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from neurocell.prompts import knockdown_text


# IGVFFI9448NBQC protocol 4. The first 345 bytes include BINBYTES8's
# length and describe one <f8 C-order NumPy block of cells x guides.
_HEADER_SHA = "aca67a85b06dc9f7efab0562c793151a5f4dee4a3b8ad58285b6a4c6e56f94cf"
_CELLS = 566_699
_GUIDES = 10_160
_CONTROL = "_NTC"
_NEURON = {"STMN2", "MAP2", "DCX", "NEUROD6", "RBFOX3", "TUBB3", "SNAP25", "SYT1"}


def _axes(tail, library):
    """Read only string literals, in their original order. No pickle.load."""
    values = [arg for op, arg, _ in pickletools.genops(tail) if op.name == "SHORT_BINUNICODE"]
    cells = values[8:8 + _CELLS]
    guides = values[9 + _CELLS:-6]
    if (len(cells) != _CELLS or len(set(cells)) != _CELLS or
            not all(re.fullmatch(r"[ACGT]{16}-[1-9][0-9]?", c) for c in cells) or
            values[8 + _CELLS] != "name" or len(guides) != _GUIDES or
            len(set(guides)) != _GUIDES or set(guides) - library.keys()):
        raise ValueError("Mismatch in IGVF assignment axes")
    return cells, guides


def _singlets(values):
    # Any second positive guide, even another guide to the same gene or an
    # excluded control, rules out this cell before the gene lookup.
    if not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("Expected finite nonnegative IGVF assignment counts")
    active = values > 0
    rows = np.flatnonzero(active.sum(axis=1) == 1)
    return rows, active[rows].argmax(axis=1)


def _assignments(path, library, checks):
    if path.stat().st_size != 46_073_788_938:
        raise ValueError("Unexpected IGVF assignment file size")
    with path.open("rb") as f:
        digest = hashlib.sha256(f.read(345))
        if digest.hexdigest() != _HEADER_SHA:
            raise ValueError("Unrecognized assignment layout")
        calls = {}
        for start in range(0, _CELLS, 2048):
            n = min(2048, _CELLS - start)
            block = f.read(8 * n * _GUIDES)
            digest.update(block)
            rows, cols = _singlets(np.frombuffer(block, dtype="<f8").reshape(n, _GUIDES))
            calls.update(zip((start + rows).tolist(), cols.tolist()))
            if start % 65536 == 0:
                print(f"IGVF {start+n}/{_CELLS} cells, {len(calls)} with one guide", flush=True)
        tail = f.read()
        digest.update(tail)
        checks[str(path)] = digest.hexdigest()
    barcodes, guides = _axes(tail, library)
    return {barcodes[i]: guides[j] for i, j in calls.items()}


def _target(row, id_to_gene, kg):
    # Non-targeting rows also carry a nonempty intended_target_name.
    if (row["targeting"], row["type"]) == ("FALSE", "non-targeting"):
        return _CONTROL
    if (row["targeting"], row["type"]) == ("TRUE", "targeting"):
        symbol = id_to_gene.get(row["intended_target_name"])
        if symbol in kg:
            return symbol
    return None


def _select(m, assignments, library, id_to_gene, kg):
    labels = {code: _target(row, id_to_gene, kg) for code, row in library.items()}
    groups = defaultdict(list)
    matched = set()
    for i, raw in enumerate(m["barcodes"][:]):
        cell = raw.decode("ascii")  # retain the lane suffix
        if cell in assignments:
            if cell in matched:
                raise ValueError("Duplicate IGVF expression barcode")
            matched.add(cell)
            target = labels[assignments[cell]]
            if target:
                groups[target].append(i)
    print(f"IGVF {len(matched)} of {len(assignments)} singlets matched, "
          f"{sum(map(len, groups.values()))} eligible, {len(groups[_CONTROL])} NTC", flush=True)
    if len(matched) != len(assignments) or not groups[_CONTROL] or len(groups) < 2:
        raise ValueError("Incomplete IGVF barcode join or missing controls/targets")
    rng = np.random.default_rng(42)
    return {i: label for label, rows in sorted(groups.items()) if len(rows) >= 6
            for i in (rows if len(rows) <= 400 else rng.choice(rows, 400, replace=False))}


def _expression(m, selected, marker_cols):
    """Stream 10x CSC by contiguous cell blocks, materialize selected CSR rows only."""
    features, n = map(int, m["shape"][:])
    pointers = m["indptr"][:]
    data, indices = m["data"], m["indices"]
    if len(pointers) != n + 1 or not np.issubdtype(data.dtype, np.integer):
        raise ValueError("Invalid 10x count matrix")
    labels, parts = [], []
    ordered = np.array(sorted(selected), dtype=np.int64)
    for start in range(0, n, 4096):
        end = min(start + 4096, n)
        ids = ordered[slice(*ordered.searchsorted([start, end]))]
        if not len(ids):
            continue
        sl = slice(pointers[start], pointers[end])
        ptr = pointers[start:end + 1] - pointers[start]
        x = sparse.csr_matrix((data[sl], indices[sl], ptr), shape=(end - start, features))
        x = x[ids - start]
        if np.any(x.data < 0):
            raise ValueError("Negative IGVF RNA counts")
        x.eliminate_zeros()
        positive = x[:, marker_cols].getnnz(axis=1) > 0
        if positive.any():
            parts.append(x[positive])
            labels.extend(selected[i] for i in ids[positive])
    if not parts:
        raise ValueError("No IGVF marker-positive cells")
    return sparse.vstack(parts, format="csr"), np.asarray(labels)


def pairs(root: Path, kg: dict, checked_files=None):
    """One H9 context across sequencing lanes. There is no held-out donor."""
    checks = {} if checked_files is None else checked_files
    folder = Path(root) / "igvf"
    guide_file = folder / "IGVFFI7085MUTI.csv.gz"
    with guide_file.open("rb") as f:
        checks[str(guide_file)] = hashlib.sha256(f.read()).hexdigest()
    with gzip.open(guide_file, "rt", encoding="utf-8-sig") as f:
        library = {row["guide_id"]: row for row in csv.DictReader(f)}
    if len(library) != 10691:
        raise ValueError("Expected 10,691 distinct IGVF guide IDs")
    assignments = _assignments(folder / "IGVFFI9448NBQC.pkl", library, checks)
    path = folder / "IGVFFI6916RLYF.h5"
    # Sequential volume read for the digest, then random access on scratch.
    with tempfile.TemporaryFile(dir="/tmp") as tmp, path.open("rb") as f:
        digest = hashlib.sha256()
        while block := f.read(16 * 1024**2):
            digest.update(block)
            tmp.write(block)
        checks[str(path)] = digest.hexdigest()
        tmp.seek(0)
        with h5py.File(tmp, "r") as h:
            m = h["matrix"]
            feats = m["features"]
            if not np.all(feats["feature_type"][:] == b"Gene Expression"):
                raise ValueError("Expected only RNA features")
            names = [name.strip().upper() for name in feats["name"].asstr()[:]]
            ids = feats["id"].asstr()[:]
            freq = Counter(names)
            # Drop duplicated symbols from both the labels and expression.
            keep = [i for i, name in enumerate(names) if name and freq[name] == 1]
            id_to_gene = {ids[i]: names[i] for i in keep}
            if len(id_to_gene) != len(keep):
                raise ValueError("Ambiguous IGVF feature IDs")
            selected = _select(m, assignments, library, id_to_gene, kg)
            marker_cols = [i for i in keep if names[i] in _NEURON]
            x, labels = _expression(m, selected, marker_cols)
    genes = [names[i] for i in keep]
    x = x[:, keep]
    ctrl = x[labels == _CONTROL]
    if ctrl.shape[0] < 6:
        raise ValueError("Too few neuronal marker-positive IGVF controls")
    counts = Counter(labels.tolist())
    print(f"IGVF neuronal proxy: {ctrl.shape[0]} NTCs, {len(labels)-ctrl.shape[0]} treated, "
          f"{sum(n >= 6 for n in counts.values()) - 1} targets before RNA QC", flush=True)
    for gene, count in sorted(counts.items()):
        if count >= 6 and gene != _CONTROL:
            yield dict(dataset="IGVF", context="IGVF_H9_neuron_like", donor="H9",
                       held_unit=False, unit_type="single", perturbation=gene,
                       text=knockdown_text(gene, kg), genes=genes,
                       ctrl=ctrl, treated=x[labels == gene])
