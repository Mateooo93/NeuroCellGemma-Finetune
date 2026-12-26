"""Small CPU fixtures for IGVF assignment and expression joins."""
import pickle

import h5py
import numpy as np
import pytest
from scipy import sparse

from prep import astra_igvf as reader


def test_axes_require_exact_ids_and_preserve_order(monkeypatch):
    monkeypatch.setattr(reader, "_CELLS", 2)
    monkeypatch.setattr(reader, "_GUIDES", 2)
    cells = ["A" * 16 + "-1", "A" * 16 + "-24"]
    guides = ["guide-B", "guide-A"]
    tail = pickle.dumps([*map(str, range(8)), *cells, "name", *guides,
                         *map(str, range(8, 14))], protocol=4)
    library = dict.fromkeys(reversed(guides))
    assert reader._axes(tail, library) == (cells, guides)
    with pytest.raises(ValueError):
        reader._axes(tail, {"guide-B": None})


def test_singlets_exclude_doublets_before_mapping():
    x = np.array([[0, 0, 0], [1, 900, 0], [0, 100, 0], [0, 0, 5]], dtype=float)
    rows, cols = reader._singlets(x)
    assert rows.tolist() == [2, 3]
    assert cols.tolist() == [1, 2]
    x[2, 2] = np.nan
    with pytest.raises(ValueError):
        reader._singlets(x)


def test_select_exact_barcode_and_control_type():
    library = {name: dict(targeting=flag, type=kind, intended_target_name="ENSG1")
               for name, flag, kind in [("A", "TRUE", "targeting"),
                                         ("B", "FALSE", "non-targeting"),
                                         ("C", "TRUE", "negative control")]}
    assignments = {f"barcode{i}-{lane}": guide for i in range(6)
                   for lane, guide in enumerate("ABC", 1)}
    barcodes = np.array(list(reversed(assignments)), dtype="S")
    m = {"barcodes": barcodes}
    args = assignments, library, {"ENSG1": "X"}, {"X": ""}
    selected = reader._select(m, *args)
    assert selected == {i: ("X" if i % 3 == 2 else reader._CONTROL)
                        for i in range(18) if i % 3}
    with pytest.raises(ValueError):
        reader._select({"barcodes": barcodes[:-1]}, *args)


def test_expression_stream_handles_sparse_block_boundaries(tmp_path):
    raw = sparse.csr_matrix(([1, 3, 5, 6, 8, 7], ([2, 2, 4095, 4096, 4097, 4097],
                                                  [0, 1, 0, 1, 0, 1])),
                            shape=(4098, 3), dtype=np.int32)
    with h5py.File(tmp_path / "test.h5", "w") as m:
        m["shape"] = raw.shape[::-1]
        m["indptr"] = raw.indptr.astype(np.int64)
        m["indices"] = raw.indices.astype(np.int64)
        m["data"] = raw.data
        x, labels = reader._expression(m, {4097: "C", 4095: "B", 2: "A", 4096: "D"}, [0])
        assert labels.tolist() == ["A", "B", "C"]
        np.testing.assert_array_equal(x.toarray(), raw[[2, 4095, 4097]].toarray())
