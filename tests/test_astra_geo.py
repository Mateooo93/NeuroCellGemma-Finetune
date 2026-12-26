"""Small raw-count fixtures. No network or GPU."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from scipy import sparse

from prep import astra_geo as geo
from prep.atlas_reconstruction.build.sample_sheet_utils import write_h5ad_minimal


def write_arm(path, genes, value):
    x = sparse.csr_matrix(np.tile(np.array(value, dtype=np.int32), (8, 1)))
    write_h5ad_minimal(path, x, range(8), genes)


def write_10x(path, signal):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        features = m.create_group("features")
        features["name"] = [b"GFAP", b"AQP4", b"CHR1", b"X"]
        features["id"] = [b"b", b"a", b"peak", b"DEPRECATED_X"]
        features["feature_type"] = [b"Gene Expression", b"Gene Expression",
                                    b"Peaks", b"Gene Expression"]
        x = sparse.csr_matrix(np.tile([signal, 2, 300, 400], (10, 1)))
        m["shape"] = x.shape[::-1]
        m["data"], m["indices"], m["indptr"] = x.data, x.indices, x.indptr


class GeoPairTests(unittest.TestCase):
    def test_all_studies(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            for ds, context in [("GSE250378", "D4_Lib3"), ("GSE319096", "MG10_iGABAs_D36")]:
                prefix = f"{ds}_{context}_"
                write_arm(processed / ds / (prefix + "NTC.h5ad"), ["X", "Y"], [1, 2])
                write_arm(processed / ds / (prefix + "CHD8.h5ad"), ["Y", "X"], [3, 4])
            for batch in (1, 2, 3):
                for cond in ("CTRL", "SCN2A_KO", "SCN2A_G1744X"):
                    path = processed / "GSE292644" / f"GSM8862765_{cond}_{batch}.h5ad"
                    write_arm(path, ["GAD1", "GAD2"], [2, 1])
            for pool in ("4", "4b"):
                for cond in ("Control", "LPSIFNg_24h", "LPSIFNg_48h", "ATPgS_24h"):
                    path = processed / "GSE186301" / f"GSE186301_SFC854-03-02__Pool_{pool}_{cond}.h5ad"
                    write_arm(path, ["X", "Y"], [1, 2])
            for genotype in ("KO", "WT"):
                for rep in (1, 2, 3):
                    for cond in ("INF", "UNT"):
                        path = root / "GSE309354" / (
                            f"GSM000_{genotype}_{cond}{rep}_arc_filtered_feature_bc_matrix.h5")
                        write_10x(path, rep + (10 if genotype == "WT" else 0))
            sheet = Path(geo.__file__).parent / "samples/GSE311173.csv"
            with sheet.open(newline="") as src:
                for row in csv.DictReader(src):
                    write_10x(root / "GSE311173" / row["file"], 4)

            checks = {}
            rows = list(geo.pairs(root, {g: g for g in ("IFNG", "TNF", "SCN2A", "CHD8")}, checks))
            self.assertEqual(len(checks), 4 + 9 + 6 + 12 + 18)
            self.assertEqual(len(rows), 2 + 6 + 4 + 6 + 12)
            for row in rows[:2]:
                self.assertEqual(list(row["treated"].toarray()[0]), [4, 3])
                self.assertTrue(row["held_unit"])
            self.assertEqual(rows[1]["donor"], "553")
            for row in rows[2:8]:
                self.assertTrue(row["context"].endswith("_inh_like"))
                self.assertEqual(row["perturbation"], "SCN2A")
            for row in rows[8:12]:
                self.assertEqual(row["donor"], "SFC854-03-02")
                self.assertEqual(row["perturbation"], "LPS_IFNG")
                self.assertIn("Lipopolysaccharide", row["text"])
            for row in rows[12:]:
                self.assertEqual(row["genes"], ["AQP4", "GFAP"])
                self.assertEqual((row["ctrl"] != row["treated"]).nnz, 0)
                if row["dataset"] == "GSE311173":
                    self.assertTrue(row["context"].endswith("_astro_like"))
                    self.assertEqual(row["held_unit"], row["donor"] == "BQ0045")
                else:
                    self.assertEqual(row["held_unit"], row["context"].endswith("_3"))

    def test_incompatible_features_rejected(self):
        with TemporaryDirectory() as tmp:
            control = Path(tmp) / "control.h5ad"
            treated = Path(tmp) / "treated.h5ad"
            write_arm(control, ["A", "B"], [1, 2])
            write_arm(treated, ["A", "C"], [1, 2])
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                list(geo._group("GSE250378", "lib", "line", "replicate", False,
                                control, [("gene", "prompt", treated)], {}))

    def test_ambiguous_lineages_excluded(self):
        x = sparse.csr_matrix([[2, 1, 1, 2], [1, 1, 0, 0], [1, 0, 0, 0]])
        result = geo._subsets("GSE292644", x, ["GAD1", "GAD2", "TBR1", "SATB2"])
        self.assertEqual(list(result["_inh_like"]), [1])
        self.assertEqual(list(result["_exc_like"]), [])


if __name__ == "__main__":
    unittest.main()
