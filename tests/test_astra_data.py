"""Cross-study integrity, split and objective checks for V Astra."""
from collections import defaultdict

import numpy as np
import pytest
from scipy import sparse

from prep import astra_data as data, astra_train as train


def test_cross_study_target_assignment_is_global():
    rows = [dict(dataset=study, perturbation=g, held_unit=hold, unit_type="replicate")
            for study in ["IGVF", "GSE250378"]
            for g in ["ADNP", "PTEN", "SCN2A", *map(str, range(75))]
            for hold in [False, True]]
    targets = data.assign(rows)
    sets = defaultdict(set)
    for r in rows:
        sets[r["split"]].add(r["perturbation"])
    assert sets["dev"] == sets["dev_both"]
    assert sets["test"] == sets["both"]
    assert sets["train"] == sets["replicate"]
    assert len(sets["test"] | sets["dev"]) >= .2*len(targets)
    assert not sets["train"] & (sets["dev"] | sets["test"])
    assert not sets["dev"] & sets["test"]
    assert {"ADNP", "PTEN"} <= (sets["dev"] | sets["test"])


def test_train_only_mean_is_balanced_and_gene_aligned():
    def row(g, value, split="train", genes=("X","Y")):
        return dict(dataset="s", genes=genes, perturbation=g, split=split,
                    ctrl=np.zeros(2), expr=np.array(value))
    rows = [row("P", [2,3]), row("P", [4,5]), row("Q", [2,1], genes=("Y","X")),
            row("Z", [999,999], "test"), row("Q", [999,999], "donor")]
    means, multi = data.priors(rows, {"X":0, "Y":1})
    assert means == {"s":{"X":2., "Y":3.}}
    assert multi == {"s"}
    assert data.ranking(np.array([2.,-3.,0.]), ["A","B","C"]) == "-B +A"


def test_qc_and_no_unpaired_controls():
    x = np.ones((3, 505), dtype=int)
    x[0, 0] = 1000
    x[1, 0:20] = 0
    kept = data.quality(sparse.csr_matrix(x), ["MT-CO1"]+list(map(str, range(504))))
    assert kept.shape == (1, 505)
    with pytest.raises(ValueError):
        list(data.collect([dict(dataset="NOCAP", context="excluded")], set()))


def test_validation_rejects_duplicate_inputs_held_donor_and_leak(monkeypatch):
    monkeypatch.setattr(train, "STUDIES", {"A"})
    rows = [dict(dataset="A", split=split, perturbation=str(i), context=str(i),
                 input_ids=[i]+[3]*401, n_prompt_tokens=1, labels=[-100]+[3]*401,
                 held_unit=False, donor="D", unit_type="donor")
            for i,split in enumerate(("train","dev","test"))]
    assert train.validate(rows) == rows[:1]
    for patch in (dict(held_unit=True), dict(perturbation="0"), dict(input_ids=rows[0]["input_ids"])):
        with pytest.raises(ValueError):
            train.validate([*rows[:2], dict(rows[2], **patch)])


def test_masked_loss_matches_tiny_gemma():
    pytest.importorskip("peft")
    train.smoke()
