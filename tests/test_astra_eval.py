"""Small deterministic tests for held-out generation metrics and selection."""
from prep import astra_eval as ae


def row(target, split="test", source="G1 G2", **kw):
    return dict(dataset="screen", donor="A", context="A", perturbation=target,
                kind="knockdown", split=split, regime="unconditioned", source=source,
                silent_gene="ZERO", profile_id=target, input_ids=[1, 2, 3], n_prompt_tokens=2,
                v3_seen=False, **kw)


def test_select_excludes_leaks_and_mismatched_sources(tmp_path):
    cfg = tmp_path / "pilot.csv"
    cfg.write_text("perturbation_id,name,smiles,concentration_um\n"
                   "dr_fluoxetine,fluoxetine,CCCCNC,1\n"
                   "dr_fluoxetine_scrambled,scrambled,,1\n")
    rows = [row("K1"), row("K2"), row("K3", source="G2 G1"), row("K4", "dev"),
            dict(row("K5"), v3_seen=True), dict(row("TNF", "both"), kind="cytokine"),
            row("SCN2A", "replicate"), row("IFNG", "donor")]
    def tokenize(prompt, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": list(prompt.encode())}
    jobs = ae.select(rows, tokenize, {"ZERO": "ZERO"}, cfg)
    assert {r["perturbation"] for r in jobs} == {
        "K1", "K2", "silent", "fluoxetine", "scrambled", "IFNG", "SCN2A", "TNF"}
    assert all(r["source"] == "G1 G2" for r in jobs)
    assert {r["role"] for r in jobs} >= {"tnf", "replicate", "donor"}


def test_paired_scores_compare_correct_and_wrong_targets():
    vocab = {f"G{i}" for i in range(ae.K)}
    positive, negative = (" ".join(sign + x for x in sorted(vocab)) for sign in "+-")
    jobs = [row("K1", measured=positive, mean_prediction=positive, role="test_kd"),
            row("K2", measured=negative, mean_prediction=positive, role="test_kd")]
    generations = {(model, i, seed): job["measured"] if model == "astra" else positive
                   for model in ae.MODELS for i, job in enumerate(jobs) for seed in ae.SEEDS}
    scores = ae.summarize(jobs, generations, vocab)
    assert scores["astra"]["test_kd"]["macro_precision"] == 1
    assert scores["base"]["test_kd"]["macro_precision"] == 0.5
    assert scores["astra"]["test_kd"]["mean_baseline_precision"] == 0.5
    assert scores["v3"]["jaccard"]["test_kd_vs_test_kd"] == 1
    assert scores["astra"]["jaccard"]["test_kd_vs_test_kd"] == 0
    assert scores["v3"]["correct_minus_swapped_precision"] == 0
    assert scores["astra"]["correct_minus_swapped_precision"] == 1


def test_first_direction_and_invalid_words():
    pred, share = ae._prediction("+G1 -G1 +BAD nonsense -G2", {"G1", "G2"})
    assert pred == {"+G1", "-G2"}
    assert share == 3 / 5


def test_deadline_never_calls_model_or_claims_success(tmp_path):
    class EmptyModel:
        def eval(self):
            pass

        def set_adapter(self, adapter):
            assert adapter == "default"

    report = ae.evaluate(EmptyModel(), None, [row("K1", "donor")], {}, tmp_path, 0)
    assert not report["complete"]
    assert report["generations"] == 0
    assert "metrics" not in report
    assert (tmp_path / "evaluation.json").exists()
