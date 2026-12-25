from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from prep.build_examples import split_pairs, pool, records
from prep.training.train_lora import partitions

SAMPLES = Path(__file__).parents[1] / "prep/samples/GSE311173.csv"
PLAN = json.loads(SAMPLES.with_suffix(".splits.json").read_text())


def test_split():
    samples = pd.read_csv(SAMPLES)
    result = split_pairs(samples, PLAN)
    assert len(result) == 12
    assert {d for (d, t), s in result.items() if s == "train"} == set(samples.donor) - {"BQ0045"}
    assert all(t == "IFN" for (_, t), s in result.items() if s == "train")
    with pytest.raises(ValueError):
        split_pairs(samples.drop(1), PLAN)


def test_pool():
    from anndata import AnnData
    from scipy.sparse import csr_matrix
    x = np.random.default_rng(42).poisson(2, (90, 1100)).astype("float32")
    a = AnnData(csr_matrix(x))
    a.var_names = ["MT-A"] + [f"G{i}" for i in range(1099)]
    y = pool(a, list(a.var_names), 20, 4, .2)
    assert y.shape == (4, 1100)
    np.testing.assert_allclose(np.expm1(y).sum(axis=1), 10000)


def test_records():
    class Tokenizer:
        unk_token_id = 0
        def convert_tokens_to_ids(self, name):
            assert name == "<turn|>"
            return 9
        def encode(self, text, **kwargs):
            self.text = text
            return [1, 2]
        def decode(self, ids):
            return self.text
    samples = pd.read_csv(SAMPLES)
    splits = split_pairs(samples, PLAN)
    x = {(r.donor, r.treatment): np.array([[1., 2.]]) if r.treatment == "MG"
         else np.array([[3., 1.]]) for r in samples.itertuples()}
    def build():
        return list(records(x, splits, ["A","B"], {"IFNG":"IFNG","TNF":"TNF"}, Tokenizer(), 2, .01))
    groups = partitions(build())
    assert len(groups["train"]) == 5
    x["BQ0045", "TNF"] *= 100
    assert partitions(build())["train"] == groups["train"]
    rows = build()
    assert rows[0]["labels"] == [-100, -100, 1, 2, 9]
    rows[0]["labels"][0] = 1
    with pytest.raises(ValueError):
        partitions(rows)
    rows = build()
    rows[0]["split"] = "donor"
    with pytest.raises(ValueError):
        partitions(rows)


def test_signed_precision():
    from prep.score_pairs import score
    r = dict(perturbation="P", donor="A", profile_id=1, seed=2,
             measured="-B +A", base="+B -B +A", adapter="-B +A")
    result = score([r], {"A", "B"}, 2)
    assert result["macro"]["base_precision"] == .5
    assert result["macro"]["adapter_precision"] == 1
    with pytest.raises(ValueError):
        score([r, r], {"A", "B"}, 2)


def test_tiny_lora(tmp_path):
    pytest.importorskip("peft")
    from transformers import Gemma4TextConfig, Gemma4ForCausalLM
    from prep.training.train_lora import run
    from argparse import Namespace
    model = Gemma4ForCausalLM(Gemma4TextConfig(vocab_size=64, hidden_size=32,
             intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
             num_key_value_heads=1, head_dim=16, global_head_dim=16,
             hidden_size_per_layer_input=0, layer_types=["sliding_attention","full_attention"]))
    rows = [dict(split=s, donor=d, perturbation=t, input_ids=[2,3,4,5],
                 labels=[-100,-100,4,5], n_prompt_tokens=2)
            for s,d,t in [("train","a","A"),("donor","b","A"),
                          ("perturbation","a","B"),("both","b","B")]]
    file = tmp_path / "test.jsonl"
    file.write_text("\n".join(map(json.dumps, rows)))
    args = Namespace(examples=file, rank=2, learning_rate=.001, epochs=1,
                     out=tmp_path / "run", resume=False,
                     balance=False, gradient_accumulation=1)
    result = run(args, model)
    assert result.global_step == 1 and np.isfinite(result.training_loss)
    assert (args.out / "adapter/adapter_model.safetensors").exists()
