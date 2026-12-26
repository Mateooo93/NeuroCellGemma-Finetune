import json
import time

import pytest

from prep import astra_compare as ac


def make_job(uid, split="test", target="FOO"):
    return dict(uid=uid, input_ids=[2, 4], n_prompt_tokens=2,
                profile_id="profile", split=split, perturbation=target,
                kind="knockdown", regime="unconditioned", dataset="test", context="a", source_id="s",
                astra_seen=False, v3_seen=False, cutoff=500 if split=="pilot" else 50,
                measured=" ".join(f"+G{i}" for i in range(50)),
                mean_prediction=" ".join(f"-G{i}" for i in range(50)))


def test_interrupted_resume_corruption_and_input_guard(tmp_path):
    jobs = [make_job("a"),make_job("b")]
    calls = []

    def generate(group, seed):
        calls.append(seed)
        if len(calls)==2:
            raise TimeoutError
        return {name:[name+str(seed)]*len(group) for name in ac.MODELS}
    args = jobs, {"checkpoint":1}, tmp_path, generate, lambda: None, time.time()+60
    with pytest.raises(TimeoutError):
        ac.collect(*args)
    assert len(list(tmp_path.glob("batch_*"))) == 1
    assert not (tmp_path/"evaluation.json").exists()
    results = ac.collect(*args)
    assert len(results) == 18
    assert calls == [0,1,1,2]
    assert ac.collect(*args) == results and calls == [0,1,1,2]
    with pytest.raises(ValueError,match="inputs changed"):
        ac.collect(jobs, {"checkpoint":2}, *args[2:])
    file = tmp_path/"batch_0001.json"
    values = json.loads(file.read_text())
    values["texts"]["base"][0] = "changed"
    file.write_text(json.dumps(values))
    with pytest.raises(ValueError,match="Corrupt"):
        ac.collect(*args)


def test_selection_scoring_and_all_seeds(tmp_path):
    jobs = [make_job("a"),dict(make_job("b",target="BAR"),v3_seen=True)]
    jobs += [make_job(p, "pilot", p) for p in ac.PILOT]
    results = {(m,j["uid"],s): j["measured"] if m=="astra" and s else j["mean_prediction"]
               for j in jobs for s in ac.SEEDS for m in ac.MODELS}
    vocab = {f"G{i}" for i in range(50)}
    data = ac.report(tmp_path,jobs,results,vocab)
    assert data["panel"]["primary_prompts"] == 1
    assert data["models"]["astra"]["measured"]["primary"]["precision50"] == pytest.approx(2/3)
    assert data["models"]["astra"]["pilot"]["50"]["average"]["kd_repeat"] == pytest.approx(1/3)
    assert data["astra_minus"]["base"]["delta"] == pytest.approx(2/3)
    assert data["models"]["base"]["pilot"]["500"]["average"]["short_rate"] == 1
    assert data["models"]["base"]["pilot_valid_share"] == 1
    assert data["mean_precision50"] == 0
    assert json.loads((tmp_path/"evaluation.json").read_text())["complete"]
    results.popitem()
    with pytest.raises(ValueError,match="Incomplete"):
        ac.summarize(jobs,results,vocab)


def test_prevent_unfinished_run(tmp_path):
    (tmp_path/"v_astra").mkdir()
    (tmp_path/"v_astra/history.jsonl").write_text('{"event":"train","step":400}\n')
    with pytest.raises(RuntimeError,match="moving checkpoint"):
        ac.weights(tmp_path)


def test_native_generation_and_two_adapter_switches(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import Gemma4TextConfig, Gemma4ForCausalLM
    from prep.training.train_lora import attach
    from copy import deepcopy
    torch.manual_seed(42)
    config = Gemma4TextConfig(vocab_size=64,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
            head_dim=16,global_head_dim=16,hidden_size_per_layer_input=0,
            layer_types=["sliding_attention","full_attention"])
    original = Gemma4ForCausalLM(config).eval()
    x = torch.tensor([[2,4,5]])
    paths, references = {}, {}
    with torch.no_grad():
        references["base"] = original(x).logits
        for name,rank in (("v3",16),("astra",32)):
            model = attach(deepcopy(original),rank).eval()
            for n,p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0,0.07)
            paths[name]=tmp_path/name
            model.save_pretrained(paths[name])
            references[name]=model(x).logits
        model=ac.attach_both(original,paths)
        for name in ("v3","astra","v3"):
            model.set_adapter(name)
            model.eval()
            torch.testing.assert_close(model(x).logits,references[name])
            assert not torch.allclose(model(x).logits,references["base"])
            with model.disable_adapter():
                torch.testing.assert_close(model(x).logits,references["base"])

    class Tok:
        pad_token_id=0
        eos_token_id=1
        def convert_tokens_to_ids(self,token):
            return 3
        def batch_decode(self,batch,**kwargs):
            return [" ".join("+G"+str(i) for i in row) for row in batch]
    batch=[make_job("a"), dict(make_job("b"),input_ids=[2,4,5],n_prompt_tokens=3)]
    result=ac.sample_three(model,Tok(),batch,0,set(),time.time()+60,max_tokens=17)
    assert set(result)==set(ac.MODELS)
    assert all(len(items)==2 and all(items) for items in result.values())


def test_order_sign_invalid_and_duplicate_handling():
    assert ac.ranked("-B garbage +B +A -C", {"A","B","C"}, 2) == (["-B","+A"], .75)


def test_oom_retries_all_three_models_in_smaller_batches(monkeypatch):
    torch = pytest.importorskip("torch")
    from contextlib import nullcontext

    class Model:
        def set_adapter(self, name):
            self.name = name
        def disable_adapter(self):
            self.name = "base"
            return nullcontext()
        def eval(self):
            pass

    calls = []
    def sample(model, tok, batch, seed, vocab, deadline, **kwargs):
        calls.append((model.name,len(batch)))
        if model.name == "astra" and len(batch) > 1:
            raise torch.cuda.OutOfMemoryError()
        return [model.name+j["uid"] for j in batch]

    monkeypatch.setattr(ac, "_sample", sample)
    result = ac.sample_three(Model(),None,[make_job("a"),make_job("b")],1,set(),time.time()+60)
    assert result == {m:[m+"a",m+"b"] for m in ac.MODELS}
    assert calls == [(m,n) for n in (2,1,1) for m in ac.MODELS]


def test_full_panel_offline_simulation(tmp_path):
    """Opt-in test. No model predictions or persistent output files are produced."""
    import os
    from pathlib import Path

    if os.environ.get("ASTRA_FULL_CHECK") != "1":
        pytest.skip("Set ASTRA_FULL_CHECK=1 with the local evaluation fixtures")
    from transformers import AutoTokenizer

    root = Path(__file__).resolve().parents[1]
    snapshot = root.parent/".cache/hf/models--google--cellgemma-e4b/snapshots"/ac.REV
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    kg = json.loads((snapshot/"kg_sentences.json").read_text())
    examples = root/"runs/v_astra/examples.jsonl.gz"
    jobs = ac.load_panel(examples, root/"data/processed/pilot_v2",
                         root.parent/"config/pilot_perturbations.csv", tok, kg)
    info = ac.panel_info(jobs)
    assert (info["primary_prompts"],info["primary_targets"],info["batches"]) == (193,103,291)
    assert all(len(j["input_ids"]) == j["n_prompt_tokens"] for j in jobs)

    def simulate(batch, seed):
        # Only the test double can see these labels. Test the scorer's extrema.
        return {name:[j["measured"] if name=="astra" else "" for j in batch] for name in ac.MODELS}

    out = tmp_path/"simulation"
    deadline = time.time()+900
    result = ac.collect(jobs,{},out,simulate,lambda:None,deadline)
    assert ac.collect(jobs,{},out,None,lambda:None,deadline) == result
    summary = ac.report(out,jobs,result,set(kg))
    assert summary["models"]["astra"]["measured"]["primary"]["precision50"] == 1
    assert summary["models"]["base"]["measured"]["primary"]["precision50"] == 0
    assert summary["models"]["astra"]["measured"]["cytokine/IFNG/unconditioned"]["prompts"] == 6
    with (out/"generations.jsonl").open() as f:
        assert sum(1 for _ in f) == 5211
