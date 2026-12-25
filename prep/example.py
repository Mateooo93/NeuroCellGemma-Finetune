import scanpy as sc
import json
import numpy as np
from transformers import AutoTokenizer
import sys
sys.path.insert(0, r"C:\Users\mateo\Projects\neuro-cellgemma\src")

from neurocell.inputs import build_profiles
from neurocell import prompts

ctrl = sc.read_10x_h5("data/raw/GSE309354/GSM9266097_KO_UNT1_arc_filtered_feature_bc_matrix.h5")
ctrl.var_names_make_unique()
trt  = sc.read_10x_h5("data/raw/GSE309354/GSM9266091_KO_INF1_arc_filtered_feature_bc_matrix.h5")
trt.var_names_make_unique()

sc.pp.filter_cells(ctrl, min_genes=500)
sc.pp.filter_cells(trt, min_genes=500)


kg = json.load(open("data/meta/kg_sentences.json"))
vocab = set(kg)                                  # 19,881 names
keep = [g for g in ctrl.var_names if g in vocab and g in trt.var_names]
ctrl, trt = ctrl[:, keep], trt[:, keep]

genes, ctrl_profile, _ = build_profiles(ctrl.X, list(ctrl.var_names),
                                        ["microglia"] * ctrl.n_obs, ["unt1"] * ctrl.n_obs,
                                        vocab, k=20)

_, trt_profile, _ = build_profiles(trt.X, list(trt.var_names),
                                   ["microglia"] * trt.n_obs, ["inf1"] * trt.n_obs,
                                   vocab, k=20)


delta = trt_profile[0] - ctrl_profile[0]          # treated minus control
top = np.argsort(-np.abs(delta))[:200]            # the 200 biggest changes
target = " ".join(("+" if delta[i] > 0 else "-") + genes[i] for i in top)
print(target[:300])

source = prompts.top_genes(ctrl_profile[0], genes)
prompt = prompts.build_prompt("unconditioned", "IFNG\n" + kg["IFNG"].strip(), source)
sequence = prompts.wrap_prompt(prompt)

print("sequence check: ", sequence[-200:])

tok = AutoTokenizer.from_pretrained("google/cellgemma-e4b")

prompt_ids = tok(sequence, add_special_tokens=False)["input_ids"]
target_ids = tok(target + " " + tok.eos_token, add_special_tokens=False)["input_ids"]
print(len(prompt_ids), len(target_ids))
for i in target_ids[:8]:
    print(i, repr(tok.decode([i])))

record = {"input_ids": prompt_ids + target_ids,
          "labels": [-100] * len(prompt_ids) + target_ids}

import json
json.dump(record, open("data/processed/first_example.json", "w"))