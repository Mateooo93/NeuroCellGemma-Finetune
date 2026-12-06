# Agent instructions: fine-tuning CellGemma on brain cells

Written 2026-12-06 for an agent working in this repository. Read it fully before changing anything. It records what the model expects, what data is on disk, what has already been measured, and the checks that must pass.

## 1. What this project is

Fine-tune `google/cellgemma-e4b` so it predicts, for human brain cells, which genes move when an autism risk gene is reduced, a cytokine is added, or an approved drug is applied.

The parent project (`C:\Users\mateo\Projects\neuro-cellgemma`) holds the released-model pilot, the analysis code and the research notes. This repository holds only the fine-tune.

**Do not** train on or tune against the datasets the base model was trained on: Tahoe-100M, SciPlex 3, EmeraldBay, LINCS L1000, Norman CRISPRa, Nadig/Replogle (HepG2, Jurkat, K562, RPE1), Virtual Cell Challenge H1, Parse PBMC, Dong PBMC, TISCH2.

## 2. The model's contract (non-negotiable)

CellGemma is a causal language model, fine-tuned from Gemma 4 E4B (8B total, 4.5B effective). It predicts a **residual** gene list relative to a dataset-wide mean shift.

Prompt body, in this exact order:

```
<fixed instruction sentence>

<perturbation description>

Source: <top 1,000 expressed genes, highest first>

Mean Global prediction: <top 1,000 genes of max(0, control + mean_delta)>
Target:
```

- Wrap the body as `<bos><|turn>user\n<body><turn|>\n<|turn>model\n`.
- Tokenise with `add_special_tokens=False`.
- Sampling for evaluation: `do_sample=True`, `temperature=0.7`, `max_new_tokens=2200` (the model does not end long lists; the authors evaluate the first 1,000 genes).
- Perturbation text:
  - knockdown: `Gene knockdown: ` + the gene's entry in `kg_sentences.json`
  - cytokine: the gene symbol plus its entry
  - drug: `Drug name: ...` newline `Drug SMILES: ...` newline `Concentration: 1.0 uM`
  - combinations: each perturbation written in full, one after another
- Output: alternating `+GENE` / `-GENE`, ordered by magnitude. Each gene is one token; each sign is its own token (~2 tokens per gene).
- Input preprocessing: pool 3–20 cells of the same condition (balanced k-means in 50-PC space), sum raw counts, scale to a common library size, `log1p`, uppercase HGNC symbols from the model's 19,881-gene vocabulary.

The parent package implements all of this. Use it; do not re-implement.

| Function | What it does |
|---|---|
| `neurocell.inputs.build_profiles(X, genes, cell_type, donor, vocabulary, cell_types=..., k=20, n_pcs=50, seed=0)` | pooling, scaling, `log1p` |
| `neurocell.prompts.top_genes(expr, genes, k=1000)` | the `Source:`/`Mean Global` sentences |
| `neurocell.prompts.mean_global_expression(control, genes, mean_delta)` | `max(0, control + mean_delta)` |
| `neurocell.prompts.build_prompt(regime, perturb_text, source, mean_global=None)` | whole prompt body; `regime` is `"global"` or `"unconditioned"` |
| `neurocell.prompts.wrap_prompt(body)` | turn tokens |
| `neurocell.prompts.knockdown_text / cytokine_text / drug_text` | perturbation text |
| `neurocell.parse.parse_output(text, vocabulary)` | text to up/down lists, invalid-token count |
| `neurocell.cellxgene.Atlas(path)` | streams a CELLxGENE `.h5ad` without loading it whole |
| `neurocell.runner.run(...)` | full pilot runner: batches, resume, metrics |

Import it either by installing the parent (`uv pip install -e ..`) or with `sys.path.insert(0, r"C:\Users\mateo\Projects\neuro-cellgemma\src")`.

## 3. Environment

Python 3.12. The parent manifest refuses 3.14, and `torch` wheels are unreliable there.

```bash
uv venv --python 3.12
uv pip install -e .. torch transformers peft datasets accelerate scanpy anndata h5py numpy pandas scipy
```

`transformers` alone is enough to tokenise; `torch` is needed to load the model. In VS Code select `.venv\Scripts\python.exe`, otherwise the editor and the script disagree.

## 4. Data on disk

All under `data/raw/`. Never commit these.

**GSE309354 — iPSC microglia with a genotype-by-interferon design (the first training set)**
- 12 files, `GSM*_arc_filtered_feature_bc_matrix.h5`, about 3.4 GB.
- Two genotypes (KO, WT) × two treatments (INF, UNT) × three replicates.
- Pair **genotype-matched**: `WT_INF` vs `WT_UNT`, `KO_INF` vs `KO_UNT`. Never compare INF against a different genotype's control.
- Files: `GSM9266091/93/95_KO_INF1-3`, `GSM9266097/99/6101_KO_UNT1-3`, `GSM9266103/05/07_WT_INF1-3`, `GSM9266109/11/13_WT_UNT1-3`.

**GSE311173 — iPSC mixed glia plus microglia, 6 donors × 3 treatments**
- 18 files, `GSM9320nnn_BQ00xx_{IFN,MG,TNF}_filtered_feature_bc_matrix.h5`, about 0.9 GB.
- `MG` is the vehicle control. Pair each donor's IFN or TNF sample with that donor's MG sample.
- Manifest: `data/raw/GSE311173/samples.tsv`.

**GSE186301 — iPSC microglia, LPS + interferon-gamma**
- `GSE186301_Counts_ProteinCodingGenes.txt.gz` (49 MB) and `GSE186301_Metadata.txt.gz` (1 MB).
- Two time points, four replicates. Interferon only in combination with LPS.

**Valproate organoids** — `data/raw/valproate/GSE_organoids_VPA.h5ad` (612 MB), 26,499 cells, two iPSC lines.

**Velmeshev 2023 developing cortex** — `data/raw/atlas/velmeshev2023_developing_cortex.h5ad` (5.98 GB). Unperturbed. Use for continued pre-training only.

**GSE309355 — primary cortical slices, interferon-gamma** — `data/raw/GSE309355/*.Rdata.gz` (2.2 GB). Validation only.

**Interactome file** — `data/meta/kg_sentences.json` (30.8 MB, 19,881 genes). Needed for every knockdown and cytokine prompt.

**NOCAP brain-organoid atlas** — not downloaded; access requires a request (Zenodo 17104715). This is the primary brain perturbation set; the fine-tune is limited without it.

## 5. Known results from the released model (the numbers to beat)

Run 2026-12-06 on six pooled profiles (excitatory neurons, inhibitory neurons, microglia; two donors each). Full detail: `../docs/pilot-results.md` and `../results/tables/pilot/`.

- Repeats of one prompt agree 0.149 (global format) and 0.180 (unconditioned) in their top 500 genes.
- Different perturbations agree 0.027 to 0.032. The model is perturbation-specific, about 5–6× better than chance.
- Negative controls sit at 0.014 to 0.017.
- Interferon-gamma on microglia gives textbook interferon genes in both formats (CXCL9, CXCL10, GBP1/4/5, IFITM1/3, STAT1, IDO1, TNFSF10, WARS1).
- Metyrosine and methylphenidate are indistinguishable (0.187 overlap, equal to repeat noise).
- CHD8 and SCN2A knockdowns are the weak point: overlap with each other and with the negative control is 0.037 to 0.043, near chance. **Improving knockdown predictions is the main reason for this fine-tune.**

## 6. How to build a training example

1. Load a treated sample and its matched control (same genotype, same donor, same cell type).
2. `var_names_make_unique()` on both; keep genes in the model's vocabulary, in the same order.
3. Filter cells: at least 500 genes detected; drop high-mitochondrial cells.
4. Pool 20 cells per profile with `build_profiles`.
5. Compute `mean_delta` from the **training split only**, as the average of `perturbed - control` across conditions.
6. Prompt: `Source:` from the control profile; `Mean Global prediction:` from `max(0, control + mean_delta)`.
7. Target: residual `delta = treated - max(0, control + mean_delta)`, rank by `|delta|`, take the top 200–1,000, write `+GENE`/`-GENE` alternating, append the end-of-turn token.
8. Tokenise prompt and target separately; labels are `-100` on the prompt and the target token ids on the target.

Single-condition datasets cannot estimate a dataset-wide mean shift. Use the `unconditioned` prompt (no prior field) and let the target be the full response; say so in the methods.

## 7. Training

- LoRA on the language model only. Start with `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targets `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
- bf16; one L40S is enough. Batch 1–2 with gradient accumulation 8–16; prompts plus targets reach ~3,000 tokens.
- `model.config.use_cache = False`; gradient checkpointing on; `model.enable_input_require_grads()`.
- Learning rate 1e-4, cosine schedule, one to three epochs over examples. Weight by perturbation, not by example.
- Log the loss on held-out perturbations, not just the training loss.
- Record: base-model revision, data files and checksums, split file, LoRA settings, optimiser, steps, seed, GPU.

## 8. Splits (decided before training)

- Hold out at least 20% of perturbations and one donor per dataset.
- Keep the base-model pilot's donors out of training: `4396`, `RL1612`, `RL2122`, `RL2128`, `RL2105`.
- Write `data/processed/<dataset>/splits.json` and keep it in the repository.

## 9. Evaluation

Run the same profiles and seeds through the released model and the fine-tune. Report:

1. Repeat agreement (higher is better).
2. Agreement between different perturbations (lower is better) and against both negative controls.
3. Overlap with real measurements: interferon-stimulated cells, the CHD8 organoids, the valproate organoids.
4. Share of output tokens that are valid gene symbols.
5. Held-out perturbation and held-out donor results.

The fine-tune counts as an improvement only if it wins on (3) without losing (2).

## 10. Order of work, with gates

1. One example built and printed; token ids show sign, gene, sign, gene.
2. All examples for one dataset built; count them, check target lengths, no gene in both directions.
3. One forward pass; loss finite; labels `-100` on the prompt.
4. Overfit 20 examples to near-zero loss; the model reproduces them.
5. Full training and held-out evaluation.

Stop at the first gate that fails and report it.

## 11. Guardrails

- Never train on the test perturbations, the test donor, or the base model's training data.
- Never commit `data/` or `runs/`; they are large.
- Never paste tokens, keys or passwords into code, filenames or commit messages.
- Keep the parent package as the single source of truth for prompts and parsing. If something must change, change it there and update both projects.
- If the training loss falls to near zero while held-out loss rises, stop: the model is memorising the prompts.

## 12. What is still missing

- NOCAP access (request pending).
- A human iPSC-neuron perturbation screen with matched controls (not yet identified).
- The fine-tune itself: nothing has been trained yet.
- A brain-calibrated expression decoder: not needed for ranked-list analysis, needed if continuous expression is ever required.
