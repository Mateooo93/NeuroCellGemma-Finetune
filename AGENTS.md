# Agent instructions: fine-tuning CellGemma on brain cells

## V Astra and V4 handoff, 2026-12-26

Read [V Astra training](V_ASTRA.md), [the three-model evaluation](EVALUATION.md) and [the new data and weighting audit](ASTRA_RESEARCH.md) before planning another run. A separate agent owns V4. A second Modal app is expected. Confirm the workspace, app ID and output path before acting. V4 is a separate V3 warm start. Its default inference path must reconstruct the V3-merged base before loading the V4 adapter. Keep Astra's frozen splits, outputs and training budget separate.

Rewritten 2026-12-09. Updated 2026-12-24 with super-agent breakthrough: panel coverage 14/33 → 29/33, new IGVF dataset (1,408 ASD genes), 5 converter scripts delivered, 2 critical bugs fixed in parent `neurocell/inputs.py`. Full report: `../docs/super-agent-report-2026-12-24.md`. This is the single reference for this repository: what the model expects, every dataset with its URL and size, what has already been measured, the training recipe, the evaluation, and the checks. Read it fully before changing anything.

## 1. What this project is

Fine-tune `google/cellgemma-e4b` so it predicts, for human brain cells, which genes move when an autism risk gene is reduced, a cytokine is added, or an approved drug is applied.

The parent project (`C:\Users\mateo\Projects\neuro-cellgemma`) holds the released-model pilot, the analysis code and the research notes. This repository holds only the fine-tune.

**Never train on or tune against the datasets the base model was trained on**: Tahoe-100M, SciPlex 3, EmeraldBay, LINCS L1000, Norman CRISPRa, Nadig/Replogle (HepG2, Jurkat, K562, RPE1), Virtual Cell Challenge H1, Parse PBMC, Dong PBMC, TISCH2.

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

`transformers` alone is enough to tokenise; `torch` is needed to load the model. In an editor, select `.venv\Scripts\python.exe`, otherwise the editor and the script disagree about which packages exist.

`R` is needed only for two reconstruction sources (GSE271853 and the Li 2023 Seurat objects). Without R, skip those.

## 4. Data: every file, URL and size

`data/raw/` is currently **empty on purpose** — the first download was moved to a machine with faster Wi-Fi. Everything below must be fetched there. `data/` is gitignored; never commit data.

Folder layout (keep it exactly; the paths in this document depend on it):

```
data/raw/GSE309354/       12 gene matrices
data/raw/GSE311173/       GSE311173_RAW.tar
data/raw/GSE186301/       2 text files
data/raw/GSE309355/       Rdata for validation
data/raw/valproate/       organoid h5ad
data/raw/atlas/           Velmeshev 2023 h5ad
data/raw/atlas_reconstruction/   the chosen reconstruction tars
data/raw/nocap_predictions/      Telen-NOCAP prediction h5ad
data/meta/kg_sentences.json
```

### 4.1 Interactome file (required for every knockdown prompt)

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
import shutil
p = hf_hub_download("google/cellgemma-e4b", "kg_sentences.json")
shutil.copy(p, "data/meta/kg_sentences.json")
PY
```

30.8 MB, 19,881 genes. No token is needed; the repository is not gated.

### 4.1b GSE292644 — SCN2A knockout in human forebrain organoids (NEW, added 2026-12-23)

**Blueprint gene SCN2A.** Isogenic SCN2A knockout (KO), heterozygous loss-of-function (G1744X), and matched controls (CTRL), 3 replicates each, in human forebrain organoids. Paper: "The sodium channel SCN2A regulates cortical excitatory and inhibitory neurogenesis" (bioRxiv 2025.01.28.635170).

- Archive: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE292nnn/GSE292644/suppl/GSE292644_RAW.tar` → `data/raw/GSE292644/GSE292644_RAW.tar` (**1.7 GB**)
- Inside: 10x MTX files (barcodes.tsv.gz, features.tsv.gz, matrix.mtx.gz) for 9 conditions:
  - `GSM8862765_CTRL_{1,2,3}` — matched controls
  - `GSM8862765_SCN2A_G1744X_{1,2,3}` — heterozygous LOF
  - `GSM8862765_SCN2A_KO_{1,2,3}` — full knockout
- Raw counts. No R needed. Smallest Tier 1 download.
- Already added to `scripts/fetch_data.py` under group `core` and filter `tier1`/`scn2a`.
- Pair: each KO or G1744X replicate against the matched CTRL replicates.

### 4.2 GSE309354 — iPSC microglia, LRRK2 KO × interferon (KO gene identified 2026-12-23)

**The knocked-out gene is LRRK2** (Leucine-rich repeat kinase 2, Parkinson's disease kinase). Confirmed from the GEO record title: "Inflammatory signaling differentially changes chromatin accessibility and gene expression of the PD-associated kinase LRRK2 between human and mice [multiome]". PubMed ID: 41851867. LRRK2 is **not** one of the 33 panel genes — use this dataset for the interferon arm (WT_INF vs WT_UNT) and as an additional genetic perturbation in microglia (LRRK2 KO vs WT).

Two genotypes (KO, WT) × two treatments (INF, UNT) × three replicates. **Pair genotype-matched**: `WT_INF` vs `WT_UNT`, `KO_INF` vs `KO_UNT`. Never compare treated against a control from another genotype. This is a multiome dataset (GEX + ATAC); use the GEX-seq samples only.

| File (under `data/raw/GSE309354/`) | URL |
|---|---|
| `GSM9266091_KO_INF1_arc_filtered_feature_bc_matrix.h5` | `https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9266nnn/GSM9266091/suppl/GSM9266091_KO_INF1_arc_filtered_feature_bc_matrix.h5` |
| `GSM9266093_KO_INF2_...h5` | same pattern, GSM9266093 |
| `GSM9266095_KO_INF3_...h5` | GSM9266095 |
| `GSM9266097_KO_UNT1_...h5` | GSM9266097 |
| `GSM9266099_KO_UNT2_...h5` | GSM9266099 |
| `GSM9266101_KO_UNT3_...h5` | GSM9266101 |
| `GSM9266103_WT_INF1_...h5` | GSM9266103 |
| `GSM9266105_WT_INF2_...h5` | GSM9266105 |
| `GSM9266107_WT_INF3_...h5` | GSM9266107 |
| `GSM9266109_WT_UNT1_...h5` | GSM9266109 |
| `GSM9266111_WT_UNT2_...h5` | GSM9266111 |
| `GSM9266113_WT_UNT3_...h5` | GSM9266113 |

Total ~3.4 GB; individual files 143–314 MB. Raw counts inside the 10x h5.

### 4.3 GSE311173 — iPSC mixed glia + microglia, six donors × three treatments

Archive: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE311nnn/GSE311173/suppl/GSE311173_RAW.tar` → `data/raw/GSE311173/GSE311173_RAW.tar` (~0.9 GB).

Inside: 18 filtered h5 files named `GSM9320nnn_BQ00xx_{IFN,MG,TNF}_filtered_feature_bc_matrix.h5`. **`MG` is the vehicle control**: pair each donor's IFN or TNF sample with that donor's MG sample. Donors: BQ0032, BQ0033, BQ0036, BQ0042, BQ0044, BQ0045.

If the archive is not usable, the per-sample pattern is `https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9320nnn/<GSM>/suppl/<GSM>_<DONOR>_<TREAT>_filtered_feature_bc_matrix.h5`.

### 4.4 GSE186301 — iPSC microglia, LPS + interferon-gamma

- `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186301/suppl/GSE186301_Counts_ProteinCodingGenes.txt.gz` (49 MB)
- `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186301/suppl/GSE186301_Metadata.txt.gz` (1 MB)

Two time points, four replicates. Interferon only in combination with LPS, so it cannot teach a pure interferon response.

### 4.5 Validation sets (never training)

- GSE309355 primary cortical slices, interferon-gamma: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE309nnn/GSE309355/suppl/GSE309355_HBS_donor1and2untifn_clustered_named.Rdata.gz` (~2.2 GB). Controlled access in the GEO record; counts in a Seurat object, so R needed.
- Valproate organoids: `https://datasets.cellxgene.cziscience.com/3b8876a1-3652-47b4-833f-ac468b3e4770.h5ad` (612 MB, 26,499 cells, two iPSC lines).
- CHD8 organoids: data in the Heliyon paper's supplements, not yet downloaded.

### 4.6 Velmeshev 2023 developing cortex (continued pre-training only)

`https://datasets.cellxgene.cziscience.com/44aa77ee-b420-4aaf-9d8c-4874b558faa7.h5ad` → `data/raw/atlas/velmeshev2023_developing_cortex.h5ad` (5.98 GB). 709,372 nuclei, 106 non-autistic donors, raw counts in `raw/X`, gene symbols in `var/feature_name`.

Never use it as a perturbation set. Keep the pilot's input donors out of any training split: `4396`, `RL1612`, `RL2122`, `RL2128`, `RL2105`.

### 4.7 NOCAP — the intended primary set, currently inaccessible

- Zenodo record 17104715: public record, **restricted files, 2.41 TB**, CC-BY-4.0, owner `JoonAnLab`.
- The access-request form fails (HTTP 500). No mirror exists (Hugging Face, DataCite, Wayback all checked).
- Contacts, verified from the archived preprint page: Joon-Yong An `joonan30@korea.ac.kr` (Zenodo owner), Minji Jeon `mjjeon@korea.ac.kr`, Hee Jeong Yoo `hjyoo@snu.ac.kr`, lab `joonanlab@gmail.com`.
- Ask for a Zenodo "Can view" grant or a secret link, scoped to the **telencephalic perturbed subset of the ExtendedAtlas** — never the whole 2.41 TB, which will not fit anywhere here.
- Filenames the NOCAP code expects: `NOCAP_ExtendedAtlas_Final.h5ad`, `NOCAP_Telen_512k_normalized.h5ad`, `gene_annotation_table.tsv`. The Telen file is normalised, not raw counts.

### 4.8 Reconstruction from public screens (fallback, partially prepared)

`prep/atlas_reconstruction/manifest.csv` (14 sources) and `sources.md` hold the verified inventory. Nine sources are usable; five are blocked. Together they cover about **238 genetic perturbation arms** and 97 chemical conditions, but only **13 of the 33 panel genes**: ANK2, ASH1L, BAZ2B, CHD8, DNMT3A, FOXP1, FOXP2, ILF2, KDM5B, MBD5, MYT1L, POGZ, TBR1. Twenty remain uncovered, including SCN2A, MAP1A and SHANK3 in anything confirmed.

Four sources were chosen for a first build, ~33 GB:

| Source | Accession | Contents | URL |
|---|---|---|---|
| GSE319096 | GSE319096 | 23 NDD genes, 35,777 cells, 32 samples of 10x MTX | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE319nnn/GSE319096/suppl/GSE319096_RAW.tar` (5.2 GB) |
| GSE250378 | GSE250378 | 87 high-confidence ASD genes by CRISPRi, 86,551 cells | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250378/suppl/GSE250378_RAW.tar` (7.0 GB) |
| GSE271853 | GSE271853 | 26 transcriptional regulators, 63,011 guide-assigned NPCs | `https://ftp.ncbi.nlm.nih.gov/geo/samples/` per sample; the archive is a Seurat RDS (~9.3 GB) and **needs R** |
| Li 2023 CHOOSE | E-MTAB-13148 / E-MTAB-13140 | 35 ASD genes, 49,754 cells, Seurat objects | EBI BioStudies; the RDS (~11.3 GB) **needs R** |

Blocked for the record: NOCAP (restricted), Meng 2023 (data on request), and three bulk-only sets (GSE298027 interferon organoids, GSE85417 CHD8 organoids, GSE328749 CRISPR-A organoids).

A reconstruction is **not** NOCAP: different studies, different processing. The manuscript must say "reconstruction from public organoid screens", and comparisons with the published NOCAP model are valid only on shared perturbations.

### 4.9 NOCAP prediction matrices (open; comparison only, never training)

- Zenodo 20077911 (v2, open, CC-BY-4.0): 19 predicted `h5ad`, 1.40–1.79 GB each, including `Telen-NOCAP.h5ad`, `Pan-NOCAP.h5ad`, `Neuro-NOCAP.h5ad`, `BrainCell-NOCAP.h5ad`, plus baselines and comparison models.
- Zenodo 17106100 (open): the v1 set of 10 predicted matrices.

URL pattern: `https://zenodo.org/api/records/20077911/files/Telen-NOCAP.h5ad/content` (1.41 GB).

These are **model predictions, not measured counts**. They must never be used as training targets (that would be distillation). Legitimate uses: cross-model agreement on the same knockdowns, and as the reference for which genes and perturbations the atlas covers.

### 4.10 Download on Modal (recommended; no local download needed)

All data can be downloaded, unpacked and used on Modal, so nothing large crosses a home connection. `scripts/fetch_data.py` is the single source of URLs, sizes and resume logic; the Modal app calls it.

```bash
modal run infra/modal_finetune.py::fetch            # everything (~27 GB)
modal run infra/modal_finetune.py::fetch --groups core,atlas   # 14 GB
modal run infra/modal_finetune.py::extract          # unpack the three tars inside the volume
modal run infra/modal_finetune.py::du               # size per folder
```

- Data volume `ncft-data` at `/data`, run outputs `ncft-runs` at `/runs`, model cache `ncft-hf`.
- Volumes persist between runs; re-running `fetch` skips complete files and resumes partial ones.
- Volume storage is billed while it exists. Delete with `modal volume rm ncft-data` when finished.
- `train` in the same app expects `/data/processed/examples.jsonl` and `prep/training/train_lora.py`; see section 7.

The script below does the same thing outside Modal (VM or laptop).

### 4.10 Fetch script (run on the machine with fast Wi-Fi)

```bash
set -euo pipefail
cd cellgemma-finetune
mkdir -p data/raw data/meta
R=data/raw
get() { curl -sL -C - --retry 5 --retry-delay 5 -o "$2" "$1"; printf '%-62s %8.0f MB\n' "$(basename "$2")" $(($(stat -c %s "$2")/1000000)); }

python - <<'PY'
from huggingface_hub import hf_hub_download
import shutil
shutil.copy(hf_hub_download("google/cellgemma-e4b", "kg_sentences.json"), "data/meta/kg_sentences.json")
PY

for pair in "9266091 GSM9266091_KO_INF1" "9266093 GSM9266093_KO_INF2" "9266095 GSM9266095_KO_INF3" \
            "9266097 GSM9266097_KO_UNT1" "9266099 GSM9266099_KO_UNT2" "9266101 GSM9266101_KO_UNT3" \
            "9266103 GSM9266103_WT_INF1" "9266105 GSM9266105_WT_INF2" "9266107 GSM9266107_WT_INF3" \
            "9266109 GSM9266109_WT_UNT1" "9266111 GSM9266111_WT_UNT2" "9266113 GSM9266113_WT_UNT3"; do
  set -- $pair; mkdir -p $R/GSE309354
  get "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9266nnn/GSM$1/suppl/$2_arc_filtered_feature_bc_matrix.h5" "$R/GSE309354/$2_arc_filtered_feature_bc_matrix.h5"
done

mkdir -p $R/GSE311173 $R/GSE186301 $R/GSE309355 $R/valproate $R/atlas $R/atlas_reconstruction $R/nocap_predictions
get "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE311nnn/GSE311173/suppl/GSE311173_RAW.tar" "$R/GSE311173/GSE311173_RAW.tar"
get "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186301/suppl/GSE186301_Counts_ProteinCodingGenes.txt.gz" "$R/GSE186301/GSE186301_Counts_ProteinCodingGenes.txt.gz"
get "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186301/suppl/GSE186301_Metadata.txt.gz" "$R/GSE186301/GSE186301_Metadata.txt.gz"
get "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE309nnn/GSE309355/suppl/GSE309355_HBS_donor1and2untifn_clustered_named.Rdata.gz" "$R/GSE309355/GSE309355_HBS_donor1and2untifn_clustered_named.Rdata.gz"
get "https://datasets.cellxgene.cziscience.com/3b8876a1-3652-47b4-833f-ac468b3e4770.h5ad" "$R/valproate/GSE_organoids_VPA.h5ad"
get "https://datasets.cellxgene.cziscience.com/44aa77ee-b420-4aaf-9d8c-4874b558faa7.h5ad" "$R/atlas/velmeshev2023_developing_cortex.h5ad"
get "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE319nnn/GSE319096/suppl/GSE319096_RAW.tar" "$R/atlas_reconstruction/GSE319096_RAW.tar"
get "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250378/suppl/GSE250378_RAW.tar" "$R/atlas_reconstruction/GSE250378_RAW.tar"
get "https://zenodo.org/api/records/20077911/files/Telen-NOCAP.h5ad/content" "$R/nocap_predictions/Telen-NOCAP.h5ad"

for f in $(find data/raw -type f -size +10M); do sha256sum "$f" >> data/raw/checksums.sha256; done
du -sh data/raw
```

Expected sizes: GSE309354 3.4 GB total, GSE311173 ~0.9 GB, GSE186301 ~0.05 GB, GSE309355 ~2.2 GB, valproate 0.61 GB, atlas 6.0 GB, GSE319096 ~5.2 GB, GSE250378 ~7.0 GB, Telen-NOCAP 1.41 GB. A much smaller file means the download was cut; `-C -` resumes.

Disk: 30 GB free for the core + validation + atlas; 45 GB with the two reconstruction tars; 60 GB if the RDS sources are added too.

## 5. Known results from the released model (the numbers to beat)

Run 2026-12-06 on six pooled profiles (excitatory neurons, inhibitory neurons, microglia; two donors each). Detail: `../docs/pilot-results.md`, tables in `../results/tables/pilot/`.

- Repeats of one prompt agree 0.149 (global format) and 0.180 (unconditioned) in their top 500 genes.
- Different perturbations agree 0.027 to 0.032. The model is perturbation-specific, about 5–6× chance.
- Negative controls sit at 0.014 to 0.017.
- Interferon-gamma on microglia gives textbook interferon genes in both formats (CXCL9, CXCL10, GBP1/4/5, IFITM1/3, STAT1, IDO1, TNFSF10, WARS1).
- Metyrosine and methylphenidate are indistinguishable (0.187 overlap, equal to repeat noise).
- CHD8 and SCN2A knockdowns are the weak point: overlap with each other and with the negative control is 0.037 to 0.043, near chance. **Improving knockdown predictions is the main reason for this fine-tune.**
- Drug-by-gene reversal cannot be computed from three-seed output: drug and gene consensus lists share 0–1 genes even at the top 25.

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
- Never use the NOCAP prediction matrices as training targets.
- Never commit `data/` or `runs/`.
- Never paste tokens, keys or passwords into code, filenames or commit messages.
- Keep the parent package as the single source of truth for prompts and parsing.
- If training loss falls to near zero while held-out loss rises, stop: the model is memorising the prompts.

## 12. Rebuild the training data from scratch

Order matters: download, unpack, build examples, validate.

```bash
# 1. download (resumable; writes data/meta/kg_sentences.json too)
python scripts/fetch_data.py --dest data/raw --checksums

# 2. unpack the archives that hold per-sample files
tar -xf data/raw/GSE311173/GSE311173_RAW.tar -C data/raw/GSE311173/
tar -xf data/raw/atlas_reconstruction/GSE319096_RAW.tar -C data/raw/atlas_reconstruction/extracted_GSE319096/
tar -xf data/raw/atlas_reconstruction/GSE250378_RAW.tar -C data/raw/atlas_reconstruction/extracted_GSE250378/

# 3. build examples for every dataset that has a sample sheet
python prep/build_all.py --data data/raw

# 4. read the report
cat data/raw/processed/build_report.md
```

`build_all.py` imports the parent project's `neurocell` package. Either install it (`uv pip install -e ..`) or run with `PYTHONPATH=../src`. If `data/raw/meta/kg_sentences.json` is missing, re-run `fetch_data.py`; it is idempotent and adds only what is absent.

The same steps on Modal (volumes already hold the downloads):

```bash
modal run infra/modal_finetune.py::fetch      # idempotent: skips complete files
modal run infra/modal_finetune.py::extract
modal run infra/modal_finetune.py::build      # calls prep/build_examples.py
modal run infra/modal_finetune.py::du
```

### Sample sheets

`prep/samples/<dataset>.csv`, columns `file, donor, treatment`. `treatment` is `MG` for the matched control and `IFN`/`TNF`/… for treated samples of the same donor. `prep/build_all.py` builds every sheet it finds and writes `data/raw/processed/build_report.md` with example counts, prompt lengths, target lengths and a check that labels are masked to the target.

### What is automated, and what is not

| Dataset | Status |
|---|---|
| GSE292644 (SCN2A KO organoids) | **not automated**: needs a sample sheet (CTRL / G1744X / KO × 3 reps); raw 10x MTX, straightforward converter |
| GSE311173 (interferon, TNF, six donors) | **automated**: sheet exists, `build_all.py` produces examples |
| GSE309354 (LRRK2 KO × interferon) | **unblocked 2026-12-23**: KO gene is LRRK2 (confirmed from GEO). Needs a sample sheet; use GEX-seq samples only (multiome). LRRK2 is not a panel gene — use for IFN arm + microglia genetic perturbation diversity |
| GSE186301 (LPS + interferon) | needs a sample sheet built from its metadata file; not written |
| atlas_reconstruction tars (GSE319096, GSE250378) | need converters to the sample-sheet schema; not written |
| NOCAP prediction matrices | comparison only; never examples |

Validation criteria for any build: every record has `labels == -100` on the prompt and token ids on the target; median prompt length is between 1,500 and 3,500 tokens; no gene appears with both signs in one target; example count equals (number of treated profiles) per dataset.

## 13. What is still missing

- The fine-tune itself: nothing has been trained; `training/train_lora.py` does not exist yet.
- A usable human iPSC-neuron perturbation screen with matched controls.
- Converters for the reconstruction tars, and the GSE186301 sheet.
- NOCAP access (email plus Zenodo support ticket; see 4.7).
- A brain-calibrated expression decoder: not needed for ranked-list analysis.

Nothing is running on Modal between sessions. Volumes `ncft-data`, `ncft-runs` and `ncft-hf` persist and are billed while they exist; `modal volume rm ncft-data` deletes the data.
