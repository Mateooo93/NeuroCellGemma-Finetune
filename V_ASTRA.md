# V Astra

V Astra is a fresh rank-32 LoRA adapter for [CellGemma E4B](https://huggingface.co/google/cellgemma-e4b), revision `6212145e0131d3744171739ea5232afc6aaa7c76`. Its goal is to predict the direction and rank of measured transcriptional changes in neural cells, including responses to targets absent from training.

## Run and inspect

The [detached job](https://modal.com/apps/gaming-oars/main/ap-xtUxoJ2ncGNKdHjqjB7XAA) runs from `infra/modal_astra.py`. Use the nested fine-tuning repository as the working directory. The GPU workspace is `gaming-oars`. The original workspace contains the measured inputs. No credential belongs in this document, the code, or a command saved in shell history.

```bash
modal app list --profile gaming-oars
modal volume ls ncft-runs /v_astra --profile gaming-oars
modal volume get ncft-runs /v_astra/selected.json - --profile gaming-oars
```

The selection file appears after the first successful checkpoint. The run is training only. No test-set scoring or generation job runs. Follow the live app with `modal app logs ap-xtUxoJ2ncGNKdHjqjB7XAA -f --profile gaming-oars`. The detached coordinator runs preflight and training remotely. Closing the terminal after submission does not cancel it.

| File under `ncft-runs:/v_astra/` | Purpose |
| --- | --- |
| `data.json`, `checksums.json` | Study counts, training sign balance and input hashes |
| `processed/<study>/splits.json` | Frozen profile, context, donor, split and perturbation assignments |
| `mean_delta.json` | Training-only shifts by study for global prompts |
| `examples.jsonl` | Tokenized examples, masks and measured labels |
| `experiment.json`, `history.jsonl` | Software, device, hyperparameters, training and held-out losses |
| `adapter/`, `selected.json` | Best development checkpoint and its selection score |
| `native_started`, `native_elapsed_seconds` | Start marker and observed runtime if the process exits normally |

The run is single-use. The coordinator checks the existing run directory. The GPU worker also uses an atomic Modal dictionary entry to prevent a duplicate or preempted call from starting training again. V3 is read only. To reproduce in an empty workspace, provision the three named volumes with the same inputs, install Modal, and run these stages in order, waiting for each to finish.

```bash
modal run -d infra/modal_astra.py::cache_model
modal run -d infra/modal_astra.py::launch
```

The launch step reuses verified derived files under `ncft-runs:/v_astra/` if present. Otherwise it calls `prepare`, which requires the original `ncft-data` volume layout, including the processed h5ad files, raw 10x files, V3 training manifest source and IGVF files. For two workspaces, run `::prepare` on the source first. Transfer the resulting V Astra directory to the authorized training workspace. A V3 adapter was already staged for future comparison, but this training job never loads it. Preflight accepts gzip-compressed examples, checks the uncompressed digest, verifies the interactome, and validates all training records before requesting a GPU. It does not need the raw datasets again.

## Actual build

The data build produced 2,037 matched comparisons and 3,021 tokenized records across 1,038 distinct perturbation labels. Training uses 2,085 rows for 828 labels, comprising 1,411 full-response and 674 residual prompts. Of the 210 withheld targets, 104 are development and 106 are final test. Other records cover withheld donors and replicates. The median prompt is 2,615 tokens. Positive signs make up 58.55% of training labels. No benchmark improvement has been established.

The 33-gene proposed panel has 18 training targets and four additional development targets. SCN2A, FOXP2 and MAP1A are in training. CHD8 is withheld for development, so it cannot serve as an independent final test. The realized coverage is smaller than the earlier estimate based on guide availability.

## What changed since V3

The old training files often paired an individual treated pool with a mean control. Several different rankings could then follow an identical prompt. V Astra builds one mean response per matched condition. It uses the parent package for pooling, prompts and parsing. Each arm uses the same adaptive 3–20 cell pool size and 10,000-count normalization, with a seeded cap of 120 cells per arm for clustering. The cell screen requires 500 detected genes and at most 20% mitochondrial counts where mitochondrial names are present. A condition needs at least six cells per arm. Means from small groups are noisy.

| Source | Comparison and limits |
| --- | --- |
| GSE250378 | Target vs non-targeting controls in the same day and library. D4 library 3 tests replication in a single line. |
| GSE319096 | Matched library controls. Line 553 also differs in lineage, so its score mixes donor and cell type. |
| GSE292644 | SCN2A KO and G1744X have distinct genotype text, a shared gene split, matched organoid controls and a third-batch holdout. |
| GSE186301 | Time-labelled LPS plus IFNG, held donor SFC856-03-04. Drug arms without verified structure labels are excluded. |
| GSE311173 | Donor-matched vehicle controls. BQ0045 held out, TNF withheld across studies. Only the curated library per condition is used. |
| GSE309354 | Interferon vs untreated within each genotype and replicate, RNA features only. Replicate 3 is held out. |
| IGVFDS9825FOBP | H9 marker-positive cells with exactly one positive guide. Match barcodes including lane IDs. Use explicit non-targeting controls. Lanes are pooled and no independent donor is available. |

Marker groups in organoids, mixed cultures and H9 are approximations. The study inputs are public screens, not NOCAP. Prediction matrices, the model's original training datasets, the pilot atlas, validation-only cohorts and inaccessible or unverified screens are excluded.

Targets are assigned globally before computing any average shift. The development and final unseen-target groups are separate. Replicates and donors are reported separately. The full-response prompt is always available. Multi-target studies also use a deterministic subset of global residual prompts with a prior averaged within training target and then across targets. No global prompt is needed at deployment for full-response predictions.

## Training and decision rule

The GPU worker first checks a finite forward pass and memorizes 20 examples using disposable weights. It requires mean token loss below 0.08 and at least 99% teacher-forced token accuracy, and records the exact sequence match count. It restores the initial adapter and discards the optimizer before training. A failed gate stops the run.

Training uses bf16, AdamW, rank 32, alpha 64, dropout 0.05, gradient accumulation 8, peak learning rate 0.00006, cosine decay, and at most three epochs. Each example is weighted by the inverse square root of its target frequency. The objective emphasizes the first 50 gene identities. A quarter of eligible full-response examples in expectation also compare the measured labels with an alternative target prompt on the identical source. Checkpoint selection uses the mean of full token loss and top-50 gene loss on a fixed eight-example development panel twice per epoch. Two consecutive non-improvements trigger early stopping.

The [standalone three-model comparison](EVALUATION.md) uses three seeds and the full frozen evaluation panel. It requires a separate manual launch after training.

The smaller optional comparison code in `prep/astra_eval.py` samples unconditioned prompts at temperature 0.7 with seeds 0 and 1, ending once the first 50 unique valid genes are available or the generation limit is reached. Short lists retain the denominator of 50. For unseen knockdowns, compare signed precision at 50 against both V3 and released CellGemma. Check the same-source, wrong-target margin, overlap across different knockdowns, negative controls and agreement across seeds. Review the simple training-mean baseline too. An adapter with lower loss alone has not established improvement. A claim requires improved measured agreement and preserved specificity. The small audit cannot establish broad generalization or clinical usefulness.

This evaluation follows the concerns raised in [Systema](https://www.nature.com/articles/s41587-025-02777-8) and the [linear baseline comparison](https://www.nature.com/articles/s41592-025-02772-6). The new panel and cutoff differ from the historical pilot, so compare models within the same audit.

## Cost controls

The first startup stopped after 30.45 seconds because an optional Hugging Face activation kernel was unavailable offline. The replacement uses the PyTorch implementation and deducts three minutes from the original five-hour timeout. It uses one H100, up to 4 CPU cores and 48 GiB of host memory. At the [Modal rates](https://modal.com/pricing) checked for this run, that phase is approximately $24.32 at the resource limits. A separate CPU job handles preparation. The worker stops early on stalled validation, and disables configured retries. These are execution limits. Modal reports actual charges separately, including startup, transfer and retained storage. This run does not change account-wide billing settings.
