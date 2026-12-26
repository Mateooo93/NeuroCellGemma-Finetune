# V Astra follow-up research

## What the model sees

The frozen manifests contain 2,085 training records for 828 labels. Of those labels, 762 occur only in the IGVF H9 study. The inverse square root frequency rule in `prep/astra_train.py` boosts the many rare H9 targets. These percentages summarize assigned weights before batch normalization. They do not measure gradient contributions.

| Source | Rows as a share | Current weight | Proposed exponent 0.25 |
| --- | ---: | ---: | ---: |
| IGVF H9 | 57.70% | 80.30% | 70.08% |
| GSE250378 | 35.78% | 16.96% | 25.56% |
| GSE319096 | 4.60% | 1.94% | 3.08% |
| Other four combined | 1.92% | 0.80% | 1.28% |

The primary comparison covers 103 unseen knockdown targets. Only eight have a measurement outside IGVF. A strong overall score would give little evidence for transfer across donors. Keep the original primary score and report sensitivity by study, equal-weight study average and non-IGVF results with target counts.

## Ranked acquisition queue

1. **GSE284197, primary human cortex.** [Ding et al.](https://www.nature.com/articles/s41586-025-09997-7) report four individuals at day seven and two at day zero. The [GEO directory](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284197/suppl/) lists a 4.1 GB screen. The small feature reference has 44 target names including 13 Astra train labels, the development label NFIA and 30 new names. Start with screen.h5ad. Verify donor annotations, count layer, controls and sample overlap before adding any other file. Preserve NFIA for development. Reserve one individual before fitting any priors, and distinguish unseen donor from unseen target. For a completely independent study test, seal the entire study before training and use it only once.
2. **GSE182308, iPSC astrocytes.** The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9633461/) and [GEO manifest](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE182nnn/GSE182308/suppl/filelist.txt) document an additional glial setting. The two vehicle annotation files agree on 30 target names, two controls and an unknown category. Of the 30, one matches Astra training and 29 appear new. Verify pairing to expression matrices. Treat wells as technical units until donor identities are established. Keep stimulated backgrounds separate. The archive is about 485 MB.
3. **GSE178317, iPSC microglia.** [GEO files](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE178nnn/GSE178317/suppl/filelist.txt) show four lanes with paired expression and annotation matrices. Check whether the labels map to controls and genes and whether the same cells appear in other releases. Four lanes do not establish four donors.
4. **GSE124703 and GSE152988, neurons.** The [first manifest](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE124nnn/GSE124703/suppl/filelist.txt) separates neuronal from iPSC data. The two neuronal mapping files lack a direct gene-name column. Require a verified mapping before counting target coverage. The [second manifest](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152988/suppl/filelist.txt) separates inhibition from activation. Do not mix task types. Check overlap with prior releases before use.

Across the first two studies the union is 73 exact names, 14 existing training labels, one development label and 58 provisional additions. Gene aliases, vocabulary, cell quality, donor availability and control matching can reduce this count. These numbers come from metadata, not verified usable training examples. Review reuse terms and the [base model dataset list](https://gemma.ai/models/cellgemma/model-card/) before ingestion. Preserve current validation-only cohorts and all locked dev and test targets across studies.

## Training experiments in priority order

1. Freeze a larger development panel stratified by study and prompt regime. Keep the existing final test untouched. Compare current weighting with an exponent of 0.25 on identical examples, order and token budget. Recalculate shares after new data pass quality checks. Avoid repeatedly sampling small studies to force equal representation.
2. If Astra improves measured agreement and retains specificity, load its rank-32 adapter as trainable on the original pinned base. Use a fresh optimizer, short warm-up, lower peak learning rate and replay of older examples. Check that the reloaded adapter reproduces the parent logits before updating. The existing warm-start helper merges the parent into the base, so exporting just its new adapter loses the parent contribution on a clean base. See [PEFT](https://huggingface.co/docs/peft/package_reference/peft_model) and [continual training research](https://arxiv.org/abs/2403.08763). Replay evidence is from language modeling and needs testing here.
3. If separately funded, compare continuation to fresh LoRA on the same mixture with equal token budgets. Select using development results only. Compare full responses and global residuals separately. No accuracy or cost benefit is assumed.

## Evidence needed for a win

Keep signed precision at 50, the mean baseline and the same-source swapped-target check. Add a training-only context frequency baseline and simple ridge regression with development-only regularization. Score downstream prediction after removing the named target from both rankings and refilling to 50. That sensitivity check requires saving at least 51 distinct genes when available. Predeclare it before generating predictions. Report matched-source counts and shuffle target assignments within each source to assess whether the correct target helps. See [Systema](https://www.nature.com/articles/s41587-025-02777-8) and [linear baseline comparisons](https://www.nature.com/articles/s41592-025-02772-6).

## Reproduce the metadata audit

Run `python scripts/audit_astra_coverage.py` from the nested repository with the local frozen manifests. The ignored folder `data/processed/astra_research` contains the [cortical feature reference](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284197/suppl/GSE284197_feature_ref.csv.gz) saved as ding.gz and the two vehicle annotations from [well 1](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5526nnn/GSM5526487/suppl/) and [well 2](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5526nnn/GSM5526488/suppl/). Verify with `sha256sum -c SHA256SUMS` inside that folder. No expression matrices were downloaded for this audit.

### Recreate the three public metadata fixtures from a fresh checkout

From the fine-tuning repository root, with the frozen split manifests already restored from the Astra run, use the commands below. The private derived examples and full expression matrices are unnecessary for this audit.

```bash
set -e
dest=data/processed/astra_research
mkdir -p "$dest"
base=https://ftp.ncbi.nlm.nih.gov/geo
curl -fsSL "$base/series/GSE284nnn/GSE284197/suppl/GSE284197_feature_ref.csv.gz" -o "$dest/ding.gz"
for item in 7:1 8:2; do
    id="GSM552648${item%:*}"
    file="${id}_10xRNA_Veh_GEMwell${item#*:}_sgRNAcounts.csv.gz"
    curl -fsSL "$base/samples/GSM5526nnn/$id/suppl/$file" -o "$dest/$file"
done
(cd "$dest" && sha256sum -c ../../../scripts/astra_metadata.sha256)
python scripts/audit_astra_coverage.py
```

## Concurrent V4 run

V4 belongs to a separate agent. Its second Modal app is expected. The default `train_v4` in `infra/modal_finetune.py` starts from V3. The helper in `prep/training/train_lora.py` merges V3 into the base before attaching a fresh adapter. Retain the exact parent revision and V3 weights. Reconstruct that merged base before loading a standalone V4 delta and verify it against the training-time model on a fixed prompt. The existing Base/V3/Astra evaluator does not load V4. Check for V4 training overlap before treating any existing test as independent for V4.

The Astra app is `ap-xtUxoJ2ncGNKdHjqjB7XAA` in `gaming-oars`. Training runs detached. Confirm status on Modal before acting. No paid evaluation was launched for Astra. The 85 local tests passed, including a simulated 5,211-generation comparison and small-model adapter switching. Real comparison scores remain unverified. Keep actual billing separate by app ID and count any shared workspace charges against available credits.
