# Development run guide

This guide updates the download defaults and trainer status in the December 9 notes. The genetic experiment remains untrained. The current trainer is a single-treatment pipeline check.

## Data decisions

* Default **smoke** downloads the GSE311173 archive and vocabulary. The [IFN](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9320597), [vehicle](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9320598) and [TNF](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9320599) records for BQ0032 support the sheet labels. Verify the remaining donors before drawing conclusions. Mixed cultures cannot establish neuronal knockdown accuracy.
* **asd** downloads only the [GSE250378](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1053783) raw archive and vocabulary. Before training, verify guide assignments, untreated/non-targeting controls and cell annotations within each differentiation day. Reserve whole target genes across studies and donors before fitting priors. Confirm donor metadata before claiming donor transfer. The separate published differential-expression gzip failed decompression at 20,873,216 bytes. Do not compute benchmark scores from the partial table.
* Keep GSE319096 as a candidate independent screen. Verify target overlap and perturbation modality before comparison. No automatic mixing with CRISPRi. NOCAP predictions remain comparison only. Keep the existing validation exclusions, base-model exclusions and pilot donor exclusions in AGENTS.md. No raw files were removed.

## Local check

Use Python 3.12 and the packages in AGENTS.md with the parent src directory on PYTHONPATH. Run from cellgemma-finetune. The default destination for the vocabulary is data/raw/meta. Use the existing data/meta file with --kg if appropriate.

```bash
export PYTHONPATH="../src:."
python -m pytest -q tests
python scripts/fetch_data.py --dry-run
python scripts/fetch_data.py --groups smoke --checksums
tar -xf data/raw/GSE311173/GSE311173_RAW.tar -C data/raw/GSE311173
python prep/build_all.py --data data/raw --only GSE311173
```

On Modal the equivalent steps are fetch, extract and build in infra/modal_finetune.py. Inspect the built records before allocating a GPU. The training function reads /data/processed/examples_gse311173.jsonl. It has a 30-minute limit for development. GPU time incurs charges even if the run times out. Use a fresh output directory for each experiment. Resume requires a matching epoch checkpoint.

## What to verify

1. Inspect signed token pairs, the final turn token, masked prompt and decoded target. A synthetic 500-gene target produced 3,882 total tokens with the released tokenizer. Profile memory on the actual records.
2. The checked-in split holds out BQ0045 and TNF. With four pooled profiles per sample the expected counts are 20 train, 4 unseen donor, 20 unseen treatment and 4 both. Only IFNG remains in training, so use the unconditioned full-response target. No global prior is estimated. Each treated pool uses its donor's mean pooled vehicle profile. Cells are screened at 500 detected genes and at most 20% mitochondrial counts, an adjustable development threshold. The seed-42 cap samples before pooling. Zero removes the cap and can be very memory intensive.
3. Check a finite loss and verify memorization on the 20 examples before any larger experiment. The default one epoch only tests execution. Stop if held-out loss rises as training loss collapses. Epoch loss on these development sets cannot establish generalization to ASD genes.
4. For paired held-out full-response predictions use python prep/score_pairs.py --help. Compare the same profiles and seeds. Signed precision uses the first 50 unique valid genes, counting the first direction and penalizing short lists. Average within target then across targets. Also check negative controls and agreement between distinct perturbations before calling an improvement. Never use these development metrics to select on a final test set.
