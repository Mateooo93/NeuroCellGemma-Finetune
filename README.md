# NeuroCellGemma development pipeline

## V Astra and V4 handoff, 2026-12-26

Read [V Astra training](V_ASTRA.md), [the three-model evaluation](EVALUATION.md) and [the new data and weighting audit](ASTRA_RESEARCH.md) before planning another run. A separate agent owns V4. A second Modal app is expected. Confirm the workspace, app ID and output path before acting. V4 is a separate V3 warm start. Its default inference path must reconstruct the V3-merged base before loading the V4 adapter. Keep Astra's frozen splits, outputs and training budget separate.

See [the current run guide](DEVELOPMENT.md) before following older setup instructions. See [the fine-tune plan](../docs/finetune-plan.md) for the budget-aware execution plan and [the dataset tiers](../docs/finetune-datasets.md) for the full dataset inventory.

CellGemma is a model from Google DeepMind built on the Gemma 4 E4B architecture. It doesn't include perturbation fine-tuning data or pretrained 'ExpressionDecoders' for post-mitotic human brain neurons. While its Stage 1 pre-training corpus incorporates general brain and neural single-cell atlases (via CELLxGENE and the Human Cell Atlas), its Stage 2 perturbation fine-tuning relies almost exclusively on proliferating cancer cell lines and peripheral immune cells (e.g., K562, Jurkat, A549, MCF7, and PBMCs).

This project tests whether we can address this by adapting CellGemma's two-stage residual prediction framework specifically for central nervous system (CNS) biology, with the goal of improving in silico perturbation modeling across primary neurons, iPSC-derived neural subtypes, and single-nucleus RNA-seq (snRNA-seq) brain datasets.

## Why is a FineTune of CellGemma nessecery for neuroscience research?

CellGemma as is, wasn't really trained neuro neroscience research, although its good for cancer cell lines and peripheral immune cells (e.g., K562, Jurkat, A549, MCF7, and PBMCs), it lacks alot of neuroscience-related data in its training data:

1. Absence of Post-Mitotic Neuronal Perturbations: Standard CellGemma fine-tuning splits (tahoe, l1000, sciplex, nadig, norman, etc.) lack primary neuronal and glial perturbation data. Proliferating cancer cell lines exhibit fundamentally different baseline transcriptional programs and stress responses than non-dividing neurons.

2. No Brain-Calibrated ExpressionDecoders: None of the 13 default Stage 2 MLP decoders are trained on neuronal assays or snRNA-seq distributions, preventing accurate continuous log-fold change (LFC) reconstruction for brain tissue.

3. Mismatched Mean-Shift Baselines: CellGemma predicts expression residuals relative to an average perturbation response. Applying oncology- or PBMC-derived mean-shift baselines to brain datasets skews downstream gene ranking.

4. snRNA-seq & Brain-Specific Transcriptomics: Frozen human brain tissue relies heavily on single-nucleus sequencing, which has distinct ambient RNA profiles and nuclear-enriched transcript distributions compared to whole-cell scRNA-seq.

## Candidate datasets and current use (updated 2026-12-23)

Full detail and tiering in `../docs/finetune-datasets.md`. All downloads on Modal (`modal run infra/modal_finetune.py::fetch`), not locally. Summary:

| Set | What it is | Role | Status |
|---|---|---|---|
| **GSE292644** | **SCN2A KO + het LOF, forebrain organoids, 1.7 GB** | **Tier 1 training** | **NEW: raw 10x MTX, blueprint gene** |
| **GSE250378** | 87 ASD genes CRISPRi, 86,551 cells, iPSC neurons | **Tier 1 training** | usable, raw 10x MTX, 7.0 GB |
| **GSE319096** | 23 NDD genes CRISPR-KO, 35,777 cells, iPSC neurons | **Tier 1 training** | usable, raw 10x MTX, 5.2 GB |
| **GSE284197** | 44 TFs Perturb-seq, 129,003 cells, cortical neurons | **Tier 2 training** | h5ad public, counts layer unverified |
| **Li 2023 CHOOSE** | 35 ASD genes KO, 49,754 cells, organoids | **Tier 2 training** | Seurat RDS, needs R, counts unverified |
| **Paulsen 2022** | CHD8/ARID1B/SUV420H1 het KO, 745k cells | **Tier 2 training** | SCP1129, count-level access to verify |
| **Fleck 2023** | 20 TFs (incl MYT1L, TBR1), 22,449 cells, organoids | **Tier 2 training** | Seurat RDS, needs R |
| **GSE271853** | 26 regulators CRISPRi + 8 ASD mutation lines | Tier 2/continued pre-training | Seurat RDS, needs R |
| **Morphogen screens** (E-MTAB-15622/15667) | 22+97 chemical conditions, neural organoids | **Tier 4 drug arm** | h5ad/RDS, counts unverified |
| GSE311173 | iPSC glia + microglia, IFN/TNF, 6 donors | pipeline test + cytokine arm | **automated**, sample sheet exists |
| **GSE309354** | iPSC microglia, **LRRK2 KO** × IFN | cytokine arm + microglia genetic pert. | **KO gene identified: LRRK2** |
| GSE186301 | iPSC microglia, LPS + IFN | cytokine arm | needs sample sheet |
| GSE309355 | Primary cortical slices, IFN | validation only | restricted, needs R |
| Velmeshev 2023 | developing cortex atlas, 709,372 nuclei | continued pre-training | downloaded |
| CHD8 organoids | day-50, 2 KO + 2 control lines | validation only | not yet downloaded |
| Valproate organoids | 26,499 cells, 2 lines | validation only | CELLxGENE h5ad |
| NOCAP brain organoids | 3.6M cells, 60 telencephalic CRISPR conditions | blocked | restricted, 2.41 TB, no response |
| **NOCAP reconstruction** | 14 public sources, ~238 genetic arms | **the practical path** | manifest + sources.md built |
| Meng 2023 assembloid | 425 NDD genes CRISPR screen | blocked | data on request |
| NOCAP predictions | model-predicted matrices (Zenodo 20077911) | comparison only | never training targets |

**Panel-gene coverage: 14 of 33 confirmed** (SCN2A added via GSE292644 on 2026-12-23). MAP1A and SCN1A remain uncovered — no usable public scRNA-seq perturbation data found. See `../docs/finetune-datasets.md` for the full breakdown.

**Modal pricing (verified 2026-12-23):** L4 ~$0.80/hr (default for LoRA), L40S ~$1.95/hr, A100 40GB ~$2.15/hr. Per-second billing. Full fine-tune cycle ~$5–10 on L4.

Tahoe-100M, SciPlex 3, EmeraldBay, LINCS L1000, Norman, Nadig/Replogle, the Virtual Cell Challenge, Parse, Dong and TISCH2 are excluded from this data because they're already in the base model's training data.
