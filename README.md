
This repo contains the whole pipeline for CellGemma's finetune.

CellGemma is a model from Google DeepMind built on the Gemma 4 E4B architecture. It doesn't include perturbation fine-tuning data or pretrained 'ExpressionDecoders' for post-mitotic human brain neurons. While its Stage 1 pre-training corpus incorporates general brain and neural single-cell atlases (via CELLxGENE and the Human Cell Atlas), its Stage 2 perturbation fine-tuning relies almost exclusively on proliferating cancer cell lines and peripheral immune cells (e.g., K562, Jurkat, A549, MCF7, and PBMCs).

This finetune takes care of this by adapting CellGemma's two-stage residual prediction framework specifically for central nervous system (CNS) biology, enabling accurate in silico perturbation modeling across primary neurons, iPSC-derived neural subtypes, and single-nucleus RNA-seq (snRNA-seq) brain datasets.

## Why is a FineTune of CellGemma nessecery for neuroscience research? 

CellGemma as is, wasn't really trained neuro neroscience research, although its good for cancer cell lines and peripheral immune cells (e.g., K562, Jurkat, A549, MCF7, and PBMCs), it lacks alot of neuroscience-related data in its training data:

1. Absence of Post-Mitotic Neuronal Perturbations: Standard CellGemma fine-tuning splits (tahoe, l1000, sciplex, nadig, norman, etc.) lack primary neuronal and glial perturbation data. Proliferating cancer cell lines exhibit fundamentally different baseline transcriptional programs and stress responses than non-dividing neurons.

2. No Brain-Calibrated ExpressionDecoders: None of the 13 default Stage 2 MLP decoders are trained on neuronal assays or snRNA-seq distributions, preventing accurate continuous log-fold change (LFC) reconstruction for brain tissue.

3. Mismatched Mean-Shift Baselines: CellGemma predicts expression residuals relative to an average perturbation response. Applying oncology- or PBMC-derived mean-shift baselines to brain datasets skews downstream gene ranking.

4. snRNA-seq & Brain-Specific Transcriptomics: Frozen human brain tissue relies heavily on single-nucleus sequencing, which has distinct ambient RNA profiles and nuclear-enriched transcript distributions compared to whole-cell scRNA-seq.


## LoRa finetuning data:

| Set | What it is | Role |
|---|---|---|
| NOCAP brain organoids | 3.6M cells, 60 telencephalic CRISPR conditions | primary training |
| GSE311173 | iPSC glia with microglia, interferon-gamma or TNF, 48 h | training |
| GSE309354 | iPSC microglia, interferon-gamma, 24 h | training |
| GSE186301 | iPSC microglia, LPS plus interferon-gamma, 24/48 h | training |
| GSE309355 | Primary cortical slices, interferon-gamma, 6 h | validation, restricted |
| Velmeshev 2023 | developing cortex atlas, 709,372 nuclei | continued pre-training |
| CHD8 organoids | day-50 organoids, two knockout and two control lines | validation only |
| Valproate organoids | 26,499 cells | validation only |

This table includes all of the datasets that NeroCellGemma will be trained on.

Tahoe-100M, SciPlex 3, EmeraldBay, LINCS L1000, Norman, Nadig/Replogle, the Virtual Cell Challenge, Parse, Dong and TISCH2 are excluded from this data because they're already in the base model's training data.

## PipeLine