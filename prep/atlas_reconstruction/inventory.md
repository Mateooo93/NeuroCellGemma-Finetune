# Atlas reconstruction — source inventory

Generated 2026-12-07T11:34:53+00:00 from `data/raw/atlas_reconstruction/*/downloads.csv` and the
per-source probes in `build/probe_*.py`. Every byte count and sha256 below was
computed on the downloaded file, not read from a record.

| source | accession | cells (object) | genes | counts integer? | controls labelled? |
|---|---|---|---|---|---|
| gse250378_asd_crispri | ? | ? | ? | ? | no |
| gse319096_ndd_screen | ? | ? | ? | ? | no |
| gse271853_asd_plus_crispri | GSE271853 | None | None | ? | yes |
| li2023_choose | ? | ? | ? | ? | no |

## 1. GSE250378 — ASD CRISPRi CROP-seq (Sun et al.)

_Probe pending._

## 2. GSE319096 — NDD CRISPR screen (Garcia et al.)

_Probe pending._

## 3. GSE271853 — ASD hiPSC cohort + CRISPRi screen

**Accession:** GSE271853  
**Record:**   
**Object inspected:** `GSE271853_scRNA.SNAP-M5-CRISPRi-norm_final_singlet_ann.20230623.rds`

**Counts location:** Seurat RDS; counts slot to be verified (object name says 'norm')

**Size:** None cells × None genes

**Gene identifiers:** {"note": "gene symbols expected in Seurat rownames (probe pending)"}

**Controls:** {"explicit": true, "where": "GSE271853_i_barcodes.txt.gz target column", "control_guides": 19, "control_names": ["NTC10", "NTC2", "NTC3", "NTC4", "NTC5", "NTC6", "NTC7", "NTC8", "NTC9", "random1", "random10", "random2", "random3", "random4", "random5", "random6", "random7", "random8", "random9"], "n_target_genes": 26}

**Notes / open questions**

- Guide table (long format) gives 63,011 cells with at least one guide UMI.
- Whitelist maps 26 target genes (3 guides each) + 9 NTC + 10 random guides = 97 guides.
- The expression RDS is labelled 'norm' in its file name and is ~9.3 GB; the counts assay is the open question.

## 4. Li 2023 CHOOSE — E-MTAB-13148 / Zenodo 7083558

_Probe pending._

