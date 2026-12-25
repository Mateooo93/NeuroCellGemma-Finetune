# Atlas reconstruction: verified source inventory

Date of verification: **2026-12-07**. Scope: public single-cell perturbation data from human
neural organoids (plus adjacent human neural cultures where explicitly flagged), intended for a
reconstructed CellGemma fine-tuning atlas. No primary data were downloaded; only records,
metadata, and small supplementary tables were fetched. No statistics were computed.

Machine-readable companion: [`manifest.csv`](manifest.csv) (14 candidate datasets, one row each,
with `status` and `evidence_url`).

---

## 1. How candidates were found

- **GEO / NLM E-utilities** (`esearch`/`esummary`/`efetch`, db `gds`, `pubmed`, `pmc`) for
  `organoid`, `cerebral organoid`, `brain organoid`, `neural organoid`, `assembloid`,
  `Perturb-seq`, `CROP-seq`, `CRISPRi`, `CRISPR screen`, `interferon`, `cytokine`,
  `morphogen`, filtered to *Homo sapiens*.
- **BioStudies / ArrayExpress API** (`https://www.ebi.ac.uk/biostudies/api/v1/studies/<ACC>`)
  for E-MTAB records and their file manifests.
- **Europe PMC REST** and **PMC full text** for data-availability statements.
- **Zenodo API** for NOCAP and the processed objects of Li 2023 and Fleck 2023.
- **ENA portal API** (`filereport`) for raw FASTQ volume of the morphogen screens.
- **Broad Single Cell Portal** (SCP1129) for the Paulsen 2022 count-level data.
- The `joonan-lab/Brain-Organoid-AIVC` README (fetched raw from GitHub) was checked for data
  pointers; it names only the NOCAP Zenodo DOI, the prediction-matrix Zenodo DOI, and a mouse
  atlas DOI — it does **not** enumerate the source cohorts aggregated into NOCAP.

Search was deliberately not restricted to the three named papers. The additional hits that
survived screening are in the manifest (GSE319096, GSE250378, GSE284197, GSE271853,
E-MTAB-15622/15667, Paulsen SCP1129); hits that were bulk RNA-seq or otherwise unusable are kept
as `blocked` rows (GSE298027, GSE85417, GSE328749) so the negative result is auditable.

---

## 2. Status summary

| Dataset | Accession | Status | Why |
|---|---|---|---|
| NOCAP | Zenodo 17104715 | **blocked** | Record exists, `files: []`; no downloadable content |
| Li 2023 (CHOOSE) | E-MTAB-13148 / Zenodo 7083558 | **usable_with_work** | 49,754 cells, 35 ASD genes, Seurat RDS only |
| Meng 2023 (assembloid) | none public | **blocked** | Data "available on request" |
| Fleck 2023 | E-MTAB-11999 / Zenodo 5242913 | **usable_with_work** | 22,449 gRNA-assigned cells, 20 TFs, Seurat RDS |
| Morphogen reproducibility | E-MTAB-15622 | **usable_with_work** | 209,902 cells, 192 samples, processed h5ad + 244 GB raw |
| Morphogen patterning | E-MTAB-15667 | **usable_with_work** | 100,538 cells, 97 conditions, processed RDS + 149 GB raw |
| NDD CRISPR screen | GSE319096 | **usable** | 35,777 cells, 23 genes, per-sample 10x MTX |
| ASD CRISPRi CROP-seq | GSE250378 | **usable** | 86,551 cells, 87 genes, per-sample 10x MTX |
| Cortical TF Perturb-seq | GSE284197 | **usable_with_work** | 129,003 human cells, 44 TFs, h5ad; human raw in dbGaP |
| Paulsen 2022 | SCP1129 / Synapse | **usable_with_work** | >745k cells, ARID1B/SUV420H1/CHD8 het KO; counts on SCP |
| ASD hiPSC cohort + CRISPRi | GSE271853 | **usable_with_work** | 63,011 guide-assigned NPCs, 26 genes, 9.3 GB RDS |
| IFN-γ cortical organoids | GSE298027 | **blocked** | Bulk RNA-seq only |
| CHD8 organoids | GSE85417 | **blocked** | Bulk RNA-seq only (6 samples) |
| Enhancer CRISPR-A | GSE328749 | **blocked** | Bulk RNA-seq of whole organoids |

Status definitions used here:
- **usable** — raw count matrices are public in a standard per-sample format (10x MTX).
- **usable_with_work** — public, but counts are inside processed objects (Seurat/h5ad) that must
  be checked, or raw reads need realignment, or part of the data is access-controlled.
- **blocked** — no public route to the counts, or no single-cell readout.

---

## 3. Per-source records

### 3.1 NOCAP — blocked

- **Record:** Zenodo 17104715, <https://zenodo.org/records/17104715>
- **API fetched:** <https://zenodo.org/api/records/17104715>
- **Title:** *Neural Organoid Cell Atlas with Perturbations (NOCAP)*
- **Licence field:** CC-BY-4.0
- **Description:** 3,643,130 cells; CoreAtlas 1,418,675 cells (14 datasets, 148 samples);
  ExtendedAtlas 2,224,455 cells (26 datasets, 353 samples); neurotypical, genetically perturbed,
  and patient-derived ASD organoids.
- **Files:** `files` array is empty. There is no file manifest, no checksum, no size.
- **Perturbations:** the project brief says 60 telencephalic CRISPR conditions; this cannot be
  inspected from the record.
- **Controls:** claimed only in prose.
- **Evidence sentence:** the Zenodo API returns `files: []`, so no matrix or metadata can be
  downloaded; the access-request flow was independently reported to return HTTP 500.
- **Preprint DOI:** the brief's `10.64898/2026.08.22.746387` did **not** resolve via
  `doi.org` (HTTP 000) and had no PubMed/Europe PMC record on 2026-12-07. Treat the preprint
  citation as unverified until it resolves.

### 3.2 Li et al. 2023 — usable_with_work

- **Citation:** Li et al., *Nature* 2023, doi [10.1038/s41586-023-06473-y](https://doi.org/10.1038/s41586-023-06473-y)
- **Accessions:** E-MTAB-13148 (scRNA-seq + amplicon), E-MTAB-13140 (bulk amplicon),
  E-MTAB-13144 (single-cell multiome); processed objects Zenodo 7083558.
- **Records fetched:**
  <https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-13148>,
  <https://zenodo.org/api/records/7083558>
- **Licence:** Zenodo CC-BY-4.0; ArrayExpress record has no explicit licence field (open).
- **Organism / cells:** *Homo sapiens*; 4-month telencephalic organoids; aRGC, vRGC,
  intermediate progenitors, excitatory neurons.
- **Cells:** 49,754 in the full CHOOSE dataset; 35,203 control cells used for annotation.
- **Perturbations:** dual-gRNA CRISPR knockout of 36 high-risk ASD genes (paper). Supplementary
  Table 1 lists **35 unique gene names** plus CONTROL1/CONTROL2; the 36th name is not recoverable
  from the table.
- **Controls:** non-targeting gRNA and uninduced eCas9 cells, in the same organoid batches.
- **Raw counts:** only processed Seurat objects are public (11.33 GB total:
  `CHOOSE_ASD_GE.rds` 1.94 GB, `CHOOSE_ASD_Modules.rds` 5.09 GB, `CHOOSE_Multiome.rds` 4.30 GB).
  The scRNA-seq FASTQ is **not** fully in ENA: ERP149311 has 213 runs, but only 2 have
  `fastq_ftp`; the rest are amplicon submissions. Counts must therefore come from the RDS.
- **Caveat:** whether the Seurat `counts` slot is raw integer UMI counts is not verified without
  downloading; check before use.
- **Evidence sentence:** BioStudies describes the 36-gene dual-gRNA scRNA-seq experiment and the
  Zenodo record exposes 11.33 GB of Seurat objects; the raw FASTQ route is incomplete.

### 3.3 Meng et al. 2023 — blocked

- **Citation:** Meng et al., *Nature* 2023, doi [10.1038/s41586-023-06564-w](https://doi.org/10.1038/s41586-023-06564-w)
- **Record fetched:** <https://pmc.ncbi.nlm.nih.gov/articles/PMC10567561/>
- **Data availability:** "The data that support the findings of this study are available on
  request from the corresponding author." No GEO/SRA/ArrayExpress accession.
- **Design:** assembloid CRISPR screens of **425 NDD genes** (interneuron generation and
  migration), human subpallial organoids/forebrain assembloids.
- **Why it matters:** this is the largest organoid/assembloid screen found and would probably fill
  many of the 20 uncovered panel genes.
- **Evidence sentence:** the paper's data-availability statement offers only an author request;
  GSE93811 and GSE162170 cited in the paper are input atlases, not this screen.

### 3.4 Fleck et al. 2023 — usable_with_work

- **Citation:** Fleck et al., *Nature* 2023, doi [10.1038/s41586-022-05279-8](https://doi.org/10.1038/s41586-022-05279-8)
- **Accessions:** E-MTAB-11999 (CROP-seq scRNA-seq), E-MTAB-12005 (amplicon), E-MTAB-11997
  (GLI3-KO scRNA-seq), E-MTAB-12002/12003 (multiome), E-MTAB-12006 (CUT&Tag); processed
  objects Zenodo 5242913.
- **Records fetched:**
  <https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-11999>,
  <https://zenodo.org/api/records/5242913>
- **Licence:** Zenodo CC-BY-4.0; ArrayExpress open, no explicit licence field.
- **Organism / cells:** *Homo sapiens*; day-60 mosaic cerebral organoids; NPCs, intermediate
  progenitors, neurons.
- **Cells:** 22,449 with an assigned gRNA.
- **Perturbations:** 20 transcription factors by CROP-seq (Cas9 nuclease, knockout):
  BACH2, BCL11B, E2F2, FOXN4, GLI3, HES1, HOPX, LHX2, MEIS1, MYT1L, NEUROD1, NEUROD6, PAX6,
  SOX1, SOX5, SOX9, ST18, TBR1, ZEB2, ZFPM2. Three gRNAs per target.
- **Controls:** non-targeting gRNA in the same mosaic organoid pools; separate GLI3-KO vs WT
  experiment.
- **Raw counts:** `seurat_objects.tar.gz` 18.24 GB (plus 11.6 MB GRN modules, 15 MB VCF).
  Raw FASTQ is at ENA ERP140159 (18 runs; sizes not reported in the file report).
- **Caveat:** Seurat counts slot not verified; 22,449 is the gRNA-assigned subset, not all cells
  in the object.
- **Evidence sentence:** BioStudies describes CROP-seq of 2-month organoids and Zenodo exposes an
  18.24 GB Seurat archive; the paper reports 20 targets and 22,449 gRNA-assigned cells.

### 3.5 Morphogen reproducibility screen — usable_with_work (raw > 50 GB)

- **Citation:** *Nature Methods* 2026, doi [10.1038/s41592-025-02927-5](https://doi.org/10.1038/s41592-025-02927-5)
- **Accessions:** E-MTAB-15622; raw reads ENA ERP180513; processed data Zenodo 17225179.
- **Records fetched:**
  <https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-15622>,
  <https://www.ebi.ac.uk/ena/portal/api/filereport?accession=ERP180513&result=read_run&fields=run_accession,fastq_bytes,fastq_ftp&format=tsv&limit=0>
- **Licence:** ArrayExpress open, no explicit licence field.
- **Organism / cells:** *Homo sapiens*; neural organoids from WTC, H9, HES3, WIBJ2; 192 samples;
  209,902 cells (paper).
- **Perturbations:** morphogen treatments — CHIR99021, XAV939, SHH/CS24II, purmorphamine, FGF8,
  retinoic acid, BMP4, BMP7, cyclopamine — varying concentration, timing, and combinations;
  22 conditions retained for correlation analysis.
- **Controls:** untreated organoids (one control per plate/batch).
- **Files:** processed `exp1_processed_8.h5ad` 4.87 GB; raw FASTQ **243.6 GB** across 4 runs.
- **Caveat:** h5ad is labelled "processed"; whether it stores raw counts or normalised values
  must be checked. Re-alignment from FASTQ is possible but expensive.
- **Evidence sentence:** BioStudies lists the h5ad and ENA ERP180513; the ENA file report sums to
  243.6 GB.

### 3.6 Morphogen patterning screen — usable_with_work (raw > 50 GB)

- **Citation:** same paper as 3.5.
- **Accessions:** E-MTAB-15667; raw reads ENA ERP182047; processed Zenodo 17225179.
- **Records fetched:**
  <https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-15667>,
  <https://www.ebi.ac.uk/ena/portal/api/filereport?accession=ERP182047&result=read_run&fields=run_accession,fastq_bytes,fastq_ftp&format=tsv&limit=0>
- **Cells:** 100,538 cells from 97 morphogen treatment conditions (paper); 201,104 cells in the
  clustered reproducibility analysis.
- **Perturbations:** the same morphogen panel, 97 conditions.
- **Controls:** untreated organoids, one per plate/batch.
- **Files:** processed RDS 18.13 GB total (`OSMGT_8_after_RSS_annotated_regulons_hPSCs_clean.rds`
  12.50 GB, `4_M_vs_sM_21d_clean.rds` 3.12 GB, `d9_mistr_cleaned.rds` 2.51 GB); raw FASTQ
  **149.1 GB** across 34 runs (31 sized).
- **Caveat:** RDS are Seurat objects with SCENIC regulons; counts slot to be checked.
- **Evidence sentence:** BioStudies lists the three RDS files and ENA ERP182047; the ENA file
  report sums to 149.1 GB.

### 3.7 GSE319096 — usable

- **Record:** <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE319096>;
  fetched metadata: <https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id=200319096&retmode=json>
- **Citation:** Garcia et al., *Nature Neuroscience* 2026, doi
  [10.1038/s41593-026-02247-7](https://doi.org/10.1038/s41593-026-02247-7)
- **Design:** pooled CRISPR knockout of a 29-gene NDD library in hiPSC-derived iNPCs, immature and
  mature iGLUTs, and iGABAs; 10x 5′ v2 with CRISPR barcode kit.
- **Cells:** 35,777 used downstream (12,107 iNPC; 3,171 immature iGLUT; 11,802 mature iGLUT;
  8,697 mature iGABA).
- **Perturbations:** 23 genes successfully profiled, plus scrambled gRNA. The 23 are:
  ARID1B, ASH1L, ASXL3, BCL11A, CHD2, CHD8, CREBBP, DPYSL2, FOXP2, KDM5B, KDM6B, KMT2C,
  KMT5B, MBD5, MED13L, NRXN1, PHF12, PHF21A, SETD5, SIN3A, SKI, SMARCC2, WAC.
  (POGZ and SCN2A were in the 29-gene library but are **not** in the 23-gene profiled set.)
- **Controls:** scrambled gRNA in the same lanes/cell types.
- **Raw counts:** `GSE319096_RAW.tar` 5.21 GB, 32 samples of `barcodes.tsv.gz` +
  `features.tsv.gz` + `matrix.mtx.gz`. Direct 10x MTX, no normalisation.
- **Caveat:** 2D iPSC-derived neurons, not organoids. Pair within cell type and lane.
- **Evidence sentence:** the GEO record lists the 23 profiled genes, cell-type breakdown, and a
  5.21 GB RAW.tar of 10x matrices.

### 3.8 GSE250378 — usable

- **Record:** <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250378>;
  fetched metadata: <https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id=200250378&retmode=json>
- **Citation:** Sun et al., bioRxiv 2024, doi
  [10.1101/2023.12.22.573108](https://doi.org/10.1101/2023.12.22.573108)
- **Design:** CRISPRi CROP-seq in iPSC-derived NPCs/cortical excitatory-like neurons at D0, D2,
  D4; 10x transcriptome plus CROP sgRNA libraries.
- **Cells:** 86,551 cells across three time points; 951 cells per knockdown (dissertation).
- **Perturbations:** 87 of the 102 Satterstrom hcASD genes, one validated sgRNA per gene, plus
  4 non-targeting sgRNAs.
- **Controls:** 4 non-targeting sgRNAs, same timepoint/lane.
- **Raw counts:** `GSE250378_RAW.tar` 7.0 GB (18 samples; 10x + CROP libraries).
- **Caveat:** 2D cortical neurogenesis, not organoid. The GEO differential-expression table is
  **truncated as served at 23 of 87 targets**; the complete 87-gene list is not recoverable
  from the public files (see §6). The 23 targets that are recoverable (alphabetically A–E) are:
  ADNP, ANK2, ANKRD11, AP2S1, ARID1B, ASH1L, ASXL3, BCL11A, CACNA2D3, CELF4, CHD2, CHD8,
  CORO1A, CREBBP, CTNNB1, DEAF1, DIP2A, DNMT3A, DPYSL2, DSCAM, DYNC1H1, DYRK1A, ELAVL3.
  Panel genes among them: ANK2, ASH1L, CHD8, DNMT3A.
- **Evidence sentence:** the GEO record describes the 87-gene CROP-seq and a 7.0 GB RAW.tar; the
  paper/dissertation reports 86,551 cells.

### 3.9 GSE284197 — usable_with_work

- **Record:** <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284197>;
  fetched metadata: <https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id=200284197&retmode=json>
- **Citation:** Ding et al., *Nature* 2026, doi
  [10.1038/s41586-025-09997-7](https://doi.org/10.1038/s41586-025-09997-7)
- **Design:** CRISPRi Perturb-seq of 44 transcription factors in primary human cortical
  radial-glia-derived cultures at D0 and D7, plus 5 TFs with lineage tracing; macaque libraries
  included.
- **Cells:** 129,003 human cells with sgRNA/lineage barcodes; 118,456 sgRNA-assigned; median
  ~600 cells per gene.
- **Controls:** non-targeting sgRNA arms in the same donor/timepoint.
- **Raw counts:** processed h5ad on GEO (8.44 GB: `screen.h5ad` 4.1 GB, `merged.h5ad` 3.2 GB,
  `IN.h5ad` 683 MB, `slice.h5ad` 454 MB, `clones.h5ad` 7.6 MB). Raw human reads are in dbGaP
  phs002624.
- **Caveat:** 2D primary culture, not organoid. Whether the h5ad stores raw counts is unverified.
  The 44 TF names are not in the public GEO metadata.
- **Evidence sentence:** the GEO record lists the 44-TF Perturb-seq and 8.44 GB of h5ad; the
  paper's data statement puts raw human data in dbGaP phs002624.

### 3.10 Paulsen et al. 2022 — usable_with_work

- **Citation:** Paulsen et al., *Nature* 2022, doi
  [10.1038/s41586-021-04358-6](https://doi.org/10.1038/s41586-021-04358-6)
- **Records fetched:** <https://pmc.ncbi.nlm.nih.gov/articles/PMC8852827/>,
  <https://singlecell.broadinstitute.org/single_cell/study/SCP1129>
- **Data availability:** count-level data and metadata at Single Cell Portal SCP1129; read-level
  scRNA/scATAC and proteomics in controlled Synapse project syn26346373.
- **Organism / cells:** *Homo sapiens*; cerebral organoids; progenitors plus excitatory and
  inhibitory neurons.
- **Cells:** >745,000 scRNA-seq cells (the paper also reports separate scATAC-seq).
- **Perturbations:** heterozygous knockout of ARID1B, SUV420H1, CHD8.
- **Controls:** isogenic wild-type lines, matched by donor/batch.
- **Raw counts:** count-level matrices on SCP; file manifest and size are not machine-readable
  from the portal API (the page is a JS app). Raw reads are controlled.
- **Caveat:** only CHD8 overlaps the 33-gene panel. SCP file format/size must be inspected
  manually before planning disk.
- **Evidence sentence:** the paper points to SCP1129 for count-level data and Synapse for raw
  reads; the SCP page was fetched, but its API returned no file listing.

### 3.11 GSE271853 — usable_with_work (ASD cohort + CRISPRi screen)

- **Record:** <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE271853>;
  fetched metadata: <https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id=200271853&retmode=json>
- **Title:** *Developmental convergence and divergence in human stem cell models of autism
  spectrum disorder* (paper not identified; submitter is the Geschwind lab).
- **Design:** two components in one series. (i) A patient hiPSC cohort: 70 lines, 8 ASD-associated
  mutations, idiopathic ASD, 20 controls, cortical organoids profiled by RNA-seq at four
  timepoints up to day 100. (ii) A CRISPRi screen in WTC11 NGN2 neural progenitor cells (2D):
  6 GEX pools + 6 gRNA pools, GFP-KRAB-dCas9, CROP-dsRed-gRNA.
- **Cells:** 63,011 cells carry guide UMIs in the guide table; after the reported DoubletFinder
  step (8,406 doublets, 13.2%) the singlet count is ~55,000. The 9.3 GB Seurat RDS is the
  annotated singlet object.
- **Perturbations:** 26 candidate transcriptional regulators: ATF7, BACH2, CNOT6, EP300, ETV5,
  ETV6, HCFC1, HMBOX1, KLF16, MBTPS2, MLXIP, POLR2A, RBBP5, RELA, RFX1, RFX7, SMARCA4, SMARCB1,
  SOX9, TBP, TCF7L2, TP53, ZCCHC14, ZMIZ1, ZNF362, ZNF460. This list is verified from
  `GSE271853_i_barcodes.txt.gz` (the 45-guide whitelist).
- **Controls:** 9 non-targeting guides (NTC2–NTC10) and 10 random guides in the same pools.
- **Raw counts:** processed Seurat RDS
  `GSE271853_scRNA.SNAP-M5-CRISPRi-norm_final_singlet_ann.20230623.rds` 9.3 GB (normalised,
  annotated) plus `GSE271853_M5_Reg_crispri_merged.bc-incell.20230623.rds` 7.2 MB of guide UMIs
  and `GSE271853_i_barcodes.txt.gz` 1 KB. Raw reads are controlled in dbGaP.
- **Caveat:** 2D NPCs, not organoids. The 9.3 GB object is normalised; whether it retains a raw
  counts assay must be checked. None of the 26 genes is in the 33-gene panel.
- **Evidence sentence:** the GEO sample records describe the 6 CRISPRi GEX + 6 gRNA pools, and
  the 45-guide whitelist maps 26 genes + 19 controls to 63,011 cells with guide UMIs.

---

## 4. Panel coverage (33 genes in the parent repo's `config/gene_panel.csv`)

Only genes with a **verified** perturbation in a usable source are marked `Y`. For GSE250378,
the 87-target list is unresolved, so only the 23 targets recoverable from the truncated DE table
are marked; genes that may be in the remaining 64 are left blank and discussed below.

| Gene | Li 2023 | Fleck 2023 | GSE319096 | GSE250378 | Paulsen 2022 | Covered by |
|---|---|---|---|---|---|---|
| TMEM39B | . | . | . | . | . | none |
| ATP1A1 | . | . | . | . | . | none |
| NUDT17 | . | . | . | . | . | none |
| APH1A | . | . | . | . | . | none |
| POGZ | Y | . | . | . | . | Li |
| ILF2 | Y | . | . | . | . | Li |
| ASH1L | Y | . | Y | Y | . | Li, GSE319096, GSE250378 |
| ATP1B1 | . | . | . | . | . | none |
| KDM5B | Y | . | Y | . | . | Li, GSE319096 |
| MYT1L | Y | Y | . | . | . | Li, Fleck |
| DNMT3A | . | . | . | Y | . | GSE250378 |
| SPAST | . | . | . | . | . | none |
| CYP27C1 | . | . | . | . | . | none |
| MBD5 | . | . | Y | . | . | GSE319096 |
| BAZ2B | Y | . | . | . | . | Li |
| TBR1 | Y | Y | . | . | . | Li, Fleck |
| SCN2A | . | . | . | . | . | none |
| SCN1A | . | . | . | . | . | none |
| RAPGEF4 | . | . | . | . | . | none |
| PLCD4 | . | . | . | . | . | none |
| CUL3 | . | . | . | . | . | none |
| TRIP12 | . | . | . | . | . | none |
| QRICH1 | . | . | . | . | . | none |
| SUCLG2 | . | . | . | . | . | none |
| FOXP1 | Y | . | . | . | . | Li |
| HNRNPD | . | . | . | . | . | none |
| SPARCL1 | . | . | . | . | . | none |
| ANK2 | . | . | . | Y | . | GSE250378 |
| NAA15 | . | . | . | . | . | none |
| TRIO | . | . | . | . | . | none |
| CHD8 | . | . | Y | Y | Y | GSE319096, GSE250378, Paulsen |
| FOXP2 | . | . | Y | . | . | GSE319096 |
| MAP1A | . | . | . | . | . | none |

**Confirmed: 13 of 33 genes** are perturbed in at least one usable source:
ANK2, ASH1L, BAZ2B, CHD8, DNMT3A, FOXP1, FOXP2, ILF2, KDM5B, MBD5, MYT1L, POGZ, TBR1.

**Uncovered: 20 of 33**:
TMEM39B, ATP1A1, NUDT17, APH1A, ATP1B1, SPAST, CYP27C1, SCN2A, SCN1A, RAPGEF4, PLCD4, CUL3,
TRIP12, QRICH1, SUCLG2, HNRNPD, SPARCL1, NAA15, TRIO, MAP1A.

Important qualifications:

- **GSE250378 may cover SCN2A, FOXP2, MAP1A and others.** The screen targeted 87 of the 102
  Satterstrom hcASD genes; SCN2A and FOXP2 are hcASD genes and are likely in the 87, but this
  could not be verified because the only public target-level file is truncated (§6). Do not count
  them as covered until the library metadata is recovered from the RAW.tar or the authors.
- **GSE284197's 44 TFs** are not named in public metadata; some cortical TFs (e.g. TBR1, FOXP1)
  could overlap, but none are counted.
- **Meng 2023 (425 NDD genes)** and **NOCAP (60 conditions)** are blocked but would likely cover
  many of the 20. Meng's gene list is not public, so no claim is made about which.
- **GSE319096's 29-gene library** included POGZ and SCN2A, but only 23 genes yielded analyzable
  cells; POGZ and SCN2A are not among the 23.
- **GSE271853's 26 CRISPRi targets** (ATF7, BACH2, CNOT6, EP300, ETV5, ETV6, HCFC1, HMBOX1,
  KLF16, MBTPS2, MLXIP, POLR2A, RBBP5, RELA, RFX1, RFX7, SMARCA4, SMARCB1, SOX9, TBP, TCF7L2,
  TP53, ZCCHC14, ZMIZ1, ZNF362, ZNF460) contain **none** of the 33 panel genes; it adds training
  arms but no panel coverage.

### Perturbation totals across usable sources

| Source | Genetic perturbation arms |
|---|---:|
| Li 2023 | 35 genes (+2 NTC) |
| Fleck 2023 | 20 TFs |
| Morphogen screens | 0 genetic; 97 chemical conditions (22 re-tested for reproducibility) |
| GSE319096 | 23 genes |
| GSE250378 | 87 genes |
| GSE284197 | 44 TFs |
| Paulsen 2022 | 3 genes |
| GSE271853 | 26 genes |
| **Total** | **238 genetic arms** (not deduplicated) + **97 chemical conditions** |

Unique perturbed genes are fewer than 238 because of overlaps (ASH1L, KDM5B, POGZ, CHD8, MYT1L,
TBR1, FOXP1 recur). The 238 is a count of perturbation arms, which is the relevant number for
training examples before donor/cell-type expansion.

### Cell totals

49,754 (Li) + 22,449 (Fleck) + 209,902 (morphogen reproducibility) + 100,538 (morphogen
patterning) + 35,777 (GSE319096) + 86,551 (GSE250378) + 129,003 (GSE284197) + 63,011
(GSE271853) = **696,985 cells** excluding Paulsen. Paulsen adds >745,000 scRNA-seq cells (its
separate scATAC-seq is not counted). Order of magnitude: **~1.44 million scRNA-seq cells** across
the usable sources.

---

## 5. Download budget

Sizes are from the record metadata (Zenodo/BioStudies/ENA/GEO listings), not from downloads.
`download_gb` in `manifest.csv` is the processed route.

| Source | Processed route (GB) | Raw route (GB) | Over 50 GB? |
|---|---:|---:|---|
| Li 2023 | 11.33 | not usable (scRNA FASTQ missing) | no |
| Fleck 2023 | 18.24 | ENA ERP140159, size unreported | no |
| Morphogen reproducibility | 4.87 | 243.6 (ERP180513) | **yes** |
| Morphogen patterning | 18.13 | 149.1 (ERP182047) | **yes** |
| GSE319096 | 5.21 | same 5.21 (RAW.tar is raw) | no |
| GSE250378 | 7.00 | same 7.00 (RAW.tar is raw) | no |
| GSE284197 | 8.44 | human raw in dbGaP (size unknown) | no |
| Paulsen 2022 | unknown | controlled Synapse | unknown |
| GSE271853 | 9.32 | raw reads in dbGaP (size unknown) | no |
| **Total, known processed** | **82.5 GB** | — | — |
| **Total if raw morphogen FASTQ also downloaded** | — | **475.2 GB** | **yes** |

Flags:
- **ERP180513 (morphogen reproducibility) is 243.6 GB** — over 50 GB.
- **ERP182047 (morphogen patterning) is 149.1 GB** — over 50 GB.
- The processed-only route (~73 GB) fits the ~60 GB free disk only if sources are staged
  sequentially, not all at once. Downloading all raw morphogen FASTQ (~393 GB) does not fit.
- GSE284197 raw human data are dbGaP-controlled; budget for the processed h5ad only.
- Paulsen's SCP size is unknown; inspect before committing disk.

---

## 6. Unverified items and what was tried

1. **NOCAP preprint DOI `10.64898/2026.08.22.746387`** — `curl -L https://doi.org/...` returned
   HTTP 000; PubMed and Europe PMC searches for the title/NOCAP found no record. The Zenodo
   record exists but is empty. Do not cite the preprint as verified.
2. **NOCAP access** — Zenodo API `files: []`; record page has no download buttons; the
   access-request flow was reported broken (HTTP 500). No route to the 3.64M cells.
3. **NOCAP source composition** — the description gives only dataset/sample/cell counts. The
   GitHub README lists no source accessions. It is not verified that NOCAP aggregates Li, Meng,
   and Fleck.
4. **Meng 2023 counts** — PMC data-availability statement says "on request". GEO searches for
   `assembloid`, `Meng`, and the paper title returned no screen series. No accession.
5. **2026 "1,408 autism risk genes" preprint** (PMID 42827575, doi 10.64898/2026.09.02.748925) —
   GEO searches for 1,408/ASD CRISPRi found no deposit. Not in the manifest; could be a major
   future source.
6. **GSE250378 complete 87-gene list** — the GEO DE table
   `GSE250378_ASDCROP_Differential_Expression.tsv.gz` is **truncated at the source**: both
   `ftp.ncbi.nlm.nih.gov` and `/geo/download/` return the same 20,873,216-byte file (same MD5),
   and gzip reports "unexpected end of file" after 23 targets (through ELAVL3). The bioRxiv full
   text and PDF are Cloudflare-blocked; the UCSF dissertation contains the 87/102 statement but
   no gene table. This is why SCN2A/FOXP2/MAP1A are not counted for GSE250378.
7. **GSE284197 44 TF names** — GEO overall design gives only "44 TFs"; the paper supplement was
   not fetched. No panel gene is claimed from this source.
8. **Li 2023 36th gene** — the paper says 36 genes; Supplementary Table 1 names 35 plus two
   controls. The missing name (possibly a gene with failed guides) is not recoverable from the
   table.
9. **Valproate organoid dataset** — `data/raw/valproate/GSE_organoids_VPA.h5ad` exists locally
   (612 MB, 26,499 cells) but no GEO/ArrayExpress accession is recorded in the repo. Not included
   in the manifest until its accession is confirmed.
10. **Paulsen SCP1129 file manifest** — the SCP page loads (title fetched), but
    `/single_cell/api/v1/studies/SCP1129` returned an empty body and `/files` is not a route.
    File names, formats, and total size are unverified.
11. **GSE271853 processed-vs-raw** — the CRISPRi screen's processed Seurat RDS (9.3 GB) and
    guide whitelist (1 KB) are public and the 26-gene target list is verified, but raw reads are
    controlled in dbGaP and the RDS is normalised; whether it retains a raw counts assay is
    unverified. The exact post-doublet singlet count (~55,000) is inferred from the reported
    8,406 doublets / 13.2%, not read from the object.
12. **Counts layers** — for every Seurat/h5ad source (Li, Fleck, morphogen, GSE284197, Paulsen,
    GSE271853), whether the object stores raw integer counts rather than normalised data is
    unverified without downloading. This is the first check to run after download.
13. **Cytokine-treated organoid search** — besides GSE298027 (bulk, in the manifest), GSE313768
    (hCO exposed to TNF-α/IL-1α/C1q, 115 samples) was checked and its sample records are bulk
    RNA-seq of sorted astrocytes; GSE281452 has only 4 scRNA-seq samples and all are
    `treatment: unstimulated` (the stimulation arms appear to be in the bulk subseries). No
    public single-cell
    cytokine-treated organoid dataset with matched controls was found. The cytokine training data
    already in this repo (GSE309354, GSE311173, GSE186301) are iPSC microglia/glia monocultures,
    not organoids, and were not re-verified here.

---

## 7. Implications for atlas construction

### Controls and pairing

None of the sources ships a `control_sample` column. It must be constructed:

- **Li 2023:** pair each perturbed library with non-targeting-gRNA / uninduced cells from the same
  organoid batch and differentiation; do not pool controls across batches.
- **Fleck 2023:** non-targeting gRNA cells are in the same mosaic organoid pool — pair within
  organoid and gRNA batch. GLI3-KO is a separate experiment with its own WT.
- **Morphogen screens:** pair each treated well with the untreated control from the same plate
  and cell line; the paper states one control per plate/batch.
- **GSE319096:** scrambled gRNA in the same 10x lane and cell type; genotype is the same line.
- **GSE250378:** 4 NTC sgRNAs; pair within timepoint and lane.
- **GSE284197:** NTC sgRNA within donor and timepoint; human vs macaque must not be mixed.
- **GSE271853:** 9 NTC + 10 random guides in the same CRISPRi pools; pair within pool/batch.
- **Paulsen 2022:** isogenic wild-type lines; pair within donor background and batch.

### Schema mapping

- `perturbation_type`: `crispr_ko` for Li, Fleck, GSE319096, Paulsen; `crispr_kd` for GSE250378,
  GSE284197 and GSE271853 (CRISPRi); `chemical` for the morphogen screens. `cytokine` has no
  usable single-cell organoid source in this inventory (the IFN-γ organoid records found are bulk).
- `is_control`: derive from NTC/scrambled/vehicle/untreated labels; keep the original label in a
  separate column (`perturbation_raw`) so the mapping is auditable.
- `cell_type`: labels are source-specific (aRGC/vRGC/IP vs iNPC/iGLUT/iGABA vs astrocyte-free
  organoid clusters). Harmonise to a controlled vocabulary only after inspecting each `obs`.
- `dataset` / `sample` / `donor`: GSE319096 and GSE250378 have one cell line but multiple
  timepoints; treat timepoint as part of `sample`, not `donor`.
- **Raw counts:** keep `X` as CSR integer counts. Do not normalise in the saved object.
- **Var:** GSE319096 ships `features.tsv.gz` (Ensembl ID + symbol); Li/Fleck Seurat objects
  likely carry symbols. The Ensembl→HGNC mapping and drop log required by the target schema are
  **not yet done** and must be recorded when the atlas is built.
- **Multiome:** Li's E-MTAB-13144 and Fleck's multiome records are not needed for the RNA atlas;
  use the scRNA-seq records only.

### Recommended order of acquisition

1. GSE319096 and GSE250378 (direct 10x MTX, smallest, no conversion).
2. GSE271853 (9.3 GB RDS + 7 MB guide table) and GSE284197 (8.4 GB h5ad); check counts layers.
3. Li 2023 and Fleck 2023 (Seurat RDS; check counts slot, convert to h5ad).
4. Morphogen processed h5ad/RDS (largest processed objects; check counts).
5. Paulsen SCP (inspect manifest first).
6. Only if needed: re-align morphogen FASTQ (does not fit current disk with everything else).

Blocked sources (NOCAP, Meng) should be re-checked before training; Meng in particular (425 NDD
genes) would materially improve panel coverage.

---

## 8. Accession URL index

Every accession mentioned above is listed here with the record URL used or checked on 2026-12-07.

| Accession | URL |
|---|---|
| Zenodo 17104715 (NOCAP) | https://zenodo.org/records/17104715 |
| Zenodo 7083558 (Li processed) | https://zenodo.org/records/7083558 |
| Zenodo 5242913 (Fleck processed) | https://zenodo.org/records/5242913 |
| Zenodo 17225179 (morphogen processed) | https://zenodo.org/records/17225179 |
| E-MTAB-13148 (Li scRNA) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-13148 |
| E-MTAB-13140 (Li bulk amplicon) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-13140 |
| E-MTAB-13144 (Li multiome) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-13144 |
| E-MTAB-11999 (Fleck CROP-seq) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-11999 |
| E-MTAB-11997 (Fleck GLI3-KO) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-11997 |
| E-MTAB-12002 (Fleck GLI3 multiome) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-12002 |
| E-MTAB-12003 (Fleck SHH multiome) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-12003 |
| E-MTAB-12005 (Fleck amplicon) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-12005 |
| E-MTAB-12006 (Fleck CUT&Tag) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-12006 |
| E-MTAB-15622 (morphogen reproducibility) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-15622 |
| E-MTAB-15667 (morphogen patterning) | https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-15667 |
| ENA ERP149311 (Li) | https://www.ebi.ac.uk/ena/browser/view/ERP149311 |
| ENA ERP140159 (Fleck) | https://www.ebi.ac.uk/ena/browser/view/ERP140159 |
| ENA ERP180513 (morphogen reproducibility) | https://www.ebi.ac.uk/ena/browser/view/ERP180513 |
| ENA ERP182047 (morphogen patterning) | https://www.ebi.ac.uk/ena/browser/view/ERP182047 |
| GSE319096 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE319096 |
| GSE250378 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250378 |
| GSE284197 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284197 |
| GSE271853 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE271853 |
| GSE298027 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298027 |
| GSE85417 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE85417 |
| GSE328749 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE328749 |
| GSE313768 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE313768 |
| GSE281452 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE281452 |
| GSE309354 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE309354 |
| GSE311173 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311173 |
| GSE186301 | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186301 |
| GSE93811 (Meng input atlas) | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE93811 |
| GSE162170 (Meng input atlas) | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162170 |
| SCP1129 (Paulsen counts) | https://singlecell.broadinstitute.org/single_cell/study/SCP1129 |
| Synapse syn26346373 (Paulsen raw) | cited in paper https://pmc.ncbi.nlm.nih.gov/articles/PMC8852827/ ; direct probe of https://www.synapse.org/Synapse:syn26346373 returned no response on 2026-12-07 |
| dbGaP phs002624 (GSE284197 raw human) | https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs002624 |
