"""Declarative download manifest for the four-source atlas reconstruction subset.

Every URL here was resolved from the accession records (GEO supplementary
directory listing, Zenodo record API).  Expected byte sizes come from the same
records and are verified after download.
"""

from __future__ import annotations

# GEO supplementary directory for an accession, e.g. GSE250378 -> GSE250nnn.
GEO_SUPPL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE{n}nnn/{acc}/suppl"

SOURCES = {
    "gse250378_asd_crispri": {
        "accession": "GSE250378",
        "citation": "Sun et al., bioRxiv 2024, doi 10.1101/2023.12.22.573108",
        "license": "GEO public; no explicit licence field",
        "record_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250378",
        "files": [
            ("GSE250378_ASDCROP_Differential_Expression.tsv.gz", 20873216,
             "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250378/suppl/GSE250378_ASDCROP_Differential_Expression.tsv.gz"),
            ("GSE250378_RAW.tar", 7477585920,
             "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250378/suppl/GSE250378_RAW.tar"),
        ],
    },
    "gse319096_ndd_screen": {
        "accession": "GSE319096",
        "citation": "Garcia et al., Nat Neurosci 2026, doi 10.1038/s41593-026-02247-7",
        "license": "GEO public; no explicit licence field",
        "record_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE319096",
        "files": [
            ("GSE319096_RAW.tar", 5214740480,
             "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE319nnn/GSE319096/suppl/GSE319096_RAW.tar"),
            ("GSE319096_feature_README.txt", 12942,
             "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE319nnn/GSE319096/suppl/GSE319096_feature_README.txt"),
        ],
    },
    "gse271853_asd_plus_crispri": {
        "accession": "GSE271853",
        "citation": "GEO GSE271853 (paper not identified; Geschwind lab submission)",
        "license": "GEO public; no explicit licence field",
        "record_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE271853",
        "files": [
            ("GSE271853_i_barcodes.txt.gz", 1047,
             "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271853/suppl/GSE271853_i_barcodes.txt.gz"),
            ("GSE271853_datExprRaw.csv.gz", 14054410,
             "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271853/suppl/GSE271853_datExprRaw.csv.gz"),
            ("GSE271853_M5_Reg_crispri_merged.bc-incell.20230623.rds", 7568903,
             "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271853/suppl/GSE271853_M5_Reg_crispri_merged.bc-incell.20230623.rds"),
            ("GSE271853_scRNA.SNAP-M5-CRISPRi-norm_final_singlet_ann.20230623.rds", 9969848198,
             "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271853/suppl/GSE271853_scRNA.SNAP-M5-CRISPRi-norm_final_singlet_ann.20230623.rds"),
        ],
    },
    "li2023_choose": {
        "accession": "E-MTAB-13148 / Zenodo 7083558",
        "citation": "Li et al., Nature 2023, doi 10.1038/s41586-023-06473-y",
        "license": "Zenodo CC-BY-4.0",
        "record_url": "https://zenodo.org/records/7083558",
        "files": [
            ("CHOOSE_ASD_GE.rds", 1940819313,
             "https://zenodo.org/records/7083558/files/CHOOSE_ASD_GE.rds?download=1"),
            ("CHOOSE_ASD_Modules.rds", 5087149912,
             "https://zenodo.org/records/7083558/files/CHOOSE_ASD_Modules.rds?download=1"),
            ("CHOOSE_Multiome.rds", 4303700355,
             "https://zenodo.org/records/7083558/files/CHOOSE_Multiome.rds?download=1"),
        ],
    },
}
