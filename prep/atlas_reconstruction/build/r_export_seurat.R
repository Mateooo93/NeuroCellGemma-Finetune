#!/usr/bin/env Rscript
# Export the counts assay and metadata of a Seurat RDS to MatrixMarket + CSV.
# Usage: Rscript r_export_seurat.R <in.rds> <out_prefix> [assay_index]
# Writes <out_prefix>.mtx.gz (genes x cells), <out_prefix>.genes.txt,
# <out_prefix>.cells.txt, <out_prefix>.meta.csv.gz
suppressPackageStartupMessages(library(Matrix))

args <- commandArgs(trailingOnly = TRUE)
path <- args[[1]]
pref <- args[[2]]
ai <- if (length(args) >= 3) as.integer(args[[3]]) else 1L

obj <- readRDS(path)
attrs <- attributes(obj)
assays <- attrs$assays
stopifnot(!is.null(assays))
a <- assays[[ai]]
cat("assay:", names(assays)[ai], "class:", class(a)[1], "\n")

at <- attributes(a)
cnt <- at$counts
if (is.null(cnt) && !is.null(at$layers)) {
  lay <- at$layers
  if (is.environment(lay) && "counts" %in% ls(lay)) cnt <- get("counts", envir = lay)
  if (is.list(lay) && "counts" %in% names(lay)) cnt <- lay[["counts"]]
}
stopifnot(!is.null(cnt))
cat("counts:", class(cnt)[1], dim(cnt), "nnz:", length(cnt@x), "\n")
cat("integer:", all(cnt@x == round(cnt@x)), "max:", max(cnt@x), "\n")

con <- gzfile(paste0(pref, ".mtx.gz"), "w")
writeMM(cnt, con)
close(con)
writeLines(rownames(cnt), paste0(pref, ".genes.txt"))
writeLines(colnames(cnt), paste0(pref, ".cells.txt"))

md <- attrs$meta.data
if (!is.null(md)) {
  con2 <- gzfile(paste0(pref, ".meta.csv.gz"), "w")
  write.csv(md, con2)
  close(con2)
  cat("meta columns:", paste(colnames(md), collapse = ","), "\n")
}
cat("done\n")
