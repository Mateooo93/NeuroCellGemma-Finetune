#!/usr/bin/env Rscript
# Generic RDS inspector for the atlas reconstruction.
# Uses base R only: S4 slots are read through attributes(), so the Seurat
# package (and its class definitions) is not required.
# Usage: Rscript r_probe.R <file.rds> <out.json> [max_levels]
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
path <- args[[1]]
out <- args[[2]]
max_levels <- if (length(args) >= 3) as.integer(args[[3]]) else 25L

top_values <- function(x, n = max_levels) {
  if (is.null(x)) return(NULL)
  if (is.factor(x)) x <- as.character(x)
  v <- as.character(x)
  tb <- sort(table(v, useNA = "ifany"), decreasing = TRUE)
  list(n_unique = length(tb),
       top = lapply(head(names(tb), n), function(k)
         list(value = k, n = as.integer(tb[[k]]))))
}

mat_stats <- function(m, slot) {
  if (is.null(m)) return(NULL)
  d <- if (inherits(m, "sparseMatrix")) m@x else as.vector(m)
  list(slot = slot, class = class(m)[1], dim = dim(m),
       n_values = length(d),
       min = if (length(d)) min(d) else NA,
       max = if (length(d)) max(d) else NA,
       all_integer = length(d) > 0 && all(d == round(d)),
       n_non_integer = sum(d != round(d)),
       negative = any(d < 0))
}

get_counts <- function(assay) {
  at <- attributes(assay)
  if (!is.null(at$counts)) return(at$counts)
  if (!is.null(at$layers)) {
    lay <- at$layers
    if (is.environment(lay) && "counts" %in% ls(lay)) return(get("counts", envir = lay))
    if (is.list(lay) && "counts" %in% names(lay)) return(lay[["counts"]])
  }
  NULL
}

res <- list(file = basename(path), bytes = as.numeric(file.info(path)$size))
obj <- readRDS(path)
attrs <- attributes(obj)
res$class <- class(obj)
res$attributes <- names(attrs)

if (!is.null(attrs$assays)) {
  res$kind <- "seurat-like"
  assays <- attrs$assays
  res$assays <- names(assays)
  res$assay_detail <- lapply(seq_along(assays), function(i) {
    a <- assays[[i]]
    cnt <- get_counts(a)
    list(assay = names(assays)[i], class = class(a)[1],
         attribute_names = names(attributes(a)),
         n_features = if (!is.null(cnt)) nrow(cnt) else NA,
         counts = mat_stats(cnt, "counts"),
         feature_names = head(rownames(cnt), 8))
  })
  res$counts <- res$assay_detail[[1]]$counts
  res$dim <- if (!is.null(res$counts$dim)) c(res$counts$dim[1], length(attrs$meta.data[[1]])) else NULL
  md <- attrs$meta.data
  if (!is.null(md)) {
    res$meta_n <- nrow(md)
    res$meta_columns <- colnames(md)
    res$meta <- setNames(lapply(md, top_values), colnames(md))
    res$meta_example <- head(rownames(md), 4)
  }
  res$reductions <- names(attrs$reductions)
} else if (inherits(obj, c("dgCMatrix", "dgTMatrix", "dgRMatrix", "matrix"))) {
  res$kind <- class(obj)[1]
  res$dim <- dim(obj)
  res$rownames_example <- head(rownames(obj), 8)
  res$colnames_example <- head(colnames(obj), 8)
  res$counts <- mat_stats(as.matrix(obj[seq_len(min(200, nrow(obj))), , drop = FALSE]), "matrix")
} else if (inherits(obj, "data.frame")) {
  res$kind <- "data.frame"
  res$dim <- dim(obj)
  res$columns <- colnames(obj)
  res$column_class <- setNames(lapply(obj, function(x) class(x)[1]), colnames(obj))
  res$column_summary <- setNames(lapply(obj, top_values, n = 5), colnames(obj))
  res$head <- head(obj, 3)
} else if (is.list(obj)) {
  res$kind <- "list"
  res$names <- names(obj)
  res$lengths <- lapply(obj, function(x) if (is.null(dim(x))) length(x) else dim(x))
} else {
  res$kind <- "other"
  res$length <- length(obj)
  if (is.atomic(obj)) res$head <- head(obj, 10)
}

write_json(res, out, auto_unbox = TRUE, pretty = TRUE, digits = NA, null = "null")
cat("wrote", out, "\n")
