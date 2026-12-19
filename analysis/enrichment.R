# KEGG / GO, HPO (STRING v11.5) and cell-type (EWCE) enrichment
# Run the PLS regression first to obtain the PLS1 gene lists.
# Inputs: /path/to/gene_lists.csv, /path/to/gene_names.txt
# AHBA: https://human.brain-map.org, preprocess with https://github.com/BMHLab/AHBAprocessing
# PLS protocol: Li et al., Nat Commun 12, 1647 (2021), https://doi.org/10.1038/s41467-021-21943-5
# KEGG release 2024; clusterProfiler 4.0
suppressPackageStartupMessages({
  library(clusterProfiler)
  library(org.Hs.eg.db)
})

GENE_LISTS <- "/path/to/gene_lists.csv"
GENE_NAMES <- "/path/to/gene_names.txt"
OUT_DIR <- "results"
dir.create(OUT_DIR, showWarnings = FALSE)

lists <- read.csv(GENE_LISTS)
universe <- read.csv(GENE_NAMES, header = FALSE)[[1]]
universe_entrez <- suppressWarnings(
  bitr(universe, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db)$ENTREZID)

# ---- KEGG / GO ---------------------------------------------------------------
kegg_all <- list(); go_all <- list()
for (key in unique(paste(lists$modality, lists$direction))) {
  parts <- strsplit(key, " ")[[1]]
  genes <- lists$gene[lists$modality == parts[1] & lists$direction == parts[2]]
  entrez <- suppressWarnings(
    bitr(genes, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db)$ENTREZID)

  k <- try(enrichKEGG(entrez, organism = "hsa", universe = universe_entrez,
                      pvalueCutoff = 1, qvalueCutoff = 1), silent = TRUE)
  if (!inherits(k, "try-error") && nrow(as.data.frame(k))) {
    d <- as.data.frame(k); d$set <- key; kegg_all[[key]] <- d
  }
  for (ont in c("BP", "CC", "MF")) {
    g <- try(enrichGO(entrez, OrgDb = org.Hs.eg.db, ont = ont, universe = universe_entrez,
                      pvalueCutoff = 1, qvalueCutoff = 1), silent = TRUE)
    if (!inherits(g, "try-error") && nrow(as.data.frame(g))) {
      d <- as.data.frame(g); d$set <- key; d$ont <- ont
      go_all[[paste(key, ont)]] <- d
    }
  }
}
if (length(kegg_all)) write.csv(do.call(rbind, kegg_all),
                                file.path(OUT_DIR, "enrichment_KEGG.csv"), row.names = FALSE)
if (length(go_all)) write.csv(do.call(rbind, go_all),
                              file.path(OUT_DIR, "enrichment_GO.csv"), row.names = FALSE)

# ---- HPO enrichment (STRING v11.5) ----------------------------------------
suppressPackageStartupMessages(library(httr))

STRING_API <- "https://version-11-5.string-db.org/api"

run_hpo <- function(genes, species = 9606) {
  res <- POST(url = paste(STRING_API, "tsv", "enrichment", sep = "/"),
              body = list(identifiers = paste(genes, collapse = "%0d"),
                          species = species, caller_identity = "PDgene"),
              encode = "form")
  if (status_code(res) != 200) stop("STRING API failed: ", status_code(res))
  d <- read.delim(text = content(res, "text", encoding = "UTF-8"), sep = "\t", check.names = FALSE)
  d[d$category == "HPO", ]
}

hpo_all <- list()
for (key in unique(paste(lists$modality, lists$direction))) {
  parts <- strsplit(key, " ")[[1]]
  genes <- lists$gene[lists$modality == parts[1] & lists$direction == parts[2]]
  d <- run_hpo(genes)
  if (nrow(d)) { d$set <- key; hpo_all[[key]] <- d }
}
if (length(hpo_all)) write.csv(do.call(rbind, hpo_all),
                               file.path(OUT_DIR, "enrichment_HPO.csv"), row.names = FALSE)

# ---- cell-type (EWCE) ---------------------------------------------------------
# AHBA M1 10X: https://portal.brain-map.org/atlases-and-data/rnaseq/human-m1-10x
# Lake frontal: GSE97930 (CTD: https://github.com/RHReynolds/MarkerGenes)
suppressPackageStartupMessages(library(EWCE))

AHBA_M1_CSV <- "/path/to/trimmed_means_M1.csv"        # first column 'feature', then cell subtypes
LAKE_CTD <- "/path/to/Lake2018_FrontalCortexOnly.rda"

expData <- read.csv(AHBA_M1_CSV, check.names = FALSE)
rownames(expData) <- expData$feature
expData <- expData[, -1]
annotLevels <- list(l1 = gsub("_.*", "", colnames(expData)), l2 = colnames(expData))
ctd_AHBAM1 <- generate_celltype_data(exp = expData, annotLevels = annotLevels, groupName = "AHBAM1")
load(ctd_AHBAM1)                                      # loads 'ctd'
ctd_AHBAM1 <- ctd
load(LAKE_CTD)                                        # loads 'ctd_BlueLake2018_FrontalCortexOnly'

run_ewce <- function(ctd, hits, dataset, key, n_rep = 10000, n_cores = 1) {
  res <- bootstrap_enrichment_test(sct_data = ctd, sctSpecies = "human",
                                   genelistSpecies = "human", hits = hits,
                                   reps = n_rep, annotLevel = 1, no_cores = n_cores)
  out <- res$results
  out$dataset <- dataset
  out$set <- key
  out
}

ewce_all <- list()
for (key in unique(paste(lists$modality, lists$direction))) {
  parts <- strsplit(key, " ")[[1]]
  hits <- lists$gene[lists$modality == parts[1] & lists$direction == parts[2]]
  ewce_all[[paste("AHBAM1", key)]] <- run_ewce(ctd_AHBAM1, hits, "AHBAM1", key)
  ewce_all[[paste("LakeFrontal", key)]] <- run_ewce(ctd_BlueLake2018_FrontalCortexOnly, hits, "LakeFrontal", key)
}
ewce <- do.call(rbind, ewce_all)
write.csv(ewce, file.path(OUT_DIR, "enrichment_celltype.csv"), row.names = FALSE)
print(ewce[ewce$q < 0.05, ])

# ---- plots -------------------------------------------------------------------
suppressPackageStartupMessages(library(ggplot2))

plot_enrich <- function(df, score, label, set, prefix, n = 20) {
  for (key in unique(df[[set]])) {
    d <- df[df[[set]] == key, ]
    d <- head(d[order(d[[score]]), ], n)
    d$y <- factor(d[[label]], levels = rev(unique(d[[label]])))
    p <- ggplot(d, aes(x = .data[[score]], y = y)) +
      geom_bar(stat = "identity") +
      labs(x = score, y = "", title = key) +
      theme_classic()
    ggsave(file.path(OUT_DIR, paste0(prefix, "_", gsub("[^A-Za-z0-9]+", "_", key), ".png")),
           p, width = 5, height = 4, dpi = 600)
  }
}

if (length(kegg_all)) {
  kegg_plot <- do.call(rbind, kegg_all)
  kegg_plot$neglog10 <- -log10(kegg_plot$p.adjust)
  plot_enrich(kegg_plot, "neglog10", "Description", "set", "KEGG")
}
if (length(go_all)) {
  go_plot <- do.call(rbind, go_all)
  go_plot$neglog10 <- -log10(go_plot$p.adjust)
  plot_enrich(go_plot, "neglog10", "Description", "set", "GO")
}
if (length(hpo_all)) {
  hpo_plot <- do.call(rbind, hpo_all)
  hpo_plot$neglog10 <- -log10(hpo_plot$fdr)
  plot_enrich(hpo_plot, "neglog10", "description", "set", "HPO")
}
ewce_sig <- ewce[ewce$q < 0.05, ]
if (nrow(ewce_sig)) {
  ewce_sig$group <- paste(ewce_sig$dataset, ewce_sig$set)
  plot_enrich(ewce_sig, "sd_from_mean", "CellType", "group", "EWCE")
}
