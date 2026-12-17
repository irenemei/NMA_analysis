.libPaths(c("/home/irene2/NMA_reanalysis/R/arrhenius-4.5", .libPaths()))
suppressPackageStartupMessages({
  library(data.table); library(clusterProfiler); library(org.Hs.eg.db); library(ggplot2)
})


indir  <- commandArgs(trailingOnly=TRUE)[1]
patt   <- commandArgs(trailingOnly=TRUE)[2]        # optional: only files matching this regex
outsub <- commandArgs(trailingOnly=TRUE)[3]        # optional: output subfolder name
if (is.na(outsub)) outsub <- "enrichment"
outdir <- file.path(indir, outsub); dir.create(outdir, showWarnings=FALSE)

indir  <- commandArgs(trailingOnly=TRUE)[1]
#outdir <- file.path(indir, "enrichment"); dir.create(outdir, showWarnings=FALSE)

# ---- load any DEA file -> standard cols: gene, lfc, pval, padj, stat ----
load_norm <- function(path) {
  d <- fread(path)
  if ("log2FoldChange" %in% names(d)) {                    # pseudobulk / DESeq2
    d <- d[, .(gene, lfc=log2FoldChange, pval=pvalue, padj=padj, stat=stat)]
  } else {                                                 #  noRE
    if (!"z_score" %in% names(d))
      d[, z_score := sign(avg_log2FC)*qnorm(pmax(p_val,1e-300)/2, lower.tail=FALSE)]
    d <- d[, .(gene, lfc=avg_log2FC, pval=p_val, padj=BH_adjusted_P, stat=z_score)]
  }
  d[!is.na(gene) & is.finite(stat)]
}

run_go_dir <- function(genes) {
  if (length(genes) < 5) return(NULL)
  enrichGO(genes, OrgDb=org.Hs.eg.db, keyType="SYMBOL", ont="BP",
           pAdjustMethod="BH", pvalueCutoff=0.05, qvalueCutoff=0.2,
           minGSSize=5, maxGSSize=500, readable=TRUE)              
}

plot_gsea <- function(gse, title, top=10) {
  r <- as.data.table(gse@result)[p.adjust < 0.05]
  if (nrow(r)==0) { message(title, ": no sig GSEA terms"); return(NULL) }
  r[, direction := factor(ifelse(NES>0,"Up","Down"), levels=c("Up","Down"))]
  r <- r[order(direction, -abs(NES))][, head(.SD, top), by=direction]
  r[, Description := factor(Description, levels=r[order(direction, NES), Description])]
  ggplot(r, aes(NES, Description)) +
    geom_point(aes(size=setSize, color=p.adjust)) +
    facet_grid(direction ~ ., scales="free_y", space="free_y") +
    scale_color_gradient(low="#C0392B", high="#2471A3", name="p.adjust") +
    scale_size_continuous(range=c(4,10), name="setSize") +
    geom_vline(xintercept=0, linetype="dashed", color="grey60") +
    labs(title=title, x="NES", y=NULL) +
    theme_bw(base_size=12) + theme(strip.text=element_text(face="bold"))
}

plot_go <- function(tab, title) {
  if (is.null(tab) || nrow(tab)==0) { message(title, ": no sig GO terms"); return(NULL) }
  tab <- copy(tab); tab[, direction := factor(direction, levels=c("Up","Down"))]
  tab[, GeneRatio_num := sapply(strsplit(as.character(GeneRatio),"/"),
                                function(x) as.numeric(x[1])/as.numeric(x[2]))]
  tab[, Description := sapply(as.character(Description),
                              function(s) paste(strwrap(s, width=35), collapse="\n"))]
  tab[, Description := factor(Description, levels=tab[order(direction, GeneRatio_num), Description])]
  ggplot(tab, aes(GeneRatio_num, Description)) +
    geom_point(aes(size=Count, color=p.adjust)) +
    facet_grid(direction ~ ., scales="free_y", space="free_y") +
    scale_color_gradient(low="#C0392B", high="#2471A3", name="p.adjust") +
    scale_size_continuous(range=c(4,10), name="Count") +
    scale_x_continuous(breaks=scales::pretty_breaks(n=4)) +
    labs(title=title, x="GeneRatio", y=NULL) +
    theme_bw(base_size=12) + theme(strip.text=element_text(face="bold"))
}

top_tab <- function(ego, lab, top=10) {
  if (is.null(ego)) return(NULL)
  r <- as.data.table(ego@result)[p.adjust<0.05][order(p.adjust)][1:min(top,.N)]
  if (nrow(r)==0) return(NULL)
  r[, direction := lab]
  r[, .(Description, GeneRatio, Count, p.adjust, direction)]
}

# ---- driver: one file -> GSEA + enrichGO at lfc 0.1 and 0.2 ----
process <- function(path) {
  base <- sub("\\.csv$","", basename(path)); base <- sub("_fit$","", base)
  d <- load_norm(path)
  d <- d[order(-abs(stat))][!duplicated(gene)]

  # GSEA (per file = per min.pct; lfc doesn't affect ranking)
  ranks <- sort(setNames(d$stat, d$gene), decreasing=TRUE)
  set.seed(42)
  gse <- gseGO(ranks, OrgDb=org.Hs.eg.db, keyType="SYMBOL", ont="BP",
               minGSSize=10, maxGSSize=500, pAdjustMethod="BH",
               pvalueCutoff=0.05, eps=0, verbose=FALSE)
  fwrite(as.data.table(gse@result), file.path(outdir, paste0("GSEA_", base, ".csv")))
  pg <- plot_gsea(gse, paste("GSEA —", base))
  if (!is.null(pg)) ggsave(file.path(outdir, paste0("GSEA_", base, ".pdf")), pg, width=10, height=7.5, device=cairo_pdf)
  cat(base, "| GSEA sig:", sum(gse@result$p.adjust<0.05), "\n")

  # enrichGO at each lfc cutoff
  for (cut in c(0.1, 0.2)) {
    up   <- d[padj<=0.05 & lfc >  cut, gene]
    down <- d[padj<=0.05 & lfc < -cut, gene]
    ego_up <- run_go_dir(up); ego_down <- run_go_dir(down)
    nm <- sprintf("%s_lfc%02.0f", base, cut*100)
    if (!is.null(ego_up))   fwrite(as.data.table(ego_up@result),   file.path(outdir, paste0("GO_BP_", nm, "_UP.csv")))
    if (!is.null(ego_down)) fwrite(as.data.table(ego_down@result), file.path(outdir, paste0("GO_BP_", nm, "_DOWN.csv")))
    tab <- rbind(top_tab(ego_up,"Up"), top_tab(ego_down,"Down"))
    pgo <- plot_go(tab, paste("GO —", nm))
    if (!is.null(pgo)) ggsave(file.path(outdir, paste0("GO_BP_", nm, ".pdf")), pgo, width=10, height=7.5, device=cairo_pdf)
    cat("  ", nm, "| up DEGs:", length(up), " down DEGs:", length(down), "\n")
  }
}

# process every DEA file in the folder (skip previously-written outputs)
files <- list.files(indir, pattern="\\.csv$", full.names=TRUE)
files <- files[!grepl("^(GSEA_|GO_BP_|cases_key|cell_counts|SUMMARY)", basename(files))]
for (f in files) tryCatch(process(f), error=function(e) cat("FAILED", basename(f), ":", conditionMessage(e), "\n"))
