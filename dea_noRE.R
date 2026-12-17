Sys.setenv(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
.libPaths(c("/home/irene2/NMA_reanalysis/R/arrhenius-4.5", .libPaths()))
suppressPackageStartupMessages({ library(Seurat); library(data.table) })

base   <- "/home/irene2/NMA_reanalysis"
obj    <- readRDS(file.path(base, "integrated_harmony.rds"))
md     <- as.data.frame(fread(file.path(base, "CellBender_cell_metadata_celltype.tsv.gz"))); rownames(md) <- md$cell_id
outdir <- file.path(base, "run_dea_for_github", "DEA_noRE"); dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

keep <- intersect(colnames(obj), md$cell_id)
obj  <- obj[, keep]
obj$celltype_res05 <- md[keep, "celltype_res05"]
obj$condition      <- md[keep, "condition"]
obj$sample         <- md[keep, "sample"]

# full-object SCT recorrection -> same corrected counts for every compartment
DefaultAssay(obj) <- "SCT"; obj <- PrepSCTFindMarkers(obj)

# Motor Neurons = subset of Neuron, from their own metadata
mn_base <- base   <- "/home/irene2/NMA_reanalysis/MotorNeurons/"
mn <- as.data.frame(fread(file.path(mn_base, "MN_metadata.tsv.gz")))
obj$is_MN <- colnames(obj) %in% mn$cell_id          # check id column is cell_id

mp     <- 0.1        # min.pct
lfccut <- 0.1        # |log2FC| to label a gene a DEG
comps  <- c("Neuron", "Muscle", "Central Glia", "Connective Tissue", "MN")   # SCPs skipped
muts   <- c("FUS", "TDP")

for (comp in comps) {
  part <- if (comp == "MN") obj[, obj$is_MN] else subset(obj, celltype_res05 == comp)
  Idents(part) <- "condition"
  for (mut in muts) {
    res <- FindMarkers(part, assay = "SCT", slot = "data",
                       ident.1 = mut, ident.2 = "CTRL",
                       test.use = "MAST", min.pct = mp,
                       logfc.threshold = 0, recorrect_umi = FALSE,
                       max.cells.per.ident = Inf)                # no downsampling
    res$gene <- rownames(res); setDT(res)
    res[, BH_adjusted_P := p.adjust(p_val, "BH")]
    res[, z_score := sign(avg_log2FC) * qnorm(pmax(p_val, 1e-300)/2, lower.tail = FALSE)]
    res[, sig := BH_adjusted_P <= 0.05 & abs(avg_log2FC) > lfccut]   # DEG label at lfc 0.1
    out <- res[, .(gene, avg_log2FC, z_score, pct.1, pct.2, p_val, p_val_adj, BH_adjusted_P, sig)]
    f <- file.path(outdir, paste0("noRE_", gsub(" ", "_", comp), "_", mut, "_mp10.csv"))
    fwrite(out, f)
    cat(comp, mut, "-> up:", res[sig & avg_log2FC > 0, .N],
        " down:", res[sig & avg_log2FC < 0, .N], " (", nrow(res), "genes )\n")
  }
}
