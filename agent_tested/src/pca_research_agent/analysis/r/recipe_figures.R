# Separate, descriptive rendering only. JSON request on stdin (or one file argument).
args <- commandArgs(trailingOnly=TRUE)
request <- jsonlite::fromJSON(if (length(args)) args[[1]] else file("stdin"), simplifyVector=FALSE)
suppressPackageStartupMessages(library(ggplot2))
options(stringsAsFactors=FALSE)
method <- request$method
p <- request$parameters
out <- request$outputs_dir
figures <- file.path(dirname(out), "figures")
if (file.exists(figures)) stop("figures/ already exists; no overwrite")
result <- jsonlite::fromJSON(file.path(out, "result.json"), simplifyVector=FALSE)
if (result$method != method || result$status != "SCIENTIFIC_REVIEW_REQUIRED") stop("Invalid result")
read_table <- function(name, characters=FALSE) {
  read.delim(file.path(out, name), check.names=FALSE, colClasses=if (characters) "character" else NA)
}
ink <- "#171717"
theme_set(theme_bw(base_size=12) + theme(
  text=element_text(colour=ink, size=12),
  axis.text=element_text(colour=ink, size=11),
  axis.title=element_text(colour=ink, size=12),
  legend.text=element_text(colour=ink, size=11),
  legend.title=element_text(colour=ink, size=12),
  plot.title=element_text(colour=ink, size=14, face="bold"),
  plot.subtitle=element_text(colour=ink, size=11),
  plot.caption=element_text(colour=ink, size=10),
  strip.text=element_text(colour=ink, size=11),
  panel.grid.minor=element_blank()))
wrap <- function(x) vapply(x, function(s) paste(strwrap(s, width=42), collapse="\n"), character(1))
# Display formatting only; reported_cox retains the exact kernel strings.
fixed2 <- function(x) sprintf("%.2f", as.numeric(x))
probability <- function(x) {
  x <- as.numeric(x)
  ifelse(is.na(x), "= NA", ifelse(x < 0.001, "< 0.001", paste0("= ", sprintf("%#.2g", x))))
}
integer_breaks <- function(limits) {
  ticks <- pretty(c(0, limits), n=5)
  unique(round(ticks[ticks >= 0 & abs(ticks - round(ticks)) < 1e-8]))
}
forest <- NULL
forest_caption <- NULL
plot <- NULL
caption <- NULL
notes <- list()
reported <- NULL
height <- 6
if (method == "survival_cox") {
  cox_forest <- read_table("cox.tsv", TRUE)
  forest_data <- data.frame(term=cox_forest$term,
    hr=as.numeric(cox_forest[["exp(coef)"]]), low=as.numeric(cox_forest$ci_low),
    high=as.numeric(cox_forest$ci_high))
  comparisons <- vapply(cox_forest$term, function(term) {
    matches <- Filter(function(row) identical(row$term, term), request$summary$key_results)
    if (length(matches)) return(matches[[1]]$display_label)
    code <- result$exposure_coding[[term]]
    if (is.null(code)) return(paste0(term, " (adjusted)"))
    if (code$kind == "continuous") return(paste0(p$exposure, ", per 1-unit increase"))
    paste0(p$exposure, ", ", code$level, " vs ", code$reference)
  }, character(1))
  forest_data$label <- factor(seq_len(nrow(forest_data)), levels=rev(seq_len(nrow(forest_data))))
  forest_data$text <- paste0(sprintf("%.3g", forest_data$hr), " (",
    sprintf("%.3g", forest_data$low), "–", sprintf("%.3g", forest_data$high),
    "), p ", probability(cox_forest[["Pr(>|z|)"]]))
  finite_limits <- c(forest_data$low, forest_data$high)
  finite_limits <- finite_limits[is.finite(finite_limits) & finite_limits > 0]
  if (!length(finite_limits)) finite_limits <- c(0.5, 2)
  log_limits <- range(log10(finite_limits))
  padding <- max(0.02, diff(log_limits) * 0.08)
  axis_limits <- 10^(log_limits + c(-padding, padding))
  text_x <- axis_limits[2]
  forest_caption <- paste0("Cox associations; n = ", result$n_patients,
    " patients; n = ", result$n_events, " events. HR > 1 indicates higher hazard for the stated comparison. ",
    "95% confidence intervals; association only, not causal. Unavailable or nonpositive estimates cannot be positioned on the log axis.")
  forest <- ggplot(forest_data, aes(hr, label)) +
    geom_vline(xintercept=1, linetype=2, colour=ink) +
    geom_segment(aes(x=low, xend=high, yend=label), colour=ink, na.rm=TRUE) +
    geom_point(size=2.5, colour=ink, na.rm=TRUE) +
    geom_text(aes(x=text_x, label=text), hjust=0, size=11/2.845, colour=ink) +
    scale_x_log10(expand=expansion(mult=0)) +
    coord_cartesian(xlim=axis_limits, clip="off") +
    theme(plot.margin=margin(10, 205, 10, 10)) +
    scale_y_discrete(labels=function(x) unname(wrap(comparisons)[as.integer(x)]), drop=FALSE) +
    labs(title="Cox model associations", subtitle=paste0("n = ", result$n_patients,
      " patients; n = ", result$n_events, " events"),
      x="Hazard ratio (log scale)", y=NULL) +
    annotate("text", x=text_x, y=Inf, label="HR (95% CI), p", hjust=0, vjust=1.4,
             size=11/2.845, colour=ink)
  coding <- result$exposure_coding
  kinds <- vapply(coding, function(x) x$kind, character(1))
  if (!length(kinds) || any(!kinds %in% c("binary", "categorical"))) {
    notes <- list("No Kaplan-Meier figure: exposure is continuous or categorical coding is unavailable; no data-derived cutpoint was used.")
  } else {
    x <- readRDS(file.path(request$outputs_dir, "cox_model.rds"))$model
    outcome <- x[[1]]
    x[[p$time]] <- outcome[, "time"]
    x[[p$event]] <- outcome[, "status"]
    d <- data.frame(time=x[[p$time]], event=x[[p$event]], group=factor(x[[p$exposure]]))
    fit <- survival::survfit(survival::Surv(time, event) ~ group, data=d)
    groups <- levels(d$group)
    curve <- data.frame(time=fit$time, survival=fit$surv,
                        group=rep(groups, as.integer(fit$strata)))
    curve <- rbind(data.frame(time=0, survival=1, group=groups), curve)
    curve <- curve[order(curve$group, curve$time), ]
    counts <- vapply(groups, function(g) paste0(g, ": n = ", sum(d$group == g),
                    " patients, n = ", sum(d$event[d$group == g]), " events"), character(1))
    cox <- read_table("cox.tsv", TRUE)
    reported <- lapply(seq_len(nrow(cox)), function(i) as.list(cox[i, , drop=FALSE]))
    estimates <- vapply(seq_len(nrow(cox)), function(i) {
      term <- cox$term[i]
      code <- coding[[term]]
      comparison <- if (is.null(code)) "adjusted covariate" else paste(code$level, "vs", code$reference)
      matches <- Filter(function(row) identical(row$term, term), request$summary$key_results)
      label <- if (length(matches)) matches[[1]]$display_label else
        if (is.null(code)) paste0(term, ": adjusted covariate") else paste0(p$exposure, ": ", comparison)
      paste0(label, ": HR = ", fixed2(cox[["exp(coef)"]][i]),
             " (95% CI ", fixed2(cox$ci_low[i]), "–", fixed2(cox$ci_high[i]),
             "), p ", probability(cox[["Pr(>|z|)"]][i]))
    }, character(1))
    caption <- paste0("Descriptive Kaplan-Meier estimates from the fitted cohort. Endpoint: ",
                      p$endpoint, "; time unit: ", p$time_unit, "; time origin: ", p$time_origin, ". ",
                      paste(counts, collapse="; "), ". Cox associations reported by the kernel (not estimated from these curves): ",
                      paste(estimates, collapse="; "), ". HR > 1 indicates higher hazard for the stated comparison. ",
                      "Kaplan-Meier curves are unadjusted; Cox estimates retain the kernel's covariate adjustment.")
    if (!is.null(result$log_rank)) caption <- paste0(caption,
      " Log-rank (KM): chi-square = ", sprintf("%.4g", result$log_rank$chi_square),
      ", df = ", result$log_rank$df, ", p ", probability(result$log_rank$p_value),
      "; n = ", result$log_rank$n, " patients. Unadjusted comparison on the same rows.")
    plot <- ggplot(curve, aes(time, survival, colour=group)) + geom_step(linewidth=0.8) +
      scale_y_continuous(limits=c(0,1)) + labs(title="Survival by exposure", subtitle=paste(c(strwrap(paste(counts, collapse="; "), width=105),
          unlist(lapply(estimates, strwrap, width=105))), collapse="\n"),
        x=paste0("Time from ", p$time_origin, " (", p$time_unit, ")"),
        y=paste(p$endpoint, "survival probability"), colour=p$exposure) + theme(legend.position="bottom")
  }
} else if (method == "differential_expression") {
  d <- read_table("differential_expression.tsv")
  tested <- nrow(d)
  below <- sum(d$padj < p$alpha, na.rm=TRUE)
  paired <- if (length(p$pair_by)) paste("paired by", p$pair_by) else "unpaired"
  caption <- paste0(p$contrast, " vs ", p$reference, " on ", p$condition, "; ", paired,
                    "; n = ", tested, " genes tested (all kernel rows, including unavailable p values); n = ", below,
                    " genes below alpha = ", sprintf("%#.2g", p$alpha), ". Positive log2 fold change means higher expression in ",
                    p$contrast, ". Unshrunk kernel estimates; unavailable coordinates omitted. Zero padj is displayed at the smallest positive R double.")
  d <- d[is.finite(d$log2FoldChange) & is.finite(d$padj), , drop=FALSE]
  d$height <- -log10(pmax(d$padj, .Machine$double.xmin))
  d$significance <- factor(ifelse(d$padj < p$alpha, "padj < alpha", "not below alpha"),
                           levels=c("padj < alpha", "not below alpha"))
  plot <- ggplot(d, aes(log2FoldChange, height, colour=significance)) + geom_point(size=1.5) +
    scale_colour_manual(values=c("padj < alpha"="#165B59", "not below alpha"="#B6C7C7"), drop=FALSE) +
    geom_hline(yintercept=-log10(p$alpha), linetype=2) +
    labs(title="Differential expression", subtitle=paste0(p$contrast, " vs ", p$reference,
         "; n = ", tested, " genes; n = ", below, " below alpha = ", sprintf("%#.2g", p$alpha)),
         x="Log2 fold change", y="-log10 adjusted p value", colour=NULL) +
    theme(legend.position="bottom")
} else if (method == "preranked_enrichment") {
  d <- read_table("enrichment.tsv")
  tested <- nrow(d)
  d <- head(d[order(d$padj, na.last=NA), , drop=FALSE], 15)
  d$pathway <- factor(d$pathway, levels=rev(d$pathway))
  caption <- paste0("Rank definition: ", p$rank_definition, "; n = ", tested,
                    " pathways tested. Top ", nrow(d), " pathways by adjusted p value; unavailable adjusted p values omitted. ",
                    "Positive normalized enrichment score (NES) indicates enrichment at the top of the ranking (highest statistic first).")
  height <- 8
  plot <- ggplot(d, aes(NES, pathway)) + geom_col(fill="#1F7A78") +
    scale_y_discrete(labels=wrap) + labs(title="Preranked pathway enrichment",
      subtitle=paste0("n = ", tested, " pathways tested; top ", nrow(d), " by adjusted p value"),
      x="Normalized enrichment score (NES)", y=NULL)
} else if (method == "cohort_selection") {
  audit <- read_table("selection_audit.tsv")
  selected <- sum(audit$selected)
  reasons <- unlist(strsplit(as.character(audit$reason[!audit$selected & !is.na(audit$reason)]), ";", fixed=TRUE))
  counts <- table(reasons[nzchar(reasons)])
  d <- data.frame(label=c("Selected", "Excluded (any reason)", if (length(counts)) paste0("Excluded: ", names(counts)) else character()),
                  n=c(selected, nrow(audit)-selected, as.integer(counts)))
  patient_only <- "patient_id" %in% names(audit) && !"sample_id" %in% names(audit)
  unit <- if (patient_only) "patients" else "samples"
  # The input is what reached the recipe; an upstream admission or pinned selection may already have excluded
  # records (MSKCC demonstration, 2026-11-01), so name the stage and point to the report's full cohort flow.
  caption <- paste0("Recipe filter stage only: the input is the records that reached this recipe; exclusions made ",
                    "before it (admission or pinned selection), if any, are not shown here and, where recorded, appear ",
                    "in the report's cohort-flow table. ",
                    "Unit: ", unit, " (selection_audit.tsv rows); requested selection unit: ", p$unit,
                    ". n = ", nrow(audit), " input ", unit, "; n = ", selected, " selected; n = ",
                    nrow(audit)-selected, " excluded. Exclusion reasons may overlap; reason counts must not be summed as unique ", unit, ". ",
                    if (patient_only) "" else "Excluded patient counts are unavailable from this audit.")
  plot <- ggplot(d, aes(n, factor(label, levels=rev(d$label)))) + geom_col(fill="#1F7A78") +
    geom_text(aes(label=paste0("n = ", n)), hjust=-0.15, colour=ink, size=4) +
    scale_x_continuous(breaks=integer_breaks, expand=expansion(mult=c(0, 0.18))) +
    scale_y_discrete(labels=wrap) + labs(title="Cohort selection: recipe filter stage", subtitle=paste0("n = ", nrow(audit), " input ", unit,
      " reaching the recipe; earlier exclusions, if any, not shown"),
      x=paste("Number of", unit), y=NULL)
} else if (method == "genomic_association") {
  if (identical(p$mode, "gene_frequency")) {
    d <- read_table("contingency.tsv", characters=TRUE)
    if (p$kind %in% c("cna", "alteration")) d <- d[d$category == "cna_state",,drop=FALSE]
    if (!nrow(d)) d <- data.frame(label="No selected mutations", n=0)
    d$n <- as.numeric(d$n)
    d$label <- factor(d$label, levels=d$label)
    caption <- paste0(p$gene, " ", p$kind, "; n = ", result$n_patients,
      " assayed primary-tumor patients. Unassayed patients excluded. Descriptive counts; p not applicable: no comparator or null.")
    plot <- ggplot(d, aes(label, n)) + geom_col(fill="#1F7A78") +
      geom_text(aes(label=n), vjust=-0.5, colour=ink, size=4) +
      scale_y_continuous(breaks=integer_breaks, expand=expansion(mult=c(0, 0.15))) +
      scale_x_discrete(labels=wrap) +
      labs(title=paste(p$gene, "descriptive frequency"), subtitle=paste0("n = ", result$n_patients, " patients"),
           x=if (p$kind == "mutation") "Selected mutation class" else "CNA state", y="Patients")
  } else if (identical(p$mode, "gene_by_group")) {
    d <- read_table("contingency.tsv", TRUE)
    for (field in c("n", "carriers", "proportion", "ci_low", "ci_high")) d[[field]] <- as.numeric(d[[field]])
    d$group <- factor(d$group, levels=d$group)
    carrier_kind <- if (is.null(p$kind) || p$kind == "mutation") "mutation" else "alteration"
    caption <- paste0(p$gene, " ", carrier_kind, " frequencies by ", p$group_column,
      "; n = ", result$n_patients, " assayed patients. Exact Clopper-Pearson 95% confidence intervals. ",
      paste(paste0(d$group, ": n = ", d$n, ", carriers = ", d$carriers), collapse="; "),
      ". Empty groups have no estimated proportion. ", result$comparison)
    plot <- ggplot(d, aes(group, 100*proportion)) + geom_col(fill="#1F7A78", na.rm=TRUE) +
      geom_errorbar(aes(ymin=100*ci_low, ymax=100*ci_high), width=0.2, colour=ink, na.rm=TRUE) +
      scale_x_discrete(labels=function(label) paste0(label, "\nn = ", d$n[match(label, d$group)]), drop=FALSE) +
      scale_y_continuous(limits=c(0,100)) +
      labs(title=paste(p$gene, carrier_kind, "frequency"), subtitle=paste0("n = ", result$n_patients, " assayed patients"),
           x=p$group_column, y=paste(carrier_kind, "carriers (%)"))
  } else {
    d <- read_table("contingency.tsv")
    caption <- paste0("n = ", result$n_patients, " patients. Counts for ", p$feature_a,
                      " and ", p$feature_b, "; 1 = present, 0 = absent. Descriptive counts only; association does not establish causality.")
    plot <- ggplot(d, aes(factor(feature_a), factor(feature_b), fill=n)) +
      geom_tile(colour="white", linewidth=1) + geom_text(aes(label=paste0("n = ", n)), colour=ink, size=5) +
      scale_fill_gradient(low="#F0F8F7", high="#7BBAB7", breaks=integer_breaks) + coord_equal() +
      labs(title="Genomic feature counts", subtitle=paste0("n = ", result$n_patients, " patients"),
           x=p$feature_a, y=p$feature_b, fill="Patients")
  }
} else if (method == "single_cell_preprocess") {
  d <- read_table("cells_per_sample.tsv")
  caption <- paste0("n = ", sum(d$n_cells), " retained cells across n = ", nrow(d),
                    " samples; n = ", result$n_patients, " patients with retained cells. ",
                    "Bars show retained cells per sample; removed cells per sample are unavailable. Cells are not independent patients.")
  plot <- ggplot(d, aes(sample_id, n_cells)) + geom_col(fill="#1F7A78") +
    geom_text(aes(label=paste0("n = ", n_cells)), vjust=-0.5, colour=ink, size=4) +
    scale_y_continuous(breaks=integer_breaks, expand=expansion(mult=c(0, 0.15))) +
    labs(title="Retained cells per sample", subtitle=paste0("n = ", sum(d$n_cells), " retained cells"),
         x="Sample", y="Retained cells") + theme(axis.text.x=element_text(angle=45, hjust=1))
} else stop("Unknown recipe method")
# Atomic directory creation is the no-overwrite guard, including concurrent calls.
if (!dir.create(figures, showWarnings=FALSE)) stop("figures/ already exists; no overwrite")
entries <- list()
if (!is.null(plot)) {
  filename <- paste0(method, ".png")
  ggsave(file.path(figures, filename), plot=plot, width=10, height=height, units="in", dpi=200, bg="white")
  entries <- list(list(file=filename, caption=caption, reported_cox=reported))
}
if (!is.null(forest)) {
  filename <- "survival_cox_forest.png"
  ggsave(file.path(figures, filename), plot=forest, width=11,
         height=max(4, 1.8 + nrow(forest_data)*0.85), units="in", dpi=200, bg="white")
  entries <- c(entries, list(list(file=filename, caption=forest_caption,
    reported_cox=lapply(seq_len(nrow(cox_forest)), function(i) as.list(cox_forest[i, , drop=FALSE])))))
}
jsonlite::write_json(list(method=method, status="SCIENTIFIC_REVIEW_REQUIRED", claim_level="ASSOCIATION_ONLY",
                         figures=entries, notes=notes), file.path(figures, "figures.json"),
                     auto_unbox=TRUE, pretty=TRUE, null="null")
