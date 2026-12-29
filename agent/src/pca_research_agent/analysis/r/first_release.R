# Parameterized analysis kernels. This script is NOT a data-admission boundary.
# Production invocation must be owned by an authorized native workflow adapter.
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 2L) stop("Usage: first_release.R <request.json> <new_output_directory>")
if (!requireNamespace("jsonlite", quietly=TRUE)) stop("jsonlite is required")
request <- jsonlite::fromJSON(args[[1]], simplifyVector=TRUE)
out <- args[[2]]
if (dir.exists(out) || file.exists(out)) stop("Output exists; preserve earlier attempts")
dir.create(out, recursive=TRUE)
set.seed(42)
options(stringsAsFactors=FALSE, digits=17, warn=1)
warnings_seen <- character()
fail <- function(message) stop(message, call.=FALSE)
need <- function(x, names) {
  if (!all(names %in% names(x))) fail(paste("Missing fields:", paste(setdiff(names, names(x)), collapse=",")))
}
table_in <- function(path) {
  columns <- names(read.delim(path, nrows=0, check.names=FALSE))
  ids <- intersect(c("gene_id", "patient_id", "sample_id", "cell_id"), columns)
  x <- read.delim(path, check.names=FALSE, stringsAsFactors=FALSE, na.strings=c("NA", ""),
                 colClasses=setNames(rep("character", length(ids)), ids))
  if (!nrow(x) || anyDuplicated(names(x))) fail("Empty table or duplicate columns")
  x
}
required <- function(x, fields) {
  need(x, fields)
  if (anyNA(x[, fields, drop=FALSE])) fail("Missing required values; no automatic complete-case deletion")
}
unique_id <- function(x, field) {
  required(x, field)
  if (anyDuplicated(x[[field]])) fail(paste("Repeated statistical unit:", field))
}
numeric_fields <- function(x, fields) {
  required(x, fields)
  if (any(!vapply(x[,fields,drop=FALSE], is.numeric, logical(1))) ||
      any(!is.finite(as.matrix(x[,fields,drop=FALSE])))) fail("Expected finite numeric values")
}
safe_names <- function(fields) {
  if (any(!grepl("^[A-Za-z][A-Za-z0-9_]*$", fields)) || anyDuplicated(fields)) fail("Invalid or duplicate model columns")
}
write_table <- function(x, name) write.table(x, file.path(out, name), sep="\t", quote=FALSE, row.names=FALSE, na="NA")
small_groups <- function(counts, tab=NULL) {
  expected <- if (!is.null(tab) && sum(tab) > 0)
    outer(rowSums(tab), colSums(tab)) / sum(tab) else numeric()
  if (any(counts < 20) || any(expected < 5)) warning(paste0(
    "SMALL_GROUPS: group n = ", paste(paste0(names(counts), ": ", counts), collapse=", "),
    " (threshold < 20); 2x2 expected counts = ",
    if (length(expected)) paste(format(as.vector(t(expected)), digits=6, trim=TRUE), collapse=", ")
    else "not applicable", " (threshold < 5). Estimates may be imprecise or unstable; this does not establish absence of association."), call.=FALSE)
}
counts_in <- function(path) {
  x <- table_in(path)
  unique_id(x, "gene_id")
  m <- as.matrix(x[,setdiff(names(x), "gene_id"),drop=FALSE])
  if (!is.numeric(m) || !ncol(m) || anyNA(m) || any(!is.finite(m)) ||
      any(m < 0) || any(m != floor(m)) || any(m > .Machine$integer.max)) fail("Counts must be finite nonnegative integers, not TPM/log expression")
  rownames(m) <- x$gene_id
  if (any(colSums(m) == 0)) fail("Zero-library sample/cell")
  m
}
align_metadata <- function(m, meta, id) {
  unique_id(meta, id)
  if (!setequal(colnames(m), meta[[id]])) fail("Matrix and metadata identifiers differ")
  meta[match(colnames(m), meta[[id]]), , drop=FALSE]
}
run <- function() {
  need(request, c("method", "parameters", "inputs"))
  p <- request$parameters; inputs <- request$inputs
  # jsonlite represents [] as list(), unlike nonempty string arrays.
  # Normalize only this explicitly array-valued field, rejecting nested/nonstring values.
  if ("covariates" %in% names(p)) {
    if (is.list(p$covariates) && length(p$covariates) == 0L) p$covariates <- character()
    if (!is.character(p$covariates)) fail("covariates must be an array of column names")
  }
  method <- request$method
  summary <- list(method=method, seed=42, interpretation="Exploratory association; not causal evidence")
  if (method == "cohort_selection") {
    need(inputs, "metadata"); need(p, c("filters", "unit"))
    x <- table_in(inputs$metadata)
    if (!p$unit %in% c("patient_id", "sample_id")) fail("Specify patient_id or sample_id as unit")
    patient_only <- p$unit == "patient_id" && !"sample_id" %in% names(x)
    if (patient_only) {
      unique_id(x, "patient_id")
    } else {
      required(x, c("patient_id", "sample_id")); unique_id(x, "sample_id")
    }
    if (!length(p$filters) || is.null(names(p$filters))) fail("Explicit named filters required")
    selected <- rep(TRUE, nrow(x))
    reasons <- rep("", nrow(x))
    for (field in names(p$filters)) {
      need(x, field)
      if (!length(p$filters[[field]]) || anyNA(p$filters[[field]])) fail("Empty filter")
      pass <- !is.na(x[[field]]) & x[[field]] %in% p$filters[[field]]
      reasons[!pass] <- paste0(reasons[!pass], field, ";")
      selected <- selected & pass
    }
    if (p$unit == "patient_id" && anyDuplicated(x$patient_id[selected])) fail("Selected patients have repeated samples; choose a justified sampling rule upstream")
    write_table(x[selected,,drop=FALSE], "selected_metadata.tsv")
    audit <- if (patient_only) data.frame(patient_id=x$patient_id, selected=selected, reason=reasons) else
      data.frame(sample_id=x$sample_id, selected=selected, reason=reasons)
    write_table(audit, "selection_audit.tsv")
    if (!patient_only) summary$n_samples <- sum(selected)
    summary$n_patients <- length(unique(x$patient_id[selected]))
    summary$independence_verified <- FALSE
  } else if (method == "genomic_association") {
    if (identical(p$mode, "gene_frequency")) {
      need(inputs, "table"); need(p, c("gene", "kind"))
      x <- table_in(inputs$table); unique_id(x, "patient_id")
      column <- if (p$kind == "mutation") p$gene else paste0(p$gene, "_ALTERED")
      required(x, column)
      values <- x[[column]]
      if (!nrow(x) || !all(values %in% c(0,1))) fail("Nonempty assayed binary statuses required")
      n <- nrow(x); carriers <- sum(values); proportion <- carriers/n
      z <- qnorm(0.975); divisor <- 1 + z^2/n
      center <- (proportion + z^2/(2*n))/divisor
      half <- z*sqrt(proportion*(1-proportion)/n + z^2/(4*n^2))/divisor
      summary$frequency <- list(n=n, carriers=carriers, proportion=proportion,
        ci_low=max(0, center-half), ci_high=min(1, center+half), ci_method="Wilson", confidence_level="95%",
        p_value=NA_real_, p_value_reason="Not applicable: no comparator or prespecified null hypothesis.")
      distribution <- data.frame(category=character(), label=character(), n=integer())
      if (p$kind %in% c("cna", "alteration")) {
        cna_column <- paste0(p$gene, "_CNA"); required(x, cna_column)
        if (!all(x[[cna_column]] %in% -2:2)) fail("Discrete CNA calls required")
        distribution <- rbind(distribution, data.frame(category="cna_state", label=as.character(-2:2),
          n=as.integer(table(factor(x[[cna_column]], levels=-2:2)))))
      }
      if (p$kind %in% c("mutation", "alteration")) {
        class_column <- paste0(p$gene, "_CLASSES"); need(x, class_column)
        classes <- lapply(ifelse(is.na(x[[class_column]]), "", x[[class_column]]),
          function(v) unique(strsplit(v, ";", fixed=TRUE)[[1]]))
        labels <- sort(unique(unlist(classes))); labels <- labels[nzchar(labels)]
        for (label in labels) distribution <- rbind(distribution,
          data.frame(category="mutation_class", label=label,
                     n=sum(vapply(classes, function(v) label %in% v, logical(1)))))
      }
      write_table(distribution, "contingency.tsv")
      write_table(data.frame(odds_ratio=numeric(), ci_low=numeric(), ci_high=numeric(),
                            p_value=numeric(), n=integer()), "association.tsv")
      summary$n_patients <- n
    } else if (identical(p$mode, "gene_by_group")) {
      need(inputs, "table"); need(p, c("gene", "group_column"))
      x <- table_in(inputs$table); unique_id(x, "patient_id")
      gene_column <- if (!is.null(p$kind) && p$kind %in% c("cna", "alteration")) paste0(p$gene, "_ALTERED") else p$gene
      required(x, c(gene_column, p$group_column))
      if (!all(x[[gene_column]] %in% c(0,1))) fail("Features must be assayed binary statuses")
      # Keep clinical codes string-exact, including numeric-looking labels.
      x[[p$group_column]] <- read.delim(inputs$table, check.names=FALSE,
        colClasses="character", na.strings=NULL)[[p$group_column]]
      if (!is.null(p$group_map)) {
        if (!is.null(p$groups)) fail("groups and group_map are mutually exclusive")
        raw_values <- unlist(p$group_map, use.names=FALSE)
        if (anyDuplicated(raw_values)) fail("Raw values overlap")
        raw <- x[[p$group_column]]
        merged <- rep(NA_character_, length(raw))
        for (label in names(p$group_map)) merged[raw %in% p$group_map[[label]]] <- label
        x[[p$group_column]] <- merged
        p$groups <- names(p$group_map)
      }
      labels <- if (is.null(p$groups)) sort(unique(x[[p$group_column]])) else p$groups
      keep <- x[[p$group_column]] %in% labels
      summary$group_exclusions <- list(list(reason="Group not requested", n=sum(!keep)))
      x <- x[keep,,drop=FALSE]
      if (!nrow(x)) fail("No patients in requested groups")
      frequencies <- do.call(rbind, lapply(labels, function(label) {
        values <- x[[gene_column]][x[[p$group_column]] == label]
        n <- length(values); carriers <- sum(values)
        ci <- if (n) binom.test(carriers, n, conf.level=0.95)$conf.int else c(NA_real_, NA_real_)
        data.frame(group=label, n=n, carriers=carriers,
                   proportion=if (n) carriers/n else NA_real_, ci_low=ci[1], ci_high=ci[2])
      }))
      small_groups(setNames(frequencies$n, labels), if (length(labels) == 2L)
        cbind(frequencies$carriers, frequencies$n - frequencies$carriers) else NULL)
      write_table(frequencies, "contingency.tsv")
      association <- data.frame(odds_ratio=numeric(), ci_low=numeric(), ci_high=numeric(),
                                p_value=numeric(), n=integer())
      summary$comparison <- "Descriptive group frequencies; no adjustment. Fisher comparison requires exactly two nonempty groups."
      if (length(labels) == 2L && all(frequencies$n > 0)) {
        tab <- cbind(frequencies$carriers, frequencies$n - frequencies$carriers)
        fit <- fisher.test(tab, conf.level=0.95, alternative="two.sided")
        association <- data.frame(odds_ratio=unname(fit$estimate), ci_low=fit$conf.int[1],
                                 ci_high=fit$conf.int[2], p_value=fit$p.value, n=nrow(x))
        summary$comparison <- paste0(labels[1], " vs ", labels[2],
          ": Fisher's exact test; OR > 1 means higher ",
          if (identical(gene_column, p$gene)) "mutation" else "alteration", " odds in ", labels[1],
          ". Unadjusted descriptive association, not causal.")
      }
      write_table(association, "association.tsv")
      summary$n_patients <- nrow(x)
    } else {
      need(inputs, "table"); need(p, c("feature_a", "feature_b"))
      if (identical(p$feature_a, p$feature_b)) fail("Two distinct features required")
      x <- table_in(inputs$table); unique_id(x, "patient_id")
      required(x, c(p$feature_a, p$feature_b))
      a <- x[[p$feature_a]]; b <- x[[p$feature_b]]
      if (!all(a %in% c(0,1)) || !all(b %in% c(0,1))) fail("Features must be assayed binary statuses; missing is not wild type")
      if (length(unique(a)) < 2 || length(unique(b)) < 2) fail("Both features require two observed states")
      tab <- table(factor(a, levels=c(1,0)), factor(b, levels=c(1,0)))
      small_groups(c(setNames(rowSums(tab), paste0(p$feature_a, c(" present", " absent"))),
                     setNames(colSums(tab), paste0(p$feature_b, c(" present", " absent")))), tab)
      fit <- fisher.test(tab, conf.level=0.95, alternative="two.sided")
      write_table(data.frame(feature_a=c(1,1,0,0), feature_b=c(1,0,1,0),
                             n=c(tab[1,1],tab[1,2],tab[2,1],tab[2,2])), "contingency.tsv")
      write_table(data.frame(odds_ratio=unname(fit$estimate), ci_low=fit$conf.int[1],
                             ci_high=fit$conf.int[2], p_value=fit$p.value, n=nrow(x)), "association.tsv")
      summary$n_patients <- nrow(x)
    }
  } else if (method == "survival_cox") {
    need(inputs, "table"); need(p, c("time", "event", "exposure", "covariates", "endpoint", "time_unit", "time_origin", "competing_events"))
    if (!identical(p$competing_events, FALSE)) fail("Competing events require a separately specified method")
    if (any(!nzchar(c(p$endpoint,p$time_unit,p$time_origin)))) fail("Endpoint semantics must be explicit")
    if (!requireNamespace("survival", quietly=TRUE)) fail("survival is required")
    x <- table_in(inputs$table); unique_id(x, "patient_id")
    if (!is.null(p$exposure_groups)) {
      g <- p$exposure_groups
      need(x, p$exposure)
      # Preserve string-exact values, including numeric-looking codes and whitespace.
      raw <- read.delim(inputs$table, check.names=FALSE, colClasses="character",
                        na.strings=NULL)[[p$exposure]]
      grouped <- rep(NA_character_, length(raw))
      if (g$kind == "map") {
        labels <- names(g$groups)
        for (label in labels) grouped[raw %in% g$groups[[label]]] <- label
        reason <- "Exposure value not in a declared group"
      } else if (g$kind == "threshold") {
        labels <- c(g$at_or_below_label, g$above_label)
        value <- suppressWarnings(as.numeric(raw))
        valid <- is.finite(value)
        grouped[valid] <- ifelse(value[valid] > g$cut, g$above_label, g$at_or_below_label)
        reason <- "Exposure value is not a finite number"
      } else fail("Unknown exposure grouping kind")
      keep <- !is.na(grouped)
      summary$exposure_grouping <- jsonlite::fromJSON(args[[1]], simplifyVector=FALSE)$parameters$exposure_groups
      summary$exposure_group_exclusions <- list(list(reason=reason, n=sum(!keep)))
      x <- x[keep,,drop=FALSE]
      x[[p$exposure]] <- factor(grouped[keep], levels=c(g$reference, setdiff(labels, g$reference)))
    }
    if (is.null(p$exposure_groups) && is.list(p$exposure_source) &&
        p$exposure_source$kind %in% c("mutation", "alteration")) {
      required(x, p$exposure)
      if (!all(x[[p$exposure]] %in% c(0, 1))) fail("Binary genomic exposure required")
      labels <- if (p$exposure_source$kind == "mutation") c("wild type", "mutated") else c("not altered", "altered")
      x[[p$exposure]] <- factor(x[[p$exposure]], levels=c(0,1), labels=labels)
    }
    if (is.null(p$exposure_groups) && is.list(p$exposure_source) &&
        identical(p$exposure_source$kind, "cna")) {
      required(x, p$exposure)
      raw <- as.character(x[[p$exposure]])
      if (!all(raw %in% c("-2", "-1", "0", "1", "2"))) fail("Discrete CNA states required")
      x[[p$exposure]] <- factor(raw, levels=intersect(c("0", "-2", "-1", "1", "2"), unique(raw)))
    }
    fields <- c(p$time,p$event,p$exposure,p$covariates); safe_names(fields); required(x, fields)
    numeric_fields(x,c(p$time,p$event)); if (any(x[[p$time]]<=0)) fail("Follow-up must be positive")
    if (!all(x[[p$event]] %in% c(0,1)) || sum(x[[p$event]]) == 0) fail("Event must be 0/1 with observed events")
    exposure_levels <- if (is.factor(x[[p$exposure]])) levels(x[[p$exposure]]) else
      sort(unique(as.character(x[[p$exposure]])))
    if (is.factor(x[[p$exposure]]) || length(exposure_levels) == 2L) {
      summary$exposure_group_counts <- lapply(exposure_levels, function(label) {
        selected <- x[[p$exposure]] == label
        list(label=label, n=sum(selected), events=sum(x[[p$event]][selected]))
      })
    }
    rhs <- c(p$exposure, p$covariates)
    model <- as.formula(paste0("survival::Surv(",p$time,",",p$event,") ~ ",paste(rhs,collapse=" + ")))
    design <- model.matrix(reformulate(rhs), x)
    if (qr(design)$rank < ncol(design)) fail("Rank-deficient model")
    fit <- survival::coxph(model, data=x, ties="efron", x=TRUE, y=TRUE, model=TRUE)
    if (any(!is.finite(coef(fit))) || any(!is.finite(vcov(fit)))) fail("Non-finite Cox fit")
    s <- summary(fit); ph <- survival::cox.zph(fit)
    # Describe the fitted exposure columns without changing the model or contrasts.
    exposure_columns <- fit$assign[[p$exposure]]
    summary$exposure_coding <- setNames(lapply(exposure_columns, function(j) {
      if (!is.null(fit$xlevels[[p$exposure]]) || is.logical(fit$model[[p$exposure]])) {
        values <- as.character(fit$model[[p$exposure]])
        reference <- unique(values[rowSums(abs(fit$x[,exposure_columns,drop=FALSE])) == 0])
        level <- unique(values[fit$x[,j] == 1])
        if (length(reference) == 1L && length(level) == 1L)
          return(list(kind="categorical", level=level, reference=reference))
        return(list(kind="unavailable"))
      }
      values <- fit$model[[p$exposure]]
      if (is.numeric(values) && setequal(unique(values), c(0,1)))
        return(list(kind="binary", level="1", reference="0"))
      list(kind="continuous")
    }), names(coef(fit))[exposure_columns])
    write_table(data.frame(term=rownames(s$coefficients), s$coefficients,
                           ci_low=s$conf.int[,3],ci_high=s$conf.int[,4],check.names=FALSE), "cox.tsv")
    write_table(data.frame(term=rownames(ph$table),ph$table,check.names=FALSE), "ph_diagnostics.tsv")
    saveRDS(fit,file.path(out,"cox_model.rds"))
    summary$n_patients <- nrow(x); summary$n_events <- sum(x[[p$event]])
    summary$events_per_coefficient <- summary$n_events / length(coef(fit))
    summary$constant_hr_review_required <- any(ph$table[,"p"] < 0.05)
    summary$low_information_review_required <- summary$events_per_coefficient < 10
    summary$endpoint <- p$endpoint; summary$time_origin <- p$time_origin; summary$time_unit <- p$time_unit
    kinds <- vapply(summary$exposure_coding, function(code) code$kind, character(1))
    group_events <- integer()
    if (length(kinds) && all(kinds %in% c("binary", "categorical"))) {
      # Use the fitted cohort; KM uses this same model frame.
      outcome <- fit$y
      km <- data.frame(time=outcome[, "time"], event=outcome[, "status"],
                       group=factor(fit$model[[p$exposure]]))
      logrank <- survival::survdiff(survival::Surv(time, event) ~ group, data=km)
      df <- length(logrank$n) - 1L
      summary$log_rank <- list(chi_square=unname(logrank$chisq), df=df,
                              p_value=pchisq(logrank$chisq, df=df, lower.tail=FALSE),
                              n=nrow(km))
      group_events <- tapply(km$event, km$group, sum)
    }
    summary$event_counts <- list(total=summary$n_events, by_group=as.list(group_events))
    if (summary$n_events < 20 || any(group_events < 5)) {
      warning(paste0("FEW_EVENTS: total events = ", summary$n_events,
        " (threshold < 20); events by exposure group = ",
        if (length(group_events)) paste(paste0(names(group_events), ": ", group_events), collapse=", ")
        else "not applicable (continuous exposure)",
        " (threshold < 5 per group). Estimates may be imprecise or unstable; analysis is not blocked."), call.=FALSE)
    }
  } else if (method == "differential_expression") {
    need(inputs,c("counts","metadata")); need(p,c("condition","reference","contrast","covariates","pair_by","alpha"))
    if (!requireNamespace("DESeq2",quietly=TRUE)) fail("DESeq2 is required")
    if (!is.numeric(p$alpha) || p$alpha<=0 || p$alpha>=1) fail("Invalid alpha")
    m <- counts_in(inputs$counts); meta <- align_metadata(m,table_in(inputs$metadata),"sample_id")
    required(meta,c("patient_id",p$condition,p$covariates))
    if (p$reference == p$contrast || !setequal(unique(meta[[p$condition]]),c(p$reference,p$contrast))) fail("This recipe requires exactly the two specified groups")
    meta[[p$condition]] <- factor(meta[[p$condition]],levels=c(p$reference,p$contrast))
    if (any(table(meta[[p$condition]]) < 3)) fail("Initial recipe policy: at least three biological samples per group")
    terms <- c(p$covariates,p$condition)
    if (!is.null(p$pair_by)) {
      if (!identical(p$pair_by,"patient_id")) fail("Paired recipe requires patient_id blocking")
      if (any(table(meta$patient_id,meta[[p$condition]]) != 1)) fail("Paired design requires exactly one sample per patient per condition")
      meta$patient_id <- factor(meta$patient_id); terms <- c("patient_id",terms)
    } else unique_id(meta,"patient_id")
    safe_names(terms); design <- reformulate(terms)
    mm <- model.matrix(design,meta)
    if (qr(mm)$rank < ncol(mm) || nrow(mm)<=ncol(mm)) fail("Confounded/rank-deficient design or no residual degrees of freedom")
    rownames(meta) <- meta$sample_id
    dds <- DESeq2::DESeqDataSetFromMatrix(m,meta,design=design)
    dds <- DESeq2::DESeq(dds,quiet=TRUE,parallel=FALSE)
    res <- as.data.frame(DESeq2::results(dds,contrast=c(p$condition,p$contrast,p$reference),alpha=p$alpha))
    res$na_reason <- ifelse(res$baseMean==0,"ALL_ZERO",ifelse(is.na(res$pvalue),"PVALUE_UNAVAILABLE_REVIEW",ifelse(is.na(res$padj),"INDEPENDENT_FILTERING","NONE")))
    write_table(data.frame(gene_id=rownames(res),res,check.names=FALSE),"differential_expression.tsv")
    keep <- is.finite(res$stat)
    write_table(data.frame(gene_id=rownames(res)[keep],stat=res$stat[keep]),"rank_statistics.tsv")
    write_table(data.frame(sample_id=meta$sample_id,size_factor=DESeq2::sizeFactors(dds)),"normalization.tsv")
    summary$n_samples <- ncol(m); summary$n_patients <- length(unique(meta$patient_id)); summary$n_genes <- nrow(m)
    summary$contrast <- c(p$condition,p$contrast,p$reference)
    summary$lfc_type <- "UNSHRUNK_MODEL_ESTIMATE"; summary$design <- deparse(design)
  } else if (method == "preranked_enrichment") {
    need(inputs,c("ranks","gene_sets")); need(p,c("min_size","max_size","gene_set_release","rank_definition"))
    if (!requireNamespace("fgsea",quietly=TRUE)) fail("fgsea is required")
    x <- table_in(inputs$ranks); unique_id(x,"gene_id"); numeric_fields(x,"stat")
    gs <- table_in(inputs$gene_sets); required(gs,c("pathway","gene_id"))
    if (anyDuplicated(gs[,c("pathway","gene_id")])) fail("Duplicate gene-set memberships")
    if (p$min_size<1 || p$max_size<p$min_size || !nzchar(p$gene_set_release) || !nzchar(p$rank_definition)) fail("Invalid enrichment parameters")
    ranks <- setNames(x$stat,x$gene_id); ranks <- sort(ranks,decreasing=TRUE)
    if (length(unique(ranks))<2) fail("All ranks are tied")
    sets <- split(gs$gene_id,gs$pathway)
    coverage <- vapply(sets,function(s) sum(s %in% names(ranks)),integer(1))
    if (!any(coverage>=p$min_size & coverage<=p$max_size)) fail("No eligible gene sets overlap the rank universe")
    fit <- as.data.frame(fgsea::fgseaMultilevel(pathways=sets,stats=ranks,minSize=p$min_size,maxSize=p$max_size,nproc=1,eps=0))
    fit$leadingEdge <- vapply(fit$leadingEdge,paste,collapse=";",character(1))
    write_table(fit,"enrichment.tsv"); write_table(data.frame(pathway=names(coverage),overlap=coverage),"gene_set_overlap.tsv")
    summary$n_ranked_genes <- nrow(x); summary$tied_fraction <- mean(duplicated(ranks)); summary$gene_set_release <- p$gene_set_release
  } else if (method == "single_cell_preprocess") {
    need(inputs,c("counts","metadata")); need(p,c("min_features","max_features","max_mt_percent","mitochondrial_genes","n_features","n_pcs","doublet_review","ambient_review"))
    if (!requireNamespace("Seurat",quietly=TRUE)) fail("Seurat is required")
    if (!p$doublet_review %in% c("REVIEWED","NOT_APPLICABLE") || !p$ambient_review %in% c("REVIEWED","NOT_APPLICABLE")) fail("Doublet and ambient RNA handling must be reviewed upstream")
    m <- counts_in(inputs$counts); meta <- align_metadata(m,table_in(inputs$metadata),"cell_id")
    required(meta,c("patient_id","sample_id"))
    if (any(vapply(split(meta$patient_id,meta$sample_id),function(x) length(unique(x)),integer(1)) != 1)) fail("Sample maps to multiple patients")
    if (p$min_features<1 || p$max_features<p$min_features || p$max_mt_percent<0 || p$max_mt_percent>100) fail("Invalid explicit QC limits")
    if (!length(p$mitochondrial_genes) || !any(p$mitochondrial_genes %in% rownames(m))) fail("Explicit matching mitochondrial features required")
    detected <- colSums(m>0); mt <- 100*colSums(m[rownames(m) %in% p$mitochondrial_genes,,drop=FALSE])/colSums(m)
    keep <- detected>=p$min_features & detected<=p$max_features & mt<=p$max_mt_percent
    write_table(data.frame(cell_id=colnames(m),n_counts=colSums(m),n_features=detected,mt_percent=mt,retained=keep),"cell_qc.tsv")
    if (sum(keep)<4 || p$n_pcs<2 || p$n_pcs>=min(sum(keep),p$n_features,nrow(m))) fail("Insufficient cells/features or invalid PCA dimensions")
    meta <- meta[keep,,drop=FALSE]; rownames(meta) <- meta$cell_id
    seu <- Seurat::CreateSeuratObject(counts=m[,keep,drop=FALSE],meta.data=meta,min.cells=0,min.features=0)
    seu <- Seurat::NormalizeData(seu,normalization.method="LogNormalize",scale.factor=10000,verbose=FALSE)
    seu <- Seurat::FindVariableFeatures(seu,selection.method="vst",nfeatures=p$n_features,verbose=FALSE)
    seu <- Seurat::ScaleData(seu,verbose=FALSE)
    seu <- Seurat::RunPCA(seu,npcs=p$n_pcs,seed.use=42,verbose=FALSE)
    write_table(data.frame(cell_id=colnames(seu),Seurat::Embeddings(seu,"pca"),check.names=FALSE),"cell_pca.tsv")
    write_table(data.frame(sample_id=names(table(meta$sample_id)),n_cells=as.integer(table(meta$sample_id))),"cells_per_sample.tsv")
    saveRDS(seu,file.path(out,"preprocessed_seurat.rds"))
    summary$n_input_cells <- ncol(m); summary$n_retained_cells <- ncol(seu); summary$n_patients <- length(unique(meta$patient_id))
    summary$limitations <- "QC/normalization/PCA only; no cell identity, integration, trajectory or between-patient inference"
  } else fail("Unknown method")
  summary$status <- "SCIENTIFIC_REVIEW_REQUIRED"
  summary
}
tryCatch({
  result <- withCallingHandlers(run(),warning=function(w) {warnings_seen <<- c(warnings_seen,conditionMessage(w))})
  result$warnings <- unique(warnings_seen)
  result$parameters <- request$parameters
  jsonlite::write_json(result,file.path(out,"result.json"),auto_unbox=TRUE,pretty=TRUE,na="null",digits=16)
  writeLines(capture.output(sessionInfo()),file.path(out,"sessionInfo.txt"))
},error=function(e) {
  jsonlite::write_json(list(status="FAILED",error=conditionMessage(e),warnings=unique(warnings_seen)),file.path(out,"failure.json"),auto_unbox=TRUE,pretty=TRUE)
  writeLines(capture.output(sessionInfo()),file.path(out,"sessionInfo.txt"))
  quit(status=1)
})
