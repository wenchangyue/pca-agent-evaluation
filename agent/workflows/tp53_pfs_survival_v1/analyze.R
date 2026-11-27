#!/usr/bin/env Rscript

set.seed(42)
options(digits = 17)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: analyze.R <patient_survival.csv> <results_dir>")
}
if (!requireNamespace("survival", quietly = TRUE)) {
  stop("survival is required for this registered workflow")
}

input_path <- normalizePath(args[[1]], mustWork = TRUE)
results_dir <- args[[2]]
dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)

data <- read.csv(
  input_path,
  stringsAsFactors = FALSE,
  check.names = FALSE,
  na.strings = c("")
)
required_columns <- c(
  "sample_id",
  "patient_id",
  "sample_type",
  "tp53_mutant",
  "tp53_mutation_record_count",
  "pfs_months",
  "pfs_event",
  "age",
  "path_t_stage",
  "path_t_advanced",
  "erg_sv_positive"
)
missing_columns <- setdiff(required_columns, names(data))
if (length(missing_columns) > 0) {
  stop(paste("Missing input columns:", paste(missing_columns, collapse = ", ")))
}
if (nrow(data) < 1 || anyDuplicated(data$sample_id) || anyDuplicated(data$patient_id)) {
  stop("Input must contain one unique sample and one unique patient per row")
}
if (any(is.na(data[, c(
  "sample_id", "patient_id", "sample_type", "tp53_mutant",
  "pfs_months", "pfs_event", "age", "erg_sv_positive"
)]))) {
  stop("Required primary-analysis fields contain missing values")
}
if (!all(data$sample_type == "Primary Solid Tumor")) {
  stop("Workflow accepts only Primary Solid Tumor samples")
}
if (!all(data$tp53_mutant %in% c(0, 1)) ||
    !all(data$pfs_event %in% c(0, 1)) ||
    !all(data$erg_sv_positive %in% c(0, 1))) {
  stop("Mutation, event and ERG fields must be binary")
}
if (any(data$pfs_months <= 0) || any(data$age < 18 | data$age > 100)) {
  stop("PFS time or age is outside the registered validity range")
}
if (length(unique(data$tp53_mutant)) != 2) {
  stop("Both prespecified TP53 groups are required")
}
if (any(tapply(data$pfs_event, data$tp53_mutant, sum) < 1)) {
  stop("Both TP53 groups require at least one observed progression event")
}

data$tp53_status <- factor(
  ifelse(data$tp53_mutant == 1, "TP53 mutant", "TP53 wild type"),
  levels = c("TP53 wild type", "TP53 mutant")
)
surv_object <- survival::Surv(data$pfs_months, data$pfs_event)

primary_fit <- survival::coxph(
  surv_object ~ tp53_mutant,
  data = data,
  ties = "efron",
  x = TRUE,
  y = TRUE
)
primary_summary <- summary(primary_fit)
primary_ph <- survival::cox.zph(primary_fit, transform = "km")
primary_coef <- primary_summary$coefficients["tp53_mutant", ]
primary_ci <- primary_summary$conf.int["tp53_mutant", ]
primary_ph_table <- primary_ph$table

km_fit <- survival::survfit(surv_object ~ tp53_status, data = data, conf.type = "log")
log_rank <- survival::survdiff(surv_object ~ tp53_status, data = data, rho = 0)
log_rank_p <- stats::pchisq(log_rank$chisq, df = 1, lower.tail = FALSE)

adjusted_data <- data[
  stats::complete.cases(data[, c(
    "pfs_months", "pfs_event", "tp53_mutant", "age",
    "path_t_advanced", "erg_sv_positive"
  )]),
]
adjusted_coefficient_count <- 4
adjusted_event_count <- sum(adjusted_data$pfs_event)
events_per_coefficient <- adjusted_event_count / adjusted_coefficient_count
if (events_per_coefficient < 10) {
  stop(sprintf(
    "Sensitivity model has only %.3f events per coefficient",
    events_per_coefficient
  ))
}

predictor_frame <- adjusted_data[, c(
  "tp53_mutant", "age", "path_t_advanced", "erg_sv_positive"
)]
vif_values <- vapply(
  names(predictor_frame),
  function(name) {
    other_names <- setdiff(names(predictor_frame), name)
    model <- stats::lm(
      stats::reformulate(other_names, response = name),
      data = predictor_frame
    )
    r_squared <- summary(model)$r.squared
    if (!is.finite(r_squared) || r_squared >= 1) {
      return(Inf)
    }
    1 / (1 - r_squared)
  },
  numeric(1)
)
if (any(!is.finite(vif_values)) || max(vif_values) >= 5) {
  stop("Sensitivity-model maximum variance inflation factor is at least 5")
}

adjusted_fit <- survival::coxph(
  survival::Surv(pfs_months, pfs_event) ~
    tp53_mutant + age + path_t_advanced + erg_sv_positive,
  data = adjusted_data,
  ties = "efron",
  x = TRUE,
  y = TRUE
)
adjusted_summary <- summary(adjusted_fit)
adjusted_ph <- survival::cox.zph(adjusted_fit, transform = "km")
adjusted_ph_table <- adjusted_ph$table
adjusted_tp53_coef <- adjusted_summary$coefficients["tp53_mutant", ]
adjusted_tp53_ci <- adjusted_summary$conf.int["tp53_mutant", ]

statistics_output <- data.frame(
  n_total = nrow(data),
  n_tp53_mutant = sum(data$tp53_mutant == 1),
  n_tp53_wild_type = sum(data$tp53_mutant == 0),
  events_total = sum(data$pfs_event),
  events_tp53_mutant = sum(data$pfs_event[data$tp53_mutant == 1]),
  events_tp53_wild_type = sum(data$pfs_event[data$tp53_mutant == 0]),
  primary_hazard_ratio = unname(primary_ci[["exp(coef)"]]),
  primary_ci_low = unname(primary_ci[["lower .95"]]),
  primary_ci_high = unname(primary_ci[["upper .95"]]),
  primary_wald_p = unname(primary_coef[["Pr(>|z|)"]]),
  primary_log_likelihood_p = unname(primary_summary$logtest[["pvalue"]]),
  primary_concordance = unname(primary_summary$concordance[[1]]),
  primary_concordance_se = unname(primary_summary$concordance[[2]]),
  log_rank_chisq = unname(log_rank$chisq),
  log_rank_p = unname(log_rank_p),
  primary_ph_tp53_chisq = unname(primary_ph_table["tp53_mutant", "chisq"]),
  primary_ph_tp53_p = unname(primary_ph_table["tp53_mutant", "p"]),
  primary_ph_global_chisq = unname(primary_ph_table["GLOBAL", "chisq"]),
  primary_ph_global_p = unname(primary_ph_table["GLOBAL", "p"]),
  adjusted_n = nrow(adjusted_data),
  adjusted_events = adjusted_event_count,
  adjusted_coefficient_count = adjusted_coefficient_count,
  adjusted_events_per_coefficient = events_per_coefficient,
  adjusted_max_vif = max(vif_values),
  adjusted_tp53_hazard_ratio = unname(adjusted_tp53_ci[["exp(coef)"]]),
  adjusted_tp53_ci_low = unname(adjusted_tp53_ci[["lower .95"]]),
  adjusted_tp53_ci_high = unname(adjusted_tp53_ci[["upper .95"]]),
  adjusted_tp53_wald_p = unname(adjusted_tp53_coef[["Pr(>|z|)"]]),
  adjusted_ph_tp53_p = unname(adjusted_ph_table["tp53_mutant", "p"]),
  adjusted_ph_global_p = unname(adjusted_ph_table["GLOBAL", "p"]),
  primary_model = "Cox proportional hazards; TP53 mutation status only; Efron ties",
  sensitivity_model = paste(
    "Cox proportional hazards; TP53 status + diagnosis age +",
    "pathological T2 versus T3/T4 + ERG structural-variant status; complete cases"
  ),
  multiple_testing = paste(
    "None; one prespecified primary hypothesis;",
    "log-rank and adjusted model are descriptive/sensitivity analyses"
  ),
  endpoint = "cBioPortal PFS_MONTHS / PFS_STATUS",
  analysis_unit = "One patient represented by one sequenced primary tumor sample",
  seed = 42,
  stringsAsFactors = FALSE
)
write.csv(
  statistics_output,
  file.path(results_dir, "statistics.csv"),
  row.names = FALSE,
  quote = TRUE
)

adjusted_coefficient_output <- data.frame(
  term = rownames(adjusted_summary$coefficients),
  coefficient = adjusted_summary$coefficients[, "coef"],
  hazard_ratio = adjusted_summary$conf.int[, "exp(coef)"],
  ci_low = adjusted_summary$conf.int[, "lower .95"],
  ci_high = adjusted_summary$conf.int[, "upper .95"],
  wald_p = adjusted_summary$coefficients[, "Pr(>|z|)"],
  vif = unname(vif_values[rownames(adjusted_summary$coefficients)]),
  stringsAsFactors = FALSE,
  row.names = NULL
)
write.csv(
  adjusted_coefficient_output,
  file.path(results_dir, "adjusted_coefficients.csv"),
  row.names = FALSE,
  quote = TRUE
)

ph_output <- rbind(
  data.frame(
    model = "primary",
    term = rownames(primary_ph_table),
    chisq = primary_ph_table[, "chisq"],
    df = primary_ph_table[, "df"],
    p_value = primary_ph_table[, "p"],
    row.names = NULL
  ),
  data.frame(
    model = "adjusted_sensitivity",
    term = rownames(adjusted_ph_table),
    chisq = adjusted_ph_table[, "chisq"],
    df = adjusted_ph_table[, "df"],
    p_value = adjusted_ph_table[, "p"],
    row.names = NULL
  )
)
write.csv(
  ph_output,
  file.path(results_dir, "proportional_hazards_diagnostics.csv"),
  row.names = FALSE,
  quote = TRUE
)

km_summary_object <- summary(km_fit)
km_table <- as.data.frame(km_summary_object$table)
km_summary_output <- data.frame(
  group = sub("^tp53_status=", "", rownames(km_table)),
  n = km_table$records,
  events = km_table$events,
  median_months = km_table$median,
  median_ci_low_months = km_table$`0.95LCL`,
  median_ci_high_months = km_table$`0.95UCL`,
  stringsAsFactors = FALSE,
  row.names = NULL
)
write.csv(
  km_summary_output,
  file.path(results_dir, "km_summary.csv"),
  row.names = FALSE,
  quote = TRUE,
  na = ""
)

curve_summary <- summary(km_fit, censored = TRUE)
curve_output <- data.frame(
  group = sub("^tp53_status=", "", curve_summary$strata),
  time_months = curve_summary$time,
  survival_probability = curve_summary$surv,
  ci_low = curve_summary$lower,
  ci_high = curve_summary$upper,
  n_risk = curve_summary$n.risk,
  n_event = curve_summary$n.event,
  n_censor = curve_summary$n.censor,
  stringsAsFactors = FALSE
)
group_counts <- table(data$tp53_status)
time_zero <- data.frame(
  group = names(group_counts),
  time_months = 0,
  survival_probability = 1,
  ci_low = 1,
  ci_high = 1,
  n_risk = as.integer(group_counts),
  n_event = 0,
  n_censor = 0,
  stringsAsFactors = FALSE
)
curve_output <- rbind(time_zero, curve_output)
curve_output <- curve_output[order(curve_output$group, curve_output$time_months), ]
write.csv(
  curve_output,
  file.path(results_dir, "km_curve_data.csv"),
  row.names = FALSE,
  quote = TRUE
)

maximum_time <- max(data$pfs_months)
risk_times <- pretty(c(0, maximum_time), n = 6)
risk_times <- risk_times[risk_times >= 0 & risk_times <= maximum_time]
if (!0 %in% risk_times) {
  risk_times <- sort(c(0, risk_times))
}
risk_summary <- summary(km_fit, times = risk_times, extend = TRUE)
risk_output <- data.frame(
  group = sub("^tp53_status=", "", risk_summary$strata),
  time_months = risk_summary$time,
  n_risk = risk_summary$n.risk,
  stringsAsFactors = FALSE
)
write.csv(
  risk_output,
  file.path(results_dir, "risk_table.csv"),
  row.names = FALSE,
  quote = TRUE
)

writeLines(
  capture.output(sessionInfo()),
  file.path(results_dir, "session_info.txt"),
  useBytes = TRUE
)

cat(sprintf(
  paste0(
    "n=%d; events=%d; TP53-mutant n=%d events=%d; ",
    "univariable HR=%.10f; 95%% CI=%.10f-%.10f; Wald P=%.16g; ",
    "log-rank P=%.16g; PH P=%.16g; adjusted HR=%.10f; adjusted P=%.16g\n"
  ),
  statistics_output$n_total,
  statistics_output$events_total,
  statistics_output$n_tp53_mutant,
  statistics_output$events_tp53_mutant,
  statistics_output$primary_hazard_ratio,
  statistics_output$primary_ci_low,
  statistics_output$primary_ci_high,
  statistics_output$primary_wald_p,
  statistics_output$log_rank_p,
  statistics_output$primary_ph_global_p,
  statistics_output$adjusted_tp53_hazard_ratio,
  statistics_output$adjusted_tp53_wald_p
))
