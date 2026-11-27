#!/usr/bin/env Rscript

set.seed(42)
options(digits = 17)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: analyze.R <sample_status.csv> <results_dir>")
}

input_path <- normalizePath(args[[1]], mustWork = TRUE)
results_dir <- args[[2]]
dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)

data <- read.csv(
  input_path,
  stringsAsFactors = FALSE,
  check.names = FALSE,
  na.strings = character()
)

required_columns <- c(
  "sample_id",
  "patient_id",
  "sample_type",
  "spop_mutant",
  "spop_mutation_record_count",
  "erg_sv_positive",
  "erg_sv_record_count",
  "erg_partner_symbols"
)
missing_columns <- setdiff(required_columns, names(data))
if (length(missing_columns) > 0) {
  stop(paste("Missing input columns:", paste(missing_columns, collapse = ", ")))
}
if (nrow(data) < 1) {
  stop("Input matrix is empty")
}
if (anyDuplicated(data$sample_id) > 0) {
  stop("Input contains duplicate sample IDs")
}
if (anyDuplicated(data$patient_id) > 0) {
  stop("Workflow requires one sample per patient")
}
if (any(is.na(data[, required_columns[1:7]]))) {
  stop("Required analysis fields contain missing values")
}
if (!all(data$sample_type == "Primary Solid Tumor")) {
  stop("Workflow accepts only Primary Solid Tumor samples")
}
if (!all(data$spop_mutant %in% c(0, 1))) {
  stop("spop_mutant must be binary")
}
if (!all(data$erg_sv_positive %in% c(0, 1))) {
  stop("erg_sv_positive must be binary")
}

n_total <- nrow(data)
n_both <- sum(data$spop_mutant == 1 & data$erg_sv_positive == 1)
n_spop_only <- sum(data$spop_mutant == 1 & data$erg_sv_positive == 0)
n_erg_only <- sum(data$spop_mutant == 0 & data$erg_sv_positive == 1)
n_neither <- sum(data$spop_mutant == 0 & data$erg_sv_positive == 0)

contingency_matrix <- matrix(
  c(n_both, n_spop_only, n_erg_only, n_neither),
  nrow = 2,
  byrow = TRUE,
  dimnames = list(
    SPOP = c("Mutant", "Wild type"),
    ERG_SV = c("Positive", "Negative")
  )
)

expected <- suppressWarnings(chisq.test(contingency_matrix, correct = FALSE)$expected)
fisher_result <- fisher.test(
  contingency_matrix,
  alternative = "two.sided",
  conf.int = TRUE
)

odds_ratio <- unname(fisher_result$estimate)
odds_ratio_ci_low <- unname(fisher_result$conf.int[[1]])
odds_ratio_ci_high <- unname(fisher_result$conf.int[[2]])
p_value <- fisher_result$p.value

wilson_interval <- function(successes, total, confidence = 0.95) {
  if (total <= 0) {
    stop("Wilson interval requires a positive denominator")
  }
  z <- qnorm(1 - (1 - confidence) / 2)
  proportion <- successes / total
  denominator <- 1 + z^2 / total
  center <- (proportion + z^2 / (2 * total)) / denominator
  half_width <- (
    z * sqrt(proportion * (1 - proportion) / total + z^2 / (4 * total^2))
  ) / denominator
  c(max(0, center - half_width), min(1, center + half_width))
}

n_spop_mutant <- n_both + n_spop_only
n_spop_wild_type <- n_erg_only + n_neither
n_erg_sv_positive <- n_both + n_erg_only
mutant_ci <- wilson_interval(n_both, n_spop_mutant)
wild_type_ci <- wilson_interval(n_erg_only, n_spop_wild_type)

contingency_output <- data.frame(
  spop_status = c("Mutant", "Mutant", "Wild type", "Wild type"),
  erg_sv_status = c("Positive", "Negative", "Positive", "Negative"),
  count = c(n_both, n_spop_only, n_erg_only, n_neither),
  stringsAsFactors = FALSE
)
write.csv(
  contingency_output,
  file.path(results_dir, "contingency_table.csv"),
  row.names = FALSE,
  quote = TRUE
)

statistics_output <- data.frame(
  n_total = n_total,
  n_spop_mutant = n_spop_mutant,
  n_spop_wild_type = n_spop_wild_type,
  n_erg_sv_positive = n_erg_sv_positive,
  n_both = n_both,
  n_spop_only = n_spop_only,
  n_erg_only = n_erg_only,
  n_neither = n_neither,
  erg_sv_prevalence_in_spop_mutant = n_both / n_spop_mutant,
  erg_sv_prevalence_in_spop_wild_type = n_erg_only / n_spop_wild_type,
  odds_ratio = odds_ratio,
  odds_ratio_ci_low = odds_ratio_ci_low,
  odds_ratio_ci_high = odds_ratio_ci_high,
  p_value = p_value,
  minimum_expected_count = min(expected),
  test = "Fisher's exact test (two-sided)",
  multiple_testing = "None; one prespecified primary hypothesis",
  analysis_unit = "One primary tumor sample per unique patient",
  seed = 42,
  stringsAsFactors = FALSE
)
write.csv(
  statistics_output,
  file.path(results_dir, "statistics.csv"),
  row.names = FALSE,
  quote = TRUE
)

plot_output <- data.frame(
  spop_status = c("SPOP mutant", "SPOP wild type"),
  erg_sv_positive = c(n_both, n_erg_only),
  n = c(n_spop_mutant, n_spop_wild_type),
  percentage = 100 * c(n_both / n_spop_mutant, n_erg_only / n_spop_wild_type),
  ci_low_percentage = 100 * c(mutant_ci[[1]], wild_type_ci[[1]]),
  ci_high_percentage = 100 * c(mutant_ci[[2]], wild_type_ci[[2]]),
  stringsAsFactors = FALSE
)
write.csv(
  plot_output,
  file.path(results_dir, "plot_data.csv"),
  row.names = FALSE,
  quote = TRUE
)

writeLines(
  capture.output(sessionInfo()),
  file.path(results_dir, "session_info.txt"),
  useBytes = TRUE
)

cat("Observed 2x2 table:\n")
print(contingency_matrix)
cat("Expected counts:\n")
print(expected)
cat(
  sprintf(
    paste0(
      "n=%d; SPOP-mutant=%d; ERG-SV-positive=%d; overlap=%d; ",
      "OR=%.10f; 95%% CI=%.10f-%.10f; P=%.16g\n"
    ),
    n_total,
    n_spop_mutant,
    n_erg_sv_positive,
    n_both,
    odds_ratio,
    odds_ratio_ci_low,
    odds_ratio_ci_high,
    p_value
  )
)
