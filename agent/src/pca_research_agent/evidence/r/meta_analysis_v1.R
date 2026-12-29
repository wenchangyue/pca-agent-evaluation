args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop("Expected input, models, leave-one-out, and metadata paths")
}
if (!requireNamespace("metafor", quietly = TRUE)) {
  stop("R package 'metafor' is required")
}
options(digits = 17)

input_path <- args[[1]]
models_path <- args[[2]]
loo_path <- args[[3]]
metadata_path <- args[[4]]

dat <- read.delim(
  input_path,
  stringsAsFactors = FALSE,
  check.names = FALSE
)
if (nrow(dat) < 2 || any(!is.finite(dat$yi)) || any(!is.finite(dat$sei)) ||
    any(dat$sei <= 0)) {
  stop("Meta-analysis input is invalid")
}

common <- metafor::rma.uni(
  yi = dat$yi,
  sei = dat$sei,
  method = "FE",
  level = 95
)
random <- metafor::rma.uni(
  yi = dat$yi,
  sei = dat$sei,
  method = "REML",
  test = "knha",
  level = 95
)

model_row <- function(name, fit) {
  data.frame(
    model = name,
    k = as.integer(fit$k),
    estimate = as.numeric(fit$b[1]),
    standard_error = as.numeric(fit$se[1]),
    lower_ci = as.numeric(fit$ci.lb),
    upper_ci = as.numeric(fit$ci.ub),
    p_value = as.numeric(fit$pval),
    q = as.numeric(fit$QE),
    q_df = as.integer(fit$k - 1),
    q_p_value = as.numeric(fit$QEp),
    i_squared = as.numeric(fit$I2),
    tau_squared = as.numeric(fit$tau2),
    stringsAsFactors = FALSE
  )
}

models <- rbind(
  model_row("COMMON_EFFECT_INVERSE_VARIANCE", common),
  model_row("RANDOM_EFFECTS_REML_KNHA", random)
)
write.table(
  models,
  file = models_path,
  sep = "\t",
  row.names = FALSE,
  col.names = TRUE,
  quote = FALSE,
  na = ""
)

loo <- data.frame(
  omitted_pmid = character(),
  estimate = numeric(),
  lower_ci = numeric(),
  upper_ci = numeric(),
  stringsAsFactors = FALSE
)
if (nrow(dat) >= 3) {
  rows <- lapply(seq_len(nrow(dat)), function(index) {
    fit <- metafor::rma.uni(
      yi = dat$yi[-index],
      sei = dat$sei[-index],
      method = "REML",
      test = "knha",
      level = 95
    )
    data.frame(
      omitted_pmid = as.character(dat$pmid[index]),
      estimate = as.numeric(fit$b[1]),
      lower_ci = as.numeric(fit$ci.lb),
      upper_ci = as.numeric(fit$ci.ub),
      stringsAsFactors = FALSE
    )
  })
  loo <- do.call(rbind, rows)
}
write.table(
  loo,
  file = loo_path,
  sep = "\t",
  row.names = FALSE,
  col.names = TRUE,
  quote = FALSE,
  na = ""
)

prediction_lower <- NA_real_
prediction_upper <- NA_real_
if (nrow(dat) >= 5) {
  prediction <- predict(random, level = 95)
  prediction_lower <- as.numeric(prediction$pi.lb)
  prediction_upper <- as.numeric(prediction$pi.ub)
}
metadata <- data.frame(
  key = c(
    "metafor_version",
    "r_version",
    "prediction_lower",
    "prediction_upper"
  ),
  value = c(
    as.character(utils::packageVersion("metafor")),
    R.version.string,
    as.character(prediction_lower),
    as.character(prediction_upper)
  ),
  stringsAsFactors = FALSE
)
write.table(
  metadata,
  file = metadata_path,
  sep = "\t",
  row.names = FALSE,
  col.names = TRUE,
  quote = FALSE,
  na = ""
)
