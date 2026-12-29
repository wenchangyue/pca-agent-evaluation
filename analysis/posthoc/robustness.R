# Post hoc: small-sample checks and three access rules. Seed 42. Study = source study (tasks 2k-1, 2k).
suppressPackageStartupMessages(library(jsonlite))
set.seed(42)
HERE <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])  # run with Rscript
HERE <- dirname(normalizePath(gsub("~+~", " ", HERE, fixed = TRUE)))
study_of <- function(task) (as.integer(sub(".*-T", "", task)) + 1) %/% 2
host_of <- function(run) ifelse(grepl("sonnet", run), "Claude Sonnet 5.5", "GPT-5.6 luna")
boot_ci <- function(x, B = 10000) quantile(replicate(B, mean(sample(x, replace = TRUE))), c(0.0125, 0.9875))
signflip_p <- function(x) { s <- as.matrix(expand.grid(rep(list(c(-1, 1)), length(x))))
  mean(abs(s %*% x / length(x)) >= abs(mean(x)) - 1e-12) }
study_diffs <- function(df, col) {
  df$host <- host_of(df$run); df$study <- study_of(df$task)
  m <- aggregate(df[[col]], list(host = df$host, task = df$task, arm = df$arm, study = df$study), mean)
  w <- reshape(m, idvar = c("host", "task", "study"), timevar = "arm", direction = "wide")
  w$d <- w$x.B - w$x.A
  aggregate(d ~ host + study, w, mean)
}
summ <- function(sd) lapply(split(sd, sd$host), function(z) { x <- z$d[order(z$study)]
  tt <- t.test(x, conf.level = 0.975)
  list(est = mean(x), boot_lo = boot_ci(x)[[1]], boot_hi = boot_ci(x)[[2]],
       t_lo = tt$conf.int[1], t_hi = tt$conf.int[2], signflip_p = signflip_p(x), study_diffs = x) })
out <- list()
# Test 2: three scoring rules
r2 <- fromJSON(file.path(HERE, "uniform_access_rows.json"))
for (mode in c("official", "cap_all", "cap_none")) out[[paste0("test2_", mode)]] <- summ(study_diffs(r2, mode))
# Test 1: official per-run scores (as used for the paper figures)
r1 <- read.csv(file.path(HERE, "../figures/figS_source_per_run.csv"))
r1 <- r1[r1$test == "S-27" & r1$host %in% c("Claude Sonnet 5.5", "GPT-5.6 luna") & r1$arm %in% c("A", "B"), ]
r1$run <- ifelse(r1$host == "Claude Sonnet 5.5", paste0("s", r1$rep, "_sonnet"), paste0("l", r1$rep, "_luna"))
out$test1_official <- summ(study_diffs(r1, "score"))
str(out, digits.d = 4)
write_json(out, file.path(HERE, "robustness_results.json"), auto_unbox = TRUE, digits = 4)
