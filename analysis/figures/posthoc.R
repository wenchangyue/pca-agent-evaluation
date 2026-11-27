# Post hoc (labelled): pooled two-test estimate and minimum detectable difference. Seed 42.
suppressPackageStartupMessages(library(jsonlite))
set.seed(42)
d <- read.csv("fig2_source_per_paper.csv")
out <- list()
for (h in unique(d$host)) {
  x1 <- d$diff[d$host == h & d$round == "S-27"]; x2 <- d$diff[d$host == h & d$round == "S-28"]
  est <- (mean(x1) + mean(x2)) / 2
  bs <- replicate(10000, (mean(sample(x1, replace = TRUE)) + mean(sample(x2, replace = TRUE))) / 2)
  ci <- quantile(bs, c(0.0125, 0.9875))
  sd2 <- sd(x2); z <- qnorm(1 - 0.025 / 2) + qnorm(0.8)
  n10 <- ceiling((z * sd2 / 10)^2); mdd7 <- z * sd2 / sqrt(7)
  loo <- sapply(seq_along(x2), function(i) mean(x2[-i]))
  out[[h]] <- list(pooled = est, lo = ci[[1]], hi = ci[[2]], sd_test2 = sd2, n_papers_for_10 = n10, mdd_7 = mdd7,
                   loo_test2_min = min(loo), loo_test2_max = max(loo), sd_test1 = sd(x1))
}
print(out); write_json(out, "posthoc_results.json", auto_unbox = TRUE, digits = 4)
