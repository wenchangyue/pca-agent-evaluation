#!/usr/bin/env Rscript

set.seed(42)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("Usage: plot.R <plot_data.csv> <statistics.csv> <figure_dir>")
}

if (!requireNamespace("ggplot2", quietly = TRUE)) {
  stop("ggplot2 is required for this registered workflow")
}

plot_data_path <- normalizePath(args[[1]], mustWork = TRUE)
statistics_path <- normalizePath(args[[2]], mustWork = TRUE)
figure_dir <- args[[3]]
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

plot_data <- read.csv(plot_data_path, stringsAsFactors = FALSE, check.names = FALSE)
statistics <- read.csv(statistics_path, stringsAsFactors = FALSE, check.names = FALSE)
if (nrow(plot_data) != 2 || nrow(statistics) != 1) {
  stop("Plot inputs do not match the registered two-group figure contract")
}

format_pvalue <- function(p_value) {
  if (p_value < 0.0001) {
    return("P < 0.0001")
  }
  if (p_value < 0.001) {
    return("P < 0.001")
  }
  if (p_value < 0.01) {
    return(sprintf("P = %.4f", p_value))
  }
  return(sprintf("P = %.3f", p_value))
}

plot_data$spop_status <- factor(
  plot_data$spop_status,
  levels = c("SPOP mutant", "SPOP wild type")
)
plot_data$group_label <- sprintf(
  "%s\n(n = %d)",
  plot_data$spop_status,
  plot_data$n
)
plot_data$group_label <- factor(
  plot_data$group_label,
  levels = plot_data$group_label
)

p_label <- format_pvalue(statistics$p_value[[1]])
effect_label <- sprintf(
  "OR = %.3f (95%% CI %.4f–%.3f)",
  statistics$odds_ratio[[1]],
  statistics$odds_ratio_ci_low[[1]],
  statistics$odds_ratio_ci_high[[1]]
)
subtitle_label <- sprintf(
  "TCGA-PRAD primary tumors (n = %d); two-sided Fisher exact %s",
  statistics$n_total[[1]],
  p_label
)

palette <- c(
  "SPOP mutant" = "#C1121F",
  "SPOP wild type" = "#1F7A78"
)
pt_per_mm <- 72.27 / 25.4

ggplot2::theme_set(
  ggplot2::theme_classic(base_size = 7, base_family = "Arial")
)

figure <- ggplot2::ggplot(
  plot_data,
  ggplot2::aes(
    x = group_label,
    y = percentage,
    fill = spop_status
  )
) +
  ggplot2::geom_col(width = 0.62, color = "black", linewidth = 0.35) +
  ggplot2::geom_errorbar(
    ggplot2::aes(
      ymin = ci_low_percentage,
      ymax = ci_high_percentage
    ),
    width = 0.16,
    linewidth = 0.4
  ) +
  ggplot2::geom_text(
    ggplot2::aes(
      y = ci_high_percentage + 4,
      label = sprintf("%.1f%%", percentage)
    ),
    size = 7 / pt_per_mm,
    family = "Arial"
  ) +
  ggplot2::annotate(
    "text",
    x = 1.5,
    y = 79,
    label = effect_label,
    size = 6 / pt_per_mm,
    family = "Arial"
  ) +
  ggplot2::scale_fill_manual(values = palette, guide = "none") +
  ggplot2::scale_y_continuous(
    limits = c(0, 100),
    breaks = seq(0, 100, 20),
    expand = ggplot2::expansion(mult = c(0, 0))
  ) +
  ggplot2::labs(
    title = "ERG structural variants are depleted in SPOP-mutant tumors",
    subtitle = subtitle_label,
    x = NULL,
    y = "ERG structural variant-positive tumors (%)"
  ) +
  ggplot2::theme(
    plot.title = ggplot2::element_text(
      size = 7,
      face = "bold",
      hjust = 0,
      margin = ggplot2::margin(b = 1.2)
    ),
    plot.subtitle = ggplot2::element_text(
      size = 6,
      hjust = 0,
      margin = ggplot2::margin(b = 3)
    ),
    axis.title.y = ggplot2::element_text(size = 7, margin = ggplot2::margin(r = 3)),
    axis.text.x = ggplot2::element_text(size = 6, color = "black", lineheight = 0.95),
    axis.text.y = ggplot2::element_text(size = 6, color = "black"),
    axis.line = ggplot2::element_line(linewidth = 0.45, color = "black"),
    axis.ticks = ggplot2::element_line(linewidth = 0.35, color = "black"),
    plot.margin = ggplot2::margin(t = 2, r = 2, b = 2, l = 2, unit = "mm")
  )

pdf_path <- file.path(figure_dir, "figure_1_spop_erg.pdf")
png_path <- file.path(figure_dir, "figure_1_spop_erg.png")

grDevices::cairo_pdf(
  filename = pdf_path,
  width = 91.5 / 25.4,
  height = 60 / 25.4,
  family = "Arial",
  onefile = TRUE
)
print(figure)
grDevices::dev.off()

grDevices::png(
  filename = png_path,
  width = 91.5,
  height = 60,
  units = "mm",
  res = 300,
  type = "cairo",
  family = "Arial",
  bg = "white"
)
print(figure)
grDevices::dev.off()

legend_lines <- c(
  sprintf(
    "Figure 1. SPOP mutation and ERG structural variation are negatively associated in primary prostate cancer (n = %d).",
    statistics$n_total[[1]]
  ),
  sprintf(
    paste0(
      "The percentage of tumors with at least one ERG-involving structural variant is shown ",
      "for SPOP-mutant (n = %d) and SPOP-wild-type (n = %d) tumors. Error bars are ",
      "95%% Wilson confidence intervals. The association was tested using a two-sided ",
      "Fisher exact test (%s); OR = %.3f (95%% CI %.4f–%.3f). One prespecified primary ",
      "hypothesis was tested, so no multiple-testing correction was applied."
    ),
    statistics$n_spop_mutant[[1]],
    statistics$n_spop_wild_type[[1]],
    p_label,
    statistics$odds_ratio[[1]],
    statistics$odds_ratio_ci_low[[1]],
    statistics$odds_ratio_ci_high[[1]]
  ),
  "",
  "Abbreviations glossary",
  "CI — confidence interval. It gives the range of effect sizes compatible with the data under the stated method.",
  "ERG — ETS-related gene. Here, ERG-positive means that cBioPortal recorded a structural variant involving ERG.",
  "OR — odds ratio. Values below 1 mean ERG structural variants were less common among SPOP-mutant tumors.",
  "SPOP — speckle-type POZ protein. Here, SPOP-mutant means at least one prespecified protein-altering somatic mutation.",
  "TCGA-PRAD — The Cancer Genome Atlas prostate adenocarcinoma cohort.",
  "",
  "Value-direction cheatsheet",
  "Higher bars mean a larger fraction of tumors had an ERG-involving structural variant.",
  "Red represents SPOP-mutant tumors; teal represents SPOP-wild-type tumors.",
  "An odds ratio below 1 indicates a negative association, not a proven causal interaction."
)
writeLines(
  legend_lines,
  file.path(figure_dir, "figure_1_legend.md"),
  useBytes = TRUE
)

cat(sprintf("Saved %s\n", pdf_path))
cat(sprintf("Saved %s\n", png_path))
cat("Figure footprint: 3 x 2 layout units = 91.5 x 60 mm\n")
