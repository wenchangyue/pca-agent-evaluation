#!/usr/bin/env Rscript

set.seed(42)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop(
    paste(
      "Usage: plot.R <km_curve_data.csv> <risk_table.csv>",
      "<statistics.csv> <figure_dir>"
    )
  )
}
if (!requireNamespace("ggplot2", quietly = TRUE)) {
  stop("ggplot2 is required for this registered workflow")
}

curve_path <- normalizePath(args[[1]], mustWork = TRUE)
risk_path <- normalizePath(args[[2]], mustWork = TRUE)
statistics_path <- normalizePath(args[[3]], mustWork = TRUE)
figure_dir <- args[[4]]
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

curve <- read.csv(curve_path, stringsAsFactors = FALSE, check.names = FALSE)
risk <- read.csv(risk_path, stringsAsFactors = FALSE, check.names = FALSE)
statistics <- read.csv(statistics_path, stringsAsFactors = FALSE, check.names = FALSE)
if (nrow(curve) < 2 || nrow(risk) < 2 || nrow(statistics) != 1) {
  stop("Plot inputs do not match the registered survival-figure contract")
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

groups <- c("TP53 wild type", "TP53 mutant")
curve$group <- factor(curve$group, levels = groups)
risk$group <- factor(risk$group, levels = groups)
group_labels <- c(
  "TP53 wild type" = sprintf(
    "TP53 wild type (n = %d)",
    statistics$n_tp53_wild_type[[1]]
  ),
  "TP53 mutant" = sprintf(
    "TP53 mutant (n = %d)",
    statistics$n_tp53_mutant[[1]]
  )
)
palette <- c("TP53 wild type" = "#1F7A78", "TP53 mutant" = "#C1121F")
line_types <- c("TP53 wild type" = "solid", "TP53 mutant" = "22")

hr_label <- sprintf(
  "Univariable Cox HR = %.2f (95%% CI %.2f–%.2f); Wald %s",
  statistics$primary_hazard_ratio[[1]],
  statistics$primary_ci_low[[1]],
  statistics$primary_ci_high[[1]],
  format_pvalue(statistics$primary_wald_p[[1]])
)
log_rank_label <- sprintf(
  "Two-sided log-rank %s",
  format_pvalue(statistics$log_rank_p[[1]])
)

risk$plot_y <- ifelse(risk$group == "TP53 wild type", -0.18, -0.29)
maximum_time <- max(curve$time_months)
censor_rows <- curve[curve$n_censor > 0, ]
pt_per_mm <- 72.27 / 25.4

ggplot2::theme_set(
  ggplot2::theme_classic(base_size = 7, base_family = "Arial")
)
figure <- ggplot2::ggplot(
  curve,
  ggplot2::aes(
    x = time_months,
    y = survival_probability,
    color = group,
    linetype = group
  )
) +
  ggplot2::geom_step(linewidth = 0.7, direction = "hv") +
  ggplot2::geom_point(
    data = censor_rows,
    shape = 3,
    size = 1.2,
    stroke = 0.45
  ) +
  ggplot2::geom_text(
    data = risk,
    ggplot2::aes(x = time_months, y = plot_y, label = n_risk, color = group),
    inherit.aes = FALSE,
    size = 6 / pt_per_mm,
    family = "Arial",
    show.legend = FALSE
  ) +
  ggplot2::annotate(
    "text",
    x = 0,
    y = -0.08,
    label = "No. at risk",
    hjust = 0,
    size = 6 / pt_per_mm,
    family = "Arial",
    fontface = "bold"
  ) +
  ggplot2::annotate(
    "text",
    x = 0,
    y = -0.18,
    label = "Wild type",
    hjust = 1.85,
    size = 6 / pt_per_mm,
    family = "Arial",
    color = palette[["TP53 wild type"]]
  ) +
  ggplot2::annotate(
    "text",
    x = 0,
    y = -0.29,
    label = "Mutant",
    hjust = 1.85,
    size = 6 / pt_per_mm,
    family = "Arial",
    color = palette[["TP53 mutant"]]
  ) +
  ggplot2::scale_color_manual(
    values = palette,
    labels = group_labels,
    breaks = groups,
    name = NULL
  ) +
  ggplot2::scale_linetype_manual(
    values = line_types,
    labels = group_labels,
    breaks = groups,
    name = NULL
  ) +
  ggplot2::scale_x_continuous(
    limits = c(0, maximum_time),
    breaks = sort(unique(risk$time_months)),
    expand = ggplot2::expansion(mult = c(0, 0.01))
  ) +
  ggplot2::scale_y_continuous(
    limits = c(-0.34, 1),
    breaks = seq(0, 1, 0.2),
    labels = function(value) sprintf("%d", round(100 * value)),
    expand = ggplot2::expansion(mult = c(0, 0.01))
  ) +
  ggplot2::coord_cartesian(clip = "off") +
  ggplot2::labs(
    title = "Progression-free survival by TP53 mutation status",
    subtitle = paste(hr_label, log_rank_label, sep = "\n"),
    x = "Time recorded in PFS_MONTHS (months)",
    y = "Progression-free survival probability (%)"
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
      lineheight = 1.05,
      margin = ggplot2::margin(b = 2.5)
    ),
    axis.title = ggplot2::element_text(size = 7),
    axis.text = ggplot2::element_text(size = 6, color = "black"),
    axis.line = ggplot2::element_line(linewidth = 0.45, color = "black"),
    axis.ticks = ggplot2::element_line(linewidth = 0.35, color = "black"),
    legend.position = "top",
    legend.justification = "left",
    legend.text = ggplot2::element_text(size = 6),
    legend.key.width = grid::unit(8, "mm"),
    plot.margin = ggplot2::margin(t = 2, r = 2, b = 2, l = 20, unit = "mm")
  )

pdf_path <- file.path(figure_dir, "figure_1_tp53_pfs.pdf")
png_path <- file.path(figure_dir, "figure_1_tp53_pfs.png")
grDevices::cairo_pdf(
  filename = pdf_path,
  width = 122 / 25.4,
  height = 90 / 25.4,
  family = "Arial",
  onefile = TRUE
)
print(figure)
grDevices::dev.off()
grDevices::png(
  filename = png_path,
  width = 122,
  height = 90,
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
    paste0(
      "Figure 1. Progression-free survival by TP53 mutation status in primary ",
      "prostate cancer (n = %d)."
    ),
    statistics$n_total[[1]]
  ),
  sprintf(
    paste0(
      "Kaplan-Meier estimates compare patients with TP53-mutant primary tumors ",
      "(n = %d; %d progression events) and TP53-wild-type tumors (n = %d; ",
      "%d progression events). Tick marks denote censored observations; the table ",
      "shows patients at risk. The primary univariable Cox model gave HR = %.2f ",
      "(95%% CI %.2f–%.2f; two-sided Wald %s). The descriptive two-sided log-rank ",
      "test gave %s. HR values above 1 mean a higher progression hazard in the ",
      "TP53-mutant group. PFS uses cBioPortal PFS_MONTHS and PFS_STATUS as supplied ",
      "and is not relabeled as biochemical recurrence-free survival."
    ),
    statistics$n_tp53_mutant[[1]],
    statistics$events_tp53_mutant[[1]],
    statistics$n_tp53_wild_type[[1]],
    statistics$events_tp53_wild_type[[1]],
    statistics$primary_hazard_ratio[[1]],
    statistics$primary_ci_low[[1]],
    statistics$primary_ci_high[[1]],
    format_pvalue(statistics$primary_wald_p[[1]]),
    format_pvalue(statistics$log_rank_p[[1]])
  ),
  sprintf(
    paste0(
      "A complete-case sensitivity Cox model adjusted for diagnosis age, pathological ",
      "T2 versus T3/T4 stage, and ERG structural-variant status included n = %d ",
      "patients and %d events; TP53 HR = %.2f (95%% CI %.2f–%.2f; two-sided Wald %s)."
    ),
    statistics$adjusted_n[[1]],
    statistics$adjusted_events[[1]],
    statistics$adjusted_tp53_hazard_ratio[[1]],
    statistics$adjusted_tp53_ci_low[[1]],
    statistics$adjusted_tp53_ci_high[[1]],
    format_pvalue(statistics$adjusted_tp53_wald_p[[1]])
  ),
  "",
  "Abbreviations glossary",
  "CI — confidence interval. It gives the range of hazard-ratio values compatible with the fitted model.",
  "ERG — ETS-related gene. Here, ERG-positive means that cBioPortal recorded a structural variant involving ERG.",
  "HR — hazard ratio. Here, values above 1 mean a higher instantaneous progression hazard in the TP53-mutant group.",
  "PFS — progression-free survival. The analysis uses the cBioPortal PFS_MONTHS and PFS_STATUS fields as supplied.",
  "TCGA-PRAD — The Cancer Genome Atlas prostate adenocarcinoma cohort.",
  "TP53 — tumor protein p53. Here, TP53-mutant means at least one prespecified protein-altering somatic mutation.",
  "",
  "Value-direction cheatsheet",
  "A lower curve means a lower estimated probability of remaining progression free.",
  "Red represents TP53-mutant tumors; teal represents TP53-wild-type tumors.",
  "HR above 1 means higher progression hazard in the TP53-mutant group; it does not establish causality."
)
writeLines(
  legend_lines,
  file.path(figure_dir, "figure_1_legend.md"),
  useBytes = TRUE
)

cat(sprintf("Saved %s\n", pdf_path))
cat(sprintf("Saved %s\n", png_path))
cat("Figure footprint: 4 x 3 layout units = 122 x 90 mm\n")
