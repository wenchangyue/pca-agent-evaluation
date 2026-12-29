# Figures for the evaluation paper. Text width (TMLR) 165 mm; grid unit 27.5 x 27.5 mm; fonts 5-7 pt absolute; import scale 1.0.
suppressPackageStartupMessages({library(ggplot2); library(jsonlite); library(dplyr); library(patchwork)})
set.seed(42)
HERE <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])  # run with Rscript
HERE <- dirname(normalizePath(gsub("~+~", " ", HERE, fixed = TRUE)))
setwd(HERE)
# Result files: release layout (test1/, test2/ next to analysis/), else the development repository.
report <- function(f) { p <- c(file.path("../../test1/reports", f), file.path("../../test2/reports", f), file.path("../../../validation", f))
  p[file.exists(p)][1] }
U <- 27.5; FONT_L <- 8; FONT_M <- 7
theme_paper <- function() theme_classic(base_size = FONT_M, base_family = "Arial") + theme(
  axis.title = element_text(size = FONT_L, colour = "black"), axis.text = element_text(size = FONT_M, colour = "black"),
  axis.line = element_line(linewidth = 0.4, colour = "black"), axis.ticks = element_line(linewidth = 0.4, colour = "black"),
  strip.background = element_blank(), strip.text = element_text(size = FONT_L, face = "bold", colour = "black"),
  legend.text = element_text(size = FONT_M, colour = "black"), legend.title = element_text(size = FONT_M, colour = "black"),
  plot.title = element_text(size = FONT_L, face = "bold", colour = "black"), plot.margin = margin(2, 2, 2, 2, "mm"))
save_mm <- function(p, f, w_units, h_units) {
  ggsave(f, p, width = w_units * U, height = h_units * U, units = "mm", device = cairo_pdf)
  ggsave(sub("\\.pdf$", ".png", f), p, width = w_units * U, height = h_units * U, units = "mm", dpi = 300, device = ragg::agg_png)
}
HERO <- "#C1121F"; ANCHOR <- "#1F7A78"; GREY <- "#C9C9C9"

## Figure 2: per-study scores (A) and paired differences (B), two held-out tests -----------------------
read_round <- function(f, keymap, round) {
  d <- fromJSON(report(f))
  bind_rows(lapply(names(keymap), function(k) {
    h <- d[[k]]
    pp <- bind_rows(lapply(names(h$per_paper), function(p) data.frame(paper = p, A = h$per_paper[[p]]$A, B = h$per_paper[[p]]$B,
                                                                        diff = h$per_paper[[p]]$B_minus_A)))
    pp$host <- keymap[[k]]; pp$round <- round
    pp$est <- h$paper_block$diff; pp$lo <- h$paper_block$lo; pp$hi <- h$paper_block$hi
    pp$meanA <- h$mean_A; pp$meanB <- h$mean_B; pp
  }))
}
f2 <- bind_rows(
  read_round("S27_FINAL_2026-11-04.json", list(sonnet = "Claude Sonnet 5.5", luna = "GPT-5.6 luna"), "S-27"),
  read_round("S28_PRIMARY_2026-11-08.json", list(`claude-sonnet-5-5` = "Claude Sonnet 5.5", `gpt-5.6-luna` = "GPT-5.6 luna"), "S-28"))
smap <- read.csv("study_map.csv")
f2 <- merge(f2, smap, by.x = c("round", "paper"), by.y = c("test", "task_first"))
stopifnot(nrow(f2) == 28)
f2$test <- ifelse(f2$round == "S-27", "Held-out test 1", "Held-out test 2")
write.csv(f2, "fig2_source_per_paper.csv", row.names = FALSE)
lab_levels <- rev(smap$label)
f2$label <- factor(f2$label, levels = lab_levels)
long <- rbind(data.frame(f2[, c("test", "host", "label")], cond = "Host only", score = f2$A),
              data.frame(f2[, c("test", "host", "label")], cond = "With agent", score = f2$B))
p2a <- ggplot(f2, aes(y = label)) +
  geom_segment(aes(x = A, xend = B, yend = label), colour = "grey55", linewidth = 0.5) +
  geom_point(data = long, aes(x = score, colour = cond), size = 1.5) +
  facet_grid(test ~ host, scales = "free_y", space = "free_y") +
  scale_colour_manual(values = c(`Host only` = ANCHOR, `With agent` = HERO), name = NULL) +
  scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 20)) +
  labs(x = "Process score per study (0 to 100; mean of 2 tasks × 3 runs)", y = NULL,
       title = "A  Score per source study (n = 7 studies per test; 42 runs per host and condition)") +
  theme_paper() + theme(legend.position = "top", legend.margin = margin(0, 0, 0, 0), strip.text.y = element_text(angle = 0),
                        panel.grid.major.y = element_line(colour = "grey92", linewidth = 0.3))
f2$host <- factor(f2$host, levels = c("GPT-5.6 luna", "Claude Sonnet 5.5"))
est2 <- distinct(f2, test, host, est, lo, hi)
p2b <- ggplot(f2, aes(x = diff, y = host)) +
  geom_vline(xintercept = 0, linewidth = 0.3, colour = "grey50") +
  geom_point(colour = "grey45", size = 1.2, position = position_nudge(y = 0.18)) +
  geom_errorbar(data = est2, aes(xmin = lo, xmax = hi, x = NULL), width = 0.15, linewidth = 0.5, orientation = "y", colour = "black",
                position = position_nudge(y = -0.12)) +
  geom_point(data = est2, aes(x = est), shape = 18, size = 2.6, colour = "black", position = position_nudge(y = -0.12)) +
  facet_wrap(~test, nrow = 1) +
  scale_x_continuous(limits = c(-70, 50), breaks = seq(-60, 40, 20), labels = function(x) gsub("-", "−", x)) +
  labs(x = "Paired difference, with agent − host only (points); positive favours the agent", y = NULL,
       title = "B  Paired differences (grey = studies; diamond and bar = mean and 97.5% CI)") +
  theme_paper()
p2 <- p2a / p2b + plot_layout(heights = c(3.4, 1))
save_mm(p2, "fig2_paired_differences.pdf", 6, 5.75)

## Figure 3 (main): frontier hosts, all held-out estimates, and frontier hosts alone versus smaller hosts with the agent ------
if (file.exists("frontier_results.json")) {
  fr <- fromJSON("frontier_results.json", simplifyVector = TRUE)$official
  hosts <- c(opus56 = "Claude Opus 5.6", astra63 = "GPT-6.3 Astra")
  st <- bind_rows(lapply(names(hosts), function(h) bind_rows(lapply(names(fr[[h]]$per_study), function(k) data.frame(
    host = hosts[[h]], paper = k, A = fr[[h]]$per_study[[k]][1], B = fr[[h]]$per_study[[k]][2])))))
  st$label <- factor(smap$label[match(paste("S-28", st$paper), paste(smap$test, smap$task_first))], levels = lab_levels)
  st$host <- factor(st$host, levels = hosts)
  write.csv(st, "fig3_source_per_study.csv", row.names = FALSE)
  sl <- rbind(data.frame(st[, c("host", "label")], cond = "Host only", score = st$A), data.frame(st[, c("host", "label")], cond = "With agent", score = st$B))
  pa <- ggplot(st, aes(y = label)) + geom_segment(aes(x = A, xend = B, yend = label), colour = "grey55", linewidth = 0.5) +
    geom_point(data = sl, aes(x = score, colour = cond), size = 1.5, position = position_nudge(y = ifelse(sl$cond == "Host only", 0.17, -0.17))) + facet_wrap(~host, nrow = 1) +
    scale_colour_manual(values = c(`Host only` = ANCHOR, `With agent` = HERO), name = NULL) +
    scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 20)) +
    labs(x = "Process score per study (0 to 100; mean of 2 tasks × 3 runs)", y = NULL,
         title = "A  Frontier hosts, second task set (n = 7 studies; 42 runs per host and condition)") + theme_paper() +
    theme(legend.position = "top", legend.margin = margin(0, 0, 0, 0), panel.grid.major.y = element_line(colour = "grey92", linewidth = 0.3))
  e4 <- distinct(f2, test, host, est, lo, hi)
  fo <- rbind(data.frame(lab = paste0(e4$host, ", ", sub("Held-out t", "t", e4$test)), est = e4$est, lo = e4$lo, hi = e4$hi, ord = ifelse(e4$test == "Held-out test 1", 1, 2) + ifelse(e4$host == "GPT-5.6 luna", 2, 0)),
              data.frame(lab = paste0(hosts, ", test 3"), est = sapply(names(hosts), function(h) fr[[h]]$study_975[1]), lo = sapply(names(hosts), function(h) fr[[h]]$study_975[2]),
                         hi = sapply(names(hosts), function(h) fr[[h]]$study_975[3]), ord = 5:6))
  fo$lab <- factor(fo$lab, levels = rev(fo$lab[order(fo$ord)]))
  sg <- function(x) gsub("-", "\u2212", sprintf("%+.1f", x))
  fo$txt <- paste0(sg(fo$est), " (", sg(fo$lo), " to ", sg(fo$hi), ")")
  pb <- ggplot(fo, aes(x = est, y = lab)) + geom_vline(xintercept = 0, linewidth = 0.3, colour = "grey50") +
    geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.2, linewidth = 0.5, orientation = "y", colour = "black") + geom_point(shape = 18, size = 2.4, colour = "black") +
    geom_text(aes(x = 30, label = txt), hjust = 0, size = 6.5 / .pt, family = "Arial", colour = "black") +
    scale_x_continuous(limits = c(-35, 62), breaks = seq(-30, 30, 10), labels = function(x) gsub("-", "\u2212", x)) +
    labs(x = "With agent − host only (points)", y = NULL, title = "B  Effect of offering the agent (mean, 97.5% CI)") + theme_paper()
  md <- data.frame(vendor = rep(c("Claude", "GPT"), each = 4), group = rep(c("Smaller host", "Smaller host\n+ agent", "Frontier host", "Frontier host\n+ agent"), 2),
    score = c(e4m <- unique(f2$meanA[f2$round == "S-28" & f2$host == "Claude Sonnet 5.5"]), unique(f2$meanB[f2$round == "S-28" & f2$host == "Claude Sonnet 5.5"]), fr$opus56$mean_A, fr$opus56$mean_B,
              unique(f2$meanA[f2$round == "S-28" & f2$host == "GPT-5.6 luna"]), unique(f2$meanB[f2$round == "S-28" & f2$host == "GPT-5.6 luna"]), fr$astra63$mean_A, fr$astra63$mean_B))
  md$group <- factor(md$group, levels = unique(md$group)); md$vendor <- factor(md$vendor, labels = c("Claude: Sonnet 5.5, Opus 5.6", "GPT: 5.6 luna, 6.3 Astra"))
  md$cond <- ifelse(grepl("agent", md$group), "With agent", "Host only")
  pc <- ggplot(md, aes(x = group, y = score, fill = cond)) + geom_col(width = 0.7, colour = "black", linewidth = 0.3) +
    geom_text(aes(label = sprintf("%.1f", score)), vjust = -0.4, size = 6.5 / .pt, family = "Arial", colour = "black") + facet_wrap(~vendor, nrow = 1) +
    scale_fill_manual(values = c(`Host only` = ANCHOR, `With agent` = HERO), guide = "none") + scale_y_continuous(limits = c(0, 108), breaks = seq(0, 100, 20), expand = c(0, 0)) +
    labs(x = NULL, y = "Mean process score", title = "C  Second task set: model choice and agent (n = 42 runs per bar)") + theme_paper() + theme(axis.text.x = element_text(size = 6, colour = "black"))
  save_mm(pa / pb / free(pc, type = "label", side = "l") + plot_layout(heights = c(1.35, 1, 1.1)), "fig3_frontier.pdf", 6, 6)
}

## Figure 4 (main): Biomni and our agent, each against the same model alone -------------------------------
bm <- read.csv("fig_biomni_source.csv", check.names = FALSE)
bm <- bm[bm$contrast != "Our agent minus Biomni", ]
bm$row <- paste0(bm$round, "\n", bm$model); bm$row <- factor(bm$row, levels = rev(unique(bm$row)))
bm$contrast <- factor(bm$contrast, levels = c("Our agent", "Biomni"))
bm$lab <- gsub("-", "\u2212", sprintf("%+.1f (%+.1f to %+.1f)", bm$est, bm$lo, bm$hi)); bm$lab <- sub("+0.0)", "0.0)", bm$lab, fixed = TRUE)
pdb <- position_dodge(width = 0.62)
pB <- ggplot(bm, aes(x = est, y = row, colour = contrast)) + geom_vline(xintercept = 0, linewidth = 0.3, colour = "grey50") +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.25, linewidth = 0.5, orientation = "y", position = pdb) + geom_point(aes(shape = contrast), size = 1.9, position = pdb) +
  geom_text(aes(x = 104, label = lab, group = contrast), hjust = 0, size = 6.5 / .pt, family = "Arial", colour = "black", position = pdb) +
  scale_colour_manual(values = c(Biomni = "#8A5A00", `Our agent` = HERO), breaks = c("Biomni", "Our agent"), name = NULL) +
  scale_shape_manual(values = c(Biomni = 17, `Our agent` = 16), breaks = c("Biomni", "Our agent"), name = NULL) +
  scale_x_continuous(limits = c(-50, 165), breaks = seq(-50, 100, 25), labels = function(x) gsub("-", "\u2212", x)) +
  labs(x = "Specialised system minus the same model alone (points of 100; 95% CI)", y = NULL) + theme_paper() + theme(legend.position = "top", legend.margin = margin(0, 0, 0, 0))
save_mm(pB, "fig_biomni.pdf", 6, 3.7)

## Figure S2: every run, to show run-to-run variation --------------------------------------------------
pr <- read.csv("figS_source_per_run.csv")
pr$test <- c(`S-27` = "Held-out test 1", `S-28` = "Held-out test 2", `D-292` = "Held-out test 3 (tasks of test 2)")[pr$test]
pr$cond <- ifelse(pr$arm == "A", "Host only", "With agent")
tn <- as.integer(sub(".*-T", "", pr$task))
pr$study <- smap$label[match(paste(ifelse(pr$test == "Held-out test 1", "S-27", "S-28"),
                                   sub("T[0-9]+$", "", pr$task), (tn + 1) %/% 2),
                             paste(smap$test, sub("T[0-9]+$", "", smap$task_first), smap$study))]
pr$study <- sub(" \\(.*", "", pr$study)
pr$tlab <- paste0(pr$study, ifelse(tn %% 2 == 1, " R", " E"))
pr$tlab <- factor(pr$tlab, levels = unique(pr$tlab[order(pr$test, tn)]))
runs_plot <- function(d, title) ggplot(d, aes(x = tlab, y = score, colour = cond)) +
  geom_point(position = position_jitterdodge(jitter.width = 0.3, jitter.height = 0, dodge.width = 0.7, seed = 42), size = 0.9, alpha = 0.85) +
  facet_grid(host ~ test, scales = "free_x", space = "free_x") +
  scale_colour_manual(values = c(`Host only` = ANCHOR, `With agent` = HERO), name = NULL) +
  scale_y_continuous(limits = c(0, 100), breaks = seq(0, 100, 20)) +
  labs(x = "Task (R = reproduction, E = extension)", y = "Process score per run (0 to 100)",
       title = title) +
  theme_paper() + theme(legend.position = "top", axis.text.x = element_text(angle = 60, hjust = 1, size = 6.5),
                        panel.grid.major.y = element_line(colour = "grey92", linewidth = 0.3), strip.text.y = element_text(angle = 0))
is3 <- grepl("test 3", pr$test)
save_mm(runs_plot(pr[!is3, ], "A  Tests 1 and 2: each run of each task (n = 336 runs)") / runs_plot(pr[is3, ], "B  Test 3, frontier hosts: each run of each task (n = 168 runs)"), "figS_runs.pdf", 6, 7.6)

## Figure 3: every process-scored comparison on the 0-100 scale -------------------------------------------
f3 <- read.csv("fig3_process_rounds.csv", check.names = FALSE)
f3$cond <- ifelse(f3$task_exposure == "held-out", "Held-out tasks; isolated host environment",
                  ifelse(f3$task_exposure == "practised", "Previously run tasks; personal skill files readable", "First agent comparison on this set; personal skill files readable"))
f3$cond <- factor(f3$cond, levels = c("Previously run tasks; personal skill files readable", "First agent comparison on this set; personal skill files readable", "Held-out tasks; isolated host environment"))
rn <- c(`S-26 confirmation` = "Development set", `S-26 final` = "Repeat test", `S-27` = "Held-out test 1", `S-28` = "Held-out test 2", `D-292` = "Held-out test 3")
f3$row <- factor(paste0(rn[f3$round], ", ", f3$host), levels = rev(unique(paste0(rn[f3$round], ", ", f3$host))))
f3$lab <- gsub("-", "\u2212", sprintf("%+.1f (%+.1f to %+.1f); %s%%, by %s; %s", f3$diff, f3$lo, f3$hi, f3$ci_level, sub("paper", "study", f3$ci_unit), ifelse(f3$runs_per_cell == 3, "3 runs", "1 run")))
p3 <- ggplot(f3, aes(y = row, x = diff, colour = cond)) +
  geom_vline(xintercept = 0, linewidth = 0.3, colour = "grey50") +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.25, linewidth = 0.5, orientation = "y") +
  geom_point(aes(shape = grepl("pre-registered", status)), size = 1.8) +
  geom_text(aes(x = 34, label = lab), hjust = 0, size = 6.5 / .pt, family = "Arial", colour = "black") +
  scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 1), labels = c(`TRUE` = "Pre-registered primary", `FALSE` = "Exploratory"), name = NULL) +
  scale_colour_manual(values = c("Previously run tasks; personal skill files readable" = HERO, "First agent comparison on this set; personal skill files readable" = "#E69F00",
                                 "Held-out tasks; isolated host environment" = ANCHOR), name = NULL) +
  scale_x_continuous(limits = c(-40, 118), breaks = seq(-40, 40, 20), labels = function(x) gsub("-", "\u2212", x)) +
  labs(x = "Paired difference in process score (points), with agent − host only; positive favours the agent", y = NULL) +
  guides(colour = guide_legend(ncol = 1, order = 1), shape = guide_legend(ncol = 1, order = 2)) +
  theme_paper() + theme(legend.position = "bottom", legend.box = "horizontal", legend.key.height = unit(3, "mm"), legend.spacing.y = unit(0, "mm"), legend.margin = margin(0, 0, 0, 0), axis.text.y = element_text(size = FONT_M, colour = "black"))
save_mm(p3, "fig3_all_process_rounds.pdf", 6, 3.5)

## Figure 1: design schematic + timeline -------------------------------------------------------------------
# Panels drawn in mm coordinates so box text (absolute pt) fits: A = 82.5 x 68.75 mm, B = 82.5 x 68.75 mm, C = 165 x 41.25 mm.
box <- function(x, y, w, h, label, fill = "white", size = 6, face = "plain", hjust = 0.5) list(
  annotate("rect", xmin = x - w / 2, xmax = x + w / 2, ymin = y - h / 2, ymax = y + h / 2, fill = fill, colour = "black", linewidth = 0.35),
  annotate("text", x = if (hjust == 0) x - w / 2 + 1.5 else x, y = y, label = label, hjust = hjust, size = size / .pt,
           family = "Arial", fontface = face, lineheight = 0.95, colour = "black"))
arrow_ <- function(x1, y1, x2, y2) annotate("segment", x = x1, y = y1, xend = x2, yend = y2, linewidth = 0.35,
                                            arrow = arrow(length = unit(1.2, "mm"), type = "closed"), colour = "black")
canvas <- function(w, h, title) ggplot() + coord_fixed(xlim = c(0, w), ylim = c(0, h), expand = FALSE) + theme_void() +
  labs(title = title) + theme(plot.title = element_text(size = FONT_L, face = "bold", family = "Arial", colour = "black"),
                              plot.margin = margin(1, 1, 1, 1, "mm"))
W <- 80; H <- 78
pA <- canvas(W, H, "A  Paired comparison (same host model)") +
  box(40, 70, 78, 12, "Task from a published prostate cancer study\nNo data supplied: host finds and analyses public data", fill = "#F2F2F2", size = 6.5) +
  box(19.5, 41, 38, 27, "Host only\nCodex CLI or Claude Code;\nshell, Python, R, web search", size = 6.5) +
  box(60.5, 41, 38, 27, "Host + agent\nsame tools + one MCP server\n(9 core tools, 73 skill cards);\nprompt line naming it;\nfixed approval-policy file", fill = "#FBE3E4", size = 6.5) +
  arrow_(25, 63.8, 19.5, 54.7) + arrow_(55, 63.8, 60.5, 54.7) +
  box(40, 8, 78, 13, "Both: same question, effort, time limit, search\nOutput: answer, runnable code, result files", fill = "#F2F2F2", size = 6.5) +
  arrow_(19.5, 27.4, 25, 14.7) + arrow_(60.5, 27.4, 55, 14.7)
steps <- c("1  A separate model writes and seals 14 tasks\n    (7 published studies; reproduce and extend)",
           "2  Judge agreement checked on 56 synthetic fixtures\n    labelled by the task-writing model",
           "3  Calibration run (GPT-6 Astra, host only);\n    rubric errors fixed, then rubric frozen",
           "4  Pre-registration; agent frozen at a commit;\n    installed files hash-checked",
           "5  14 tasks x 2 hosts x 2 conditions x 3 runs\n    = 168 co-primary runs per test",
           "6  Sandbox replay of delivered code;\n    3 judge calls per run, per-item majority",
           "7  Paired cluster bootstrap over studies\n    (10,000 resamples); 97.5% CI per host")
steps <- gsub(" x ", " \u00d7 ", steps)
pB <- canvas(W, H, "B  Held-out test protocol")
ys <- seq(H - 5, 5, length.out = 7)
for (i in seq_along(steps)) { pB <- pB + box(40, ys[i], 79, 9.4, steps[i], fill = ifelse(i == 5, "#FBE3E4", "white"), size = 6.5, hjust = 0)
  if (i < 7) pB <- pB + arrow_(40, ys[i] - 4.7, 40, ys[i + 1] + 4.7) }
ph <- data.frame(start = as.Date(c("2026-07-27", "2026-10-01", "2026-10-15", "2026-10-18")),
                 end = as.Date(c("2026-09-30", "2026-10-14", "2026-10-17", "2026-11-08")),
                 lab = c("Governed pipeline: coordinator, claim ledger,\nliterature provenance, report assembly", "Recipes,\ndata admission", "", "Process-scored\nbenchmark"))
ev <- data.frame(d = as.Date(c("2026-10-17", "2026-10-21", "2026-10-31", "2026-11-04", "2026-11-08")),
                 lab = c("Question set", "Deterministic set", "Repeat test", "Held-out test 1", "Held-out test 2"), y = c(1.95, 2.25, 1.7, 2.25, 1.95), nx = c(-3, 0, -3, 0, 2.5))
pC <- ggplot() +
  geom_rect(data = ph, aes(xmin = start, xmax = end, ymin = 0.6, ymax = 1.4), fill = c("#EDEDED", "#DADADA", "#FBE3E4", "#D6ECEB"), colour = "black", linewidth = 0.3) +
  geom_text(data = ph, aes(x = start + (end - start) / 2, y = 1, label = lab), size = 6.5 / .pt, family = "Arial", lineheight = 0.95, colour = "black") +
  annotate("text", x = as.Date("2026-10-16"), y = 0.42, label = "Skills + lean core (frozen for the question set)", size = 6.5 / .pt, family = "Arial", colour = "black") +
  geom_segment(data = ev, aes(x = d, xend = d, y = 1.45, yend = y - 0.12), linewidth = 0.35, colour = "black") +
  geom_text(data = ev, aes(x = d + nx, y = y, label = lab), size = 6.5 / .pt, family = "Arial", colour = "black") +
  scale_x_date(date_breaks = "1 month", date_labels = "%b %Y", expand = expansion(mult = c(0.01, 0.09))) +
  scale_y_continuous(limits = c(0.3, 2.4)) +
  labs(title = "C  Development (2026-07-27 to 2026-11-08; 435 commits) and pre-registered tests", x = NULL, y = NULL) +
  theme_paper() + theme(axis.line.y = element_blank(), axis.text.y = element_blank(), axis.ticks.y = element_blank())
p1 <- wrap_plots(pA, pB, nrow = 1) / pC + plot_layout(heights = c(3.1, 1.65))
save_mm(p1, "fig1_design.pdf", 6, 4.75)
cat("figures written\n")
