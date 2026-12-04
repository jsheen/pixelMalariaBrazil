# =================================================================
# Diminishing returns of inspecting more localities, 2024 (case-lag model, in-sample, final counts).
#   A: share of the year's cases in the localities inspected each month, by share inspected
#   B: the gain from each extra 1% of localities inspected (model plan)
# Reads  results/locality_models_2km/caselags/insample_2024/{All_capture_monthly.csv, All_predictions.csv.gz}
# Writes results/locality_models_2km/targeting_plots/capture_curve_2024.{png,pdf,csv}
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(ggplot2); library(patchwork) })
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "../.."))
dir  <- file.path(root, "results/locality_models_2km/caselags/insample_2024")
out  <- file.path(root, "results/locality_models_2km/targeting_plots")

cm <- fread(file.path(dir, "All_capture_monthly.csv"))
cm <- cm[rule %in% c("Model: predicted cases", "Cases last month", "Random"), .(rule, budget, share = share_cases)]

# best possible: each month, the localities with the most cases (hindsight)
p <- fread(file.path(dir, "All_predictions.csv.gz"), select = c("unique_id", "month", "cases"))
n <- uniqueN(p$unique_id); tot <- sum(p$cases, na.rm = TRUE); setorder(p, month, -cases)
b <- sort(unique(cm$budget))
orc <- data.table(rule = "Best possible", budget = b,
                  share = sapply(b, function(x) p[, sum(head(cases, round(x * n)), na.rm = TRUE), by = month][, sum(V1)] / tot))
d <- rbind(cm, orc, data.table(rule = unique(c(cm$rule, orc$rule)), budget = 0, share = 0))
d[, rule := factor(rule, c("Model: predicted cases", "Cases last month", "Best possible", "Random"),
                   c("Model", "Last month's highest", "Best possible (hindsight)", "Random"))]
setorder(d, rule, budget)
fwrite(d, file.path(out, "capture_curve_2024.csv"))

cols <- c("Model" = "#257de0", "Last month's highest" = "#f47230", "Best possible (hindsight)" = "#191919", "Random" = "#9c9c9c")
ltys <- c("Model" = "solid", "Last month's highest" = "solid", "Best possible (hindsight)" = "dashed", "Random" = "dotted")
brk  <- c(0, .01, .02, .05, .1, .2, .3, .5)
th <- theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = "#ececec", linewidth = .3),
        axis.text = element_text(colour = "#666666"), plot.title = element_text(face = "bold", size = 11),
        plot.subtitle = element_text(colour = "#666666", size = 9), legend.position = "bottom", legend.title = element_blank())

m1 <- d[rule == "Model" & budget == .01, share]
A <- ggplot(d, aes(budget, share, colour = rule, linetype = rule)) +
  geom_line(linewidth = .8) + geom_point(data = d[budget > 0 & rule != "Random"], size = 1.6) +
  annotate("segment", x = .01, xend = .01, y = 0, yend = m1, colour = "#666666", linewidth = .3, linetype = "dashed") +
  annotate("label", x = .012, y = m1 - .05, hjust = 0, size = 3, label.size = 0, fill = "white",
           label = sprintf("1%% of localities\n→ %.0f%% of cases", 100 * m1)) +
  scale_x_sqrt(breaks = brk, labels = scales::percent(brk), expand = expansion(c(0, .02))) +
  scale_y_continuous(labels = scales::percent, limits = c(0, 1), expand = expansion(c(0, .02))) +
  scale_colour_manual(values = cols) + scale_linetype_manual(values = ltys) +
  labs(title = "A  Cases reached", subtitle = "Share of 2024 cases in the localities inspected that month",
       x = "Share of localities inspected each month (square-root scale)", y = NULL) + th

g <- d[rule == "Model"][order(budget)]
g <- g[, .(lo = shift(budget), hi = budget, gain = (share - shift(share)) / (budget - shift(budget)) / 100)][-1]
g[, lab := sprintf("%s–%s", sub("%$", "", scales::percent(lo, accuracy = .01, drop0trailing = TRUE)), scales::percent(hi, accuracy = .01, drop0trailing = TRUE))]
g[, lab := factor(lab, lab)]
B <- ggplot(g, aes(lab, gain)) + geom_col(fill = "#257de0", width = .75) +
  geom_text(aes(label = sprintf("%.1f", 100 * gain)), vjust = -.4, size = 2.8, colour = "#191919") +
  scale_y_continuous(labels = function(x) sprintf("%g", 100 * x), expand = expansion(c(0, .1))) +
  labs(title = "B  Return on each extra 1% inspected (model)",
       subtitle = "Percentage points of cases gained per extra 1% of localities, within each step",
       x = "Share of localities inspected each month", y = "Points of cases per extra 1%") +
  th + theme(axis.text.x = element_text(angle = 45, hjust = 1), panel.grid.major.x = element_blank())

fig <- (A | B) + plot_annotation(caption = sprintf(
  "Case-lag model, fitted on 2024 (in-sample), calendar months with final counts; %s localities, %s cases. Hold-out years will be lower.",
  format(n, big.mark = ","), format(tot, big.mark = ",")),
  theme = theme(plot.caption = element_text(colour = "#666666", size = 8, hjust = 0)))
ggsave(file.path(out, "capture_curve_2024.png"), fig, width = 11, height = 4.8, dpi = 200, bg = "white")
ggsave(file.path(out, "capture_curve_2024.pdf"), fig, width = 11, height = 4.8)
print(g[, .(lab, gain_pts = round(100 * gain, 1))])
cat("Wrote", file.path(out, "capture_curve_2024.png"), "\n")
