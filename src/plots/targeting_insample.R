# =================================================================
# Targeting results from predict_All.R (fixed monthly budget)
# Reads All_capture_monthly.csv; run locally after copying it over.
#
# Main figure (3 panels):
#   A. cases prevented per year for five rules: Random, Primary deforestation,
#      Model, Cases last month, and the best combination of last month + model
#   B. extra cases prevented per year by that best combination over
#      'Cases last month', with the rule that achieved it
#   C. share of visits wasted (no cases that month)
# Second figure: heatmap of the rank-blend weight sweep.
# Assumes a visit prevents every case in that locality that month (upper bound).
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)

out_dir  <- '~/pixelMalariaBrazil/results/locality_models_2km'
tag      <- if (grepl("2km", out_dir)) "2km" else "7km"
plot_dir <- file.path(out_dir, "targeting_plots")
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

m <- fread(file.path(out_dir, "All_capture_monthly.csv"))
if (!"blend_weight" %in% names(m)) stop("This file is from an older predict_All.R; rerun the current version")

# -----------------------------------------------------------------
# 1. Best combination of last month + model, per budget
# -----------------------------------------------------------------
# combined rules = split budget, and every blend weight that uses the model (w < 1)
combined <- m[rule == "Split budget: half last month, half model" | (!is.na(blend_weight) & blend_weight < 1)]
combined[, short := fifelse(rule == "Split budget: half last month, half model", "split budget",
                            sprintf("blend w=%.1f", blend_weight))]
best <- combined[, .SD[which.max(cases_prevented_per_year)], by = budget]

base <- m[rule == "Cases last month", .(budget, base_prevented = cases_prevented_per_year)]
best <- merge(best, base, by = "budget")
best[, extra_per_year := cases_prevented_per_year - base_prevented]
best[, extra_pct      := 100 * extra_per_year / base_prevented]

best_tab <- best[order(budget), .(budget_pct = budget * 100, visits_per_month,
                                  last_month_prevented_per_year = base_prevented,
                                  best_rule = short,
                                  best_prevented_per_year = cases_prevented_per_year,
                                  extra_per_year, extra_pct = round(extra_pct, 1))]
cat("\nMost additional cases prevented per year by combining last month's cases with the model:\n")
print(best_tab)
fwrite(best_tab, file.path(plot_dir, paste0("best_combination_by_budget_", tag, ".csv")))

# -----------------------------------------------------------------
# 2. Data for the main panels: five rules
# -----------------------------------------------------------------
best_rows <- best[, .(rule = "Best combination (last month + model)", budget, visits_per_month,
                      cases_prevented_per_year, share_visits_wasted)]
main <- rbind(m[rule %in% c("Random", "Primary deforestation only", "Model: predicted cases", "Cases last month"),
                .(rule, budget, visits_per_month, cases_prevented_per_year, share_visits_wasted)],
              best_rows)
rule_levels <- c("Best combination (last month + model)", "Cases last month", "Model: predicted cases",
                 "Primary deforestation only", "Random")
main[, rule := factor(rule, levels = rule_levels)]
rule_cols <- c("Best combination (last month + model)" = "#7b3294", "Cases last month" = "#ff7f0e",
               "Model: predicted cases" = "#1f77b4", "Primary deforestation only" = "#2ca02c",
               "Random" = "grey55")
rule_lty  <- c("Best combination (last month + model)" = "dashed", "Cases last month" = "solid",
               "Model: predicted cases" = "solid", "Primary deforestation only" = "solid", "Random" = "solid")

total_per_year <- m[rule == "Random", mean(cases_prevented_per_year / share_cases)]
budget_breaks  <- c(0.0025, 0.01, 0.05, 0.2, 0.5)
x_budget <- scale_x_log10(breaks = budget_breaks,
                          labels = scales::label_percent(accuracy = 0.01, drop0trailing = TRUE))
base_theme <- theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

# A. cases prevented per year
p_prev <- ggplot(main, aes(budget, cases_prevented_per_year, colour = rule, linetype = rule)) +
  geom_line(linewidth = 0.9) + geom_point(size = 1.6) +
  x_budget +
  scale_y_continuous(labels = scales::comma, limits = c(0, NA),
                     sec.axis = sec_axis(~ . / total_per_year, labels = scales::percent, name = "Share of all cases")) +
  scale_colour_manual(values = rule_cols) + scale_linetype_manual(values = rule_lty) +
  labs(title = "A. Cases prevented per year", x = "Monthly budget (share of localities visited)",
       y = "Cases prevented per year", colour = NULL, linetype = NULL) +
  base_theme

# B. extra cases prevented by the best combination over 'Cases last month'
p_extra <- ggplot(best, aes(budget, extra_per_year)) +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_col(fill = "#7b3294", width = 0.08) +
  geom_text(aes(label = sprintf("%s\n%+.0f (%+.1f%%)", short, extra_per_year, extra_pct)),
            vjust = -0.3, size = 2.6, lineheight = 0.9) +
  x_budget +
  scale_y_continuous(labels = scales::comma, expand = expansion(mult = c(0.05, 0.3))) +
  labs(title = "B. Extra cases prevented per year vs 'Cases last month'",
       subtitle = "Best of split budget and rank-blend weights w < 1 (label = winning rule)",
       x = "Monthly budget (share of localities visited)", y = "Additional cases prevented per year") +
  base_theme

# C. wasted visits
p_waste <- ggplot(main, aes(budget, share_visits_wasted, colour = rule, linetype = rule)) +
  geom_line(linewidth = 0.9) + geom_point(size = 1.6) +
  x_budget +
  scale_y_continuous(labels = scales::percent, limits = c(0, 1)) +
  scale_colour_manual(values = rule_cols) + scale_linetype_manual(values = rule_lty) +
  labs(title = "C. Wasted visits (no cases that month)", x = "Monthly budget (share of localities visited)",
       y = "Share of visits wasted", colour = NULL, linetype = NULL) +
  base_theme

page <- (p_prev | p_extra | p_waste) + plot_layout(guides = "collect") &
  theme(legend.position = "bottom")
page <- page + plot_annotation(
  title = paste0("Targeting localities for visits: All-states model, ", sub("km", " km", tag), " buffers (in-sample)"),
  subtitle = paste("Each rule visits the same number of localities each month.",
                   "Assumes a visit prevents every case in that locality that month (upper bound)."))
ggsave(file.path(plot_dir, paste0("targeting_monthly_budget_", tag, ".png")), page, width = 18, height = 6, dpi = 300)
ggsave(file.path(plot_dir, paste0("targeting_monthly_budget_", tag, ".pdf")), page, width = 18, height = 6)
print(page)

# -----------------------------------------------------------------
# 3. Heatmap of the blend weight sweep
# -----------------------------------------------------------------
sweep_cols <- intersect(c("blend_weight", "budget", "visits_per_month", "cases_prevented_per_year",
                          "share_visited_cases_last_month"), names(m))
sw <- merge(m[!is.na(blend_weight), ..sweep_cols], base, by = "budget")
sw[, pct_vs_last_month := 100 * (cases_prevented_per_year - base_prevented) / base_prevented]
lab_levels <- sw[order(budget), unique(paste0(budget * 100, "% (~", visits_per_month, "/mo)"))]
sw[, budget_lab := factor(paste0(budget * 100, "% (~", visits_per_month, "/mo)"), levels = lab_levels)]
best_w <- sw[, .SD[which.max(pct_vs_last_month)], by = budget]

p_sweep <- ggplot(sw, aes(factor(blend_weight), budget_lab, fill = pct_vs_last_month)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = sprintf("%+.1f", pct_vs_last_month)), size = 3) +
  geom_tile(data = best_w, fill = NA, colour = "black", linewidth = 0.8) +
  scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac", midpoint = 0,
                       name = "% vs\n'Cases last\nmonth'") +
  scale_x_discrete(labels = c("0\nmodel\nonly", seq(0.1, 0.9, 0.1), "1\nlast month\nonly")) +
  labs(title = "Weighted rank blend: cases prevented relative to 'Cases last month'",
       subtitle = "score = w x rank(last month's cases) + (1 - w) x rank(model prediction); boxed cell = best weight for each budget",
       x = "Weight w on last month's cases", y = "Monthly budget") +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank())
ggsave(file.path(plot_dir, paste0("blend_weight_sweep_", tag, ".png")), p_sweep, width = 12, height = 7, dpi = 300)
print(p_sweep)

# same grid, in numbers of cases: extra cases prevented per year vs 'Cases last month'
sw[, extra_per_year := cases_prevented_per_year - base_prevented]
best_w_n <- sw[, .SD[which.max(extra_per_year)], by = budget]

# 95% CI for the extra cases per year: block bootstrap over calendar years.
# Resamples whole years (keeping each year's months together), so it reflects
# year-to-year variation in the gain. It does not include model parameter
# uncertainty or the randomness of tie-breaking.
by_month_file <- file.path(out_dir, "All_capture_by_month.csv")
has_ci <- file.exists(by_month_file)
if (has_ci) {
  bm   <- fread(by_month_file)
  diff <- merge(bm[!is.na(blend_weight), .(blend_weight, budget, year, month, prevented)],
                bm[rule == "Cases last month", .(budget, year, month, base = prevented)],
                by = c("budget", "year", "month"))
  yr <- diff[, .(d_sum = sum(prevented - base), n_months = .N), by = .(blend_weight, budget, year)]
  years <- sort(unique(yr$year))
  set.seed(324)
  B <- 2000
  idx <- matrix(sample(seq_along(years), B * length(years), replace = TRUE), nrow = B)
  ci <- yr[, {
    ds <- d_sum[match(years, year)]; nm <- n_months[match(years, year)]
    ds[is.na(ds)] <- 0; nm[is.na(nm)] <- 0
    boot <- 12 * rowSums(matrix(ds[idx], nrow = B)) / rowSums(matrix(nm[idx], nrow = B))
    list(ci_lo = quantile(boot, 0.025, names = FALSE), ci_hi = quantile(boot, 0.975, names = FALSE))
  }, by = .(blend_weight, budget)]
  sw <- merge(sw, ci, by = c("blend_weight", "budget"), all.x = TRUE)
  fmt <- scales::label_comma(style_positive = "plus")
  sw[, cell_label := paste0(fmt(round(extra_per_year)), "\n[", fmt(round(ci_lo)), ", ", fmt(round(ci_hi)), "]")]
  fwrite(sw[order(budget, blend_weight), .(budget, blend_weight, extra_per_year, ci_lo, ci_hi)],
         file.path(plot_dir, paste0("blend_weight_sweep_cases_ci_", tag, ".csv")))
} else {
  message("No All_capture_by_month.csv: rerun the current predict_All.R to get confidence intervals")
  sw[, cell_label := scales::label_comma(style_positive = "plus")(round(extra_per_year))]
}
p_sweep_n <- ggplot(sw, aes(factor(blend_weight), budget_lab, fill = extra_per_year)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = cell_label), size = if (has_ci) 2.1 else 2.8, lineheight = 0.85) +
  geom_tile(data = best_w_n, fill = NA, colour = "black", linewidth = 0.8) +
  scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac", midpoint = 0,
                       labels = scales::comma, name = "Extra cases\nprevented\nper year") +
  scale_x_discrete(labels = c("0\nmodel\nonly", seq(0.1, 0.9, 0.1), "1\nlast month\nonly")) +
  labs(title = "Weighted rank blend: extra cases prevented per year relative to 'Cases last month'",
       subtitle = paste0("score = w x rank(last month's cases) + (1 - w) x rank(model prediction); boxed cell = best weight for each budget",
                         if (has_ci) "\n[ ] = 95% CI from a block bootstrap over calendar years (year-to-year variation only)" else ""),
       x = "Weight w on last month's cases", y = "Monthly budget") +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank())
ggsave(file.path(plot_dir, paste0("blend_weight_sweep_cases_", tag, ".png")), p_sweep_n, width = 14, height = 8, dpi = 300)
print(p_sweep_n)

# share of the selected localities that had at least one case the previous month
has_lastmonth <- "share_visited_cases_last_month" %in% names(sw)
if (has_lastmonth) {
  p_sweep_lm <- ggplot(sw, aes(factor(blend_weight), budget_lab, fill = share_visited_cases_last_month)) +
    geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.0f%%", 100 * share_visited_cases_last_month)), size = 3) +
    scale_fill_gradient(low = "white", high = "#e66101", limits = c(0, 1),
                        labels = scales::percent, name = "Visited with\ncases last\nmonth") +
    scale_x_discrete(labels = c("0\nmodel\nonly", seq(0.1, 0.9, 0.1), "1\nlast month\nonly")) +
    labs(title = "Weighted rank blend: share of visited localities that had at least one case the previous month",
         subtitle = "score = w x rank(last month's cases) + (1 - w) x rank(model prediction)",
         x = "Weight w on last month's cases", y = "Monthly budget") +
    theme_minimal(base_size = 12) +
    theme(panel.grid = element_blank())
  ggsave(file.path(plot_dir, paste0("blend_weight_sweep_lastmonth_", tag, ".png")), p_sweep_lm,
         width = 14, height = 8, dpi = 300)
  print(p_sweep_lm)
} else message("No share_visited_cases_last_month column: rerun the current predict_All.R for page 3")

# heatmaps in one PDF: page 1 = percent, page 2 = number of cases, page 3 = share with cases last month
pdf(file.path(plot_dir, paste0("blend_weight_sweep_", tag, ".pdf")), width = 14, height = 8)
print(p_sweep)
print(p_sweep_n)
if (has_lastmonth) print(p_sweep_lm)
invisible(dev.off())
cat("Saved to", plot_dir, "\n")