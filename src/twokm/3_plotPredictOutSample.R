# =================================================================
# Rolling-origin (expanding window) out-of-sample evaluation.
# For each test year Y, the All model was fit on years <= Y-1 and the
# targeting rules were evaluated on Y only (predict_holdout.R).
# This script combines all test years.
#
# Reads  <res_root>/locality_models_2km_train<Y-1>/holdout_<Y>/All_capture_monthly.csv
# Writes <res_root>/rolling_2km/
#
# Outputs
#   1. rolling_gain_by_year.csv   every rule x budget x test year, % and extra cases vs 'Cases last month'
#   2. heatmap: mean % gain over test years for each blend weight x budget,
#      with the number of years the blend beat 'Cases last month'
#   3. heatmap: mean extra cases per year, with a 95% CI from resampling test years
#   4. sequential rule: in each test year, use the blend weight that did best
#      in the EARLIER test years only (no look-ahead); its gain by year and on average
#   5. heatmap: share of visited localities that had at least one case the previous month
# Assumes a visit prevents every case in that locality that month (upper bound).
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)

res_root   <- '~/pixelMalariaBrazil/results/'
test_years <- 2020:2024
plot_dir   <- file.path(res_root, "rolling_2km")
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------
# 1. Load every test year
# -----------------------------------------------------------------
files <- sapply(test_years, function(y)
  file.path(res_root, paste0("locality_models_2km_train", y - 1), paste0("holdout_", y), "All_capture_monthly.csv"))
found <- file.exists(files)
if (!any(found)) stop("No hold-out results found")
if (!all(found)) message("Missing test years (skipped): ", paste(test_years[!found], collapse = ", "))
test_years <- test_years[found]

m <- rbindlist(lapply(seq_along(test_years), function(i)
  fread(files[found][i])[, test_year := test_years[i]]), fill = TRUE)
base <- m[rule == "Cases last month", .(test_year, budget, base_prevented = cases_prevented)]
m <- merge(m, base, by = c("test_year", "budget"))
m[, extra := cases_prevented - base_prevented]
m[, pct   := 100 * extra / base_prevented]
fwrite(m[, .(test_year, rule, blend_weight, budget, visits_per_month, cases_prevented, base_prevented, extra, pct)],
       file.path(plot_dir, "rolling_gain_by_year.csv"))
cat("Test years:", paste(test_years, collapse = ", "), "\n")

# overview: model alone, deforestation and split budget vs last month, per year
cat("\n% vs 'Cases last month' by test year (budget 5%):\n")
print(dcast(m[budget == 0.05 & is.na(blend_weight) & rule != "Cases last month"],
            rule ~ test_year, value.var = "pct", fun.aggregate = function(x) round(x, 1)))

# -----------------------------------------------------------------
# 2-3. Blend sweep averaged over test years
# -----------------------------------------------------------------
sw <- m[!is.na(blend_weight)]
set.seed(324)
B <- 2000
yrs <- sort(unique(sw$test_year))
idx <- matrix(sample(seq_along(yrs), B * length(yrs), replace = TRUE), nrow = B)
agg <- sw[, {
  e <- extra[match(yrs, test_year)]
  boot <- rowMeans(matrix(e[idx], nrow = B))
  list(mean_pct   = mean(pct),
       min_pct    = min(pct),
       max_pct    = max(pct),
       mean_extra = mean(extra),
       min_extra  = min(extra),
       max_extra  = max(extra),
       ci_lo      = quantile(boot, 0.025, names = FALSE),
       ci_hi      = quantile(boot, 0.975, names = FALSE),
       n_better   = sum(extra > 0),
       n_years    = .N)
}, by = .(blend_weight, budget)]
vpm <- m[rule == "Cases last month", .(visits = round(mean(visits_per_month))), by = budget]
agg <- merge(agg, vpm, by = "budget")
lab_levels <- agg[order(budget), unique(paste0(budget * 100, "% (~", visits, "/mo)"))]
agg[, budget_lab := factor(paste0(budget * 100, "% (~", visits, "/mo)"), levels = lab_levels)]
fwrite(agg[order(budget, blend_weight)], file.path(plot_dir, "rolling_blend_summary.csv"))

best_pct <- agg[, .SD[which.max(mean_pct)], by = budget]
x_lab <- scale_x_discrete(labels = c("0\nmodel\nonly", seq(0.1, 0.9, 0.1), "1\nlast month\nonly"))
heat_theme <- theme_minimal(base_size = 12) + theme(panel.grid = element_blank())
yr_txt <- paste0(min(yrs), "-", max(yrs), " (", length(yrs), " test years)")

p_pct <- ggplot(agg, aes(factor(blend_weight), budget_lab, fill = mean_pct)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = sprintf("%+.1f%%\n[%+.1f, %+.1f]", mean_pct, min_pct, max_pct)),
            size = 2.3, lineheight = 0.85) +
  geom_tile(data = best_pct, fill = NA, colour = "black", linewidth = 0.8) +
  scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac", midpoint = 0, name = "Mean %\nvs 'Cases\nlast month'") +
  x_lab +
  labs(title = paste("Out-of-sample: weighted rank blend vs 'Cases last month',", yr_txt),
       subtitle = "Each test year predicted from a model fit only on earlier years. Cell: mean % gain [lowest, highest test year]. Box = best weight per budget.",
       x = "Weight w on last month's cases", y = "Monthly budget") +
  heat_theme

fmt <- scales::label_comma(style_positive = "plus")
best_n <- agg[, .SD[which.max(mean_extra)], by = budget]
p_n <- ggplot(agg, aes(factor(blend_weight), budget_lab, fill = mean_extra)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = paste0(fmt(round(mean_extra)), "\n[", fmt(round(min_extra)), ", ", fmt(round(max_extra)), "]")),
            size = 2.1, lineheight = 0.85) +
  geom_tile(data = best_n, fill = NA, colour = "black", linewidth = 0.8) +
  scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac", midpoint = 0,
                       labels = scales::comma, name = "Mean extra\ncases per\ntest year") +
  x_lab +
  labs(title = paste("Out-of-sample: extra cases prevented per year vs 'Cases last month',", yr_txt),
       subtitle = "Mean over test years; [ ] = lowest and highest test year. Box = best weight per budget.",
       x = "Weight w on last month's cases", y = "Monthly budget") +
  heat_theme

# -----------------------------------------------------------------
# 4. Sequential rule: weight chosen from earlier test years only
# -----------------------------------------------------------------
seq_rows <- rbindlist(lapply(yrs[-1], function(y) {
  prior  <- sw[test_year < y, .(prior_pct = mean(pct)), by = .(budget, blend_weight)]
  chosen <- prior[, .SD[which.max(prior_pct)], by = budget][, .(budget, chosen_w = blend_weight)]
  out <- merge(chosen, sw[test_year == y, .(budget, chosen_w = blend_weight, extra, pct)], by = c("budget", "chosen_w"))
  out[, test_year := y]
}))
seq_sum <- seq_rows[, .(mean_pct = mean(pct), mean_extra = mean(extra),
                        n_better = sum(extra > 0), n_years = .N), by = budget][order(budget)]
cat("\nSequential rule (weight chosen from earlier test years only), mean over",
    paste(range(seq_rows$test_year), collapse = "-"), ":\n")
print(seq_sum[, .(budget_pct = budget * 100, mean_pct = round(mean_pct, 1),
                  mean_extra_per_year = round(mean_extra), years_better = paste0(n_better, "/", n_years))])
fwrite(seq_rows, file.path(plot_dir, "rolling_sequential_rule_by_year.csv"))
fwrite(seq_sum,  file.path(plot_dir, "rolling_sequential_rule_summary.csv"))

seq_rows[, budget_f := factor(paste0(budget * 100, "%"), levels = paste0(sort(unique(budget)) * 100, "%"))]
p_seq <- ggplot(seq_rows, aes(factor(test_year), pct, colour = budget_f, group = budget_f)) +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_line(linewidth = 0.7) + geom_point(size = 2) +
  scale_colour_viridis_d(end = 0.9) +
  labs(title = "Sequential rule: blend weight chosen using earlier test years only",
       subtitle = "% more cases prevented than 'Cases last month' in each test year (no look-ahead)",
       x = "Test year", y = "% vs 'Cases last month'", colour = "Monthly budget") +
  theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank())

# -----------------------------------------------------------------
# 5. Share of visited localities with at least one case the previous month
# -----------------------------------------------------------------
has_lm <- "share_visited_cases_last_month" %in% names(m)
if (has_lm) {
  lm_agg <- m[!is.na(blend_weight), .(share_lm = mean(share_visited_cases_last_month)), by = .(blend_weight, budget)]
  lm_agg <- merge(lm_agg, unique(agg[, .(budget, budget_lab)]), by = "budget")
  fwrite(lm_agg[order(budget, blend_weight)], file.path(plot_dir, "rolling_share_visited_cases_last_month.csv"))
  p_lm <- ggplot(lm_agg, aes(factor(blend_weight), budget_lab, fill = share_lm)) +
    geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.0f%%", 100 * share_lm)), size = 3) +
    scale_fill_gradient(low = "white", high = "#e66101", limits = c(0, 1),
                        labels = scales::percent, name = "Visited with\ncases last\nmonth") +
    x_lab +
    labs(title = paste("Out-of-sample: share of visited localities with at least one case the previous month,", yr_txt),
         subtitle = "Mean over test years. score = w x rank(last month's cases) + (1 - w) x rank(model prediction)",
         x = "Weight w on last month's cases", y = "Monthly budget") +
    heat_theme
} else message("No share_visited_cases_last_month column in the hold-out results: rerun predict_holdout.R")

# -----------------------------------------------------------------
# 6. Three-panel targeting figure, averaged over test years
#    (same layout as targeting_monthly_budget_2km.pdf)
# -----------------------------------------------------------------
m[, rule_key := fifelse(is.na(blend_weight), rule, sprintf("blend w=%.1f", blend_weight))]
avg <- m[, .(prevented = mean(cases_prevented), waste = mean(share_visits_wasted),
             extra_mean = mean(extra), extra_min = min(extra), extra_max = max(extra),
             pct_mean = mean(pct)), by = .(rule, rule_key, blend_weight, budget)]

# best combination per budget = split budget or blend weight w < 1 with the highest mean over test years
comb <- avg[rule == "Split budget: half last month, half model" | (!is.na(blend_weight) & blend_weight < 1)]
comb[, short := fifelse(rule == "Split budget: half last month, half model", "split budget", rule_key)]
best_c <- comb[, .SD[which.max(prevented)], by = budget]

main <- rbind(avg[rule %in% c("Random", "Primary deforestation only", "Model: predicted cases", "Cases last month"),
                  .(rule, budget, prevented, waste)],
              best_c[, .(rule = "Best combination (last month + model)", budget, prevented, waste)])
rule_levels <- c("Best combination (last month + model)", "Cases last month", "Model: predicted cases",
                 "Primary deforestation only", "Random")
main[, rule := factor(rule, levels = rule_levels)]
rule_cols <- c("Best combination (last month + model)" = "#7b3294", "Cases last month" = "#ff7f0e",
               "Model: predicted cases" = "#1f77b4", "Primary deforestation only" = "#2ca02c", "Random" = "grey55")
rule_lty  <- c("Best combination (last month + model)" = "dashed", "Cases last month" = "solid",
               "Model: predicted cases" = "solid", "Primary deforestation only" = "solid", "Random" = "solid")
x_budget <- scale_x_log10(breaks = c(0.0025, 0.01, 0.05, 0.2, 0.5),
                          labels = scales::label_percent(accuracy = 0.01, drop0trailing = TRUE))
line_theme <- theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank(), legend.position = "bottom")

total_per_year <- m[rule == "Random", mean(cases_prevented / share_cases)]
p_A <- ggplot(main, aes(budget, prevented, colour = rule, linetype = rule)) +
  geom_line(linewidth = 0.9) + geom_point(size = 1.6) +
  x_budget +
  scale_y_continuous(labels = scales::comma, limits = c(0, NA),
                     sec.axis = sec_axis(~ . / total_per_year, labels = scales::percent, name = "Share of all cases")) +
  scale_colour_manual(values = rule_cols) + scale_linetype_manual(values = rule_lty) +
  labs(title = "A. Cases prevented per year (mean over test years)", x = "Monthly budget (share of localities visited)",
       y = "Cases prevented per year", colour = NULL, linetype = NULL) +
  line_theme

p_B <- ggplot(best_c, aes(budget, extra_mean)) +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_col(fill = "#7b3294", width = 0.08) +
  geom_errorbar(aes(ymin = extra_min, ymax = extra_max), width = 0.04, colour = "grey20") +
  geom_text(aes(y = pmax(extra_max, 0), label = sprintf("%s\n%+.0f (%+.1f%%)", short, extra_mean, pct_mean)),
            vjust = -0.3, size = 2.5, lineheight = 0.9) +
  x_budget +
  scale_y_continuous(labels = scales::comma, expand = expansion(mult = c(0.05, 0.3))) +
  labs(title = "B. Extra cases prevented per year vs 'Cases last month'",
       subtitle = "Best of split budget and blend weights w < 1 (mean over test years); bars = lowest to highest test year",
       x = "Monthly budget (share of localities visited)", y = "Additional cases prevented per year") +
  line_theme

p_C <- ggplot(main, aes(budget, waste, colour = rule, linetype = rule)) +
  geom_line(linewidth = 0.9) + geom_point(size = 1.6) +
  x_budget +
  scale_y_continuous(labels = scales::percent, limits = c(0, 1)) +
  scale_colour_manual(values = rule_cols) + scale_linetype_manual(values = rule_lty) +
  labs(title = "C. Wasted visits (no cases that month)", x = "Monthly budget (share of localities visited)",
       y = "Share of visits wasted", colour = NULL, linetype = NULL) +
  line_theme

page3 <- (p_A | p_B | p_C) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
page3 <- page3 + plot_annotation(
  title = paste("Targeting localities for visits: All-states model, 2 km buffers (out-of-sample,", yr_txt, ")"),
  subtitle = paste("Each test year predicted from a model fit only on earlier years; values are means over test years.",
                   "Each rule visits the same number of localities each month. Assumes a visit prevents every case that month (upper bound)."))
ggsave(file.path(plot_dir, "rolling_targeting_monthly_budget_2km.png"), page3, width = 18, height = 6.5, dpi = 300)
ggsave(file.path(plot_dir, "rolling_targeting_monthly_budget_2km.pdf"), page3, width = 18, height = 6.5)
fwrite(best_c[order(budget), .(budget_pct = budget * 100, best_rule = short, mean_prevented = round(prevented),
                               extra_mean = round(extra_mean), extra_min = round(extra_min), extra_max = round(extra_max),
                               pct_mean = round(pct_mean, 1))],
       file.path(plot_dir, "rolling_best_combination_by_budget_2km.csv"))
print(page3)

# -----------------------------------------------------------------
# Save
# -----------------------------------------------------------------
for (nm in c("p_pct", "p_n", "p_seq", if (has_lm) "p_lm"))
  ggsave(file.path(plot_dir, paste0("rolling_", sub("p_", "", nm), "_2km.png")), get(nm),
         width = if (nm == "p_seq") 11 else 14, height = 8, dpi = 300)
pdf(file.path(plot_dir, "rolling_out_of_sample_2km.pdf"), width = 14, height = 8)
# page order: % gain, extra cases, share with cases last month, sequential rule
print(p_pct); print(p_n)
if (has_lm) print(p_lm)
print(p_seq)
invisible(dev.off())
cat("Saved to", plot_dir, "\n")