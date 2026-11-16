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
#   3b. both heatmaps side by side (one page; also saved as a wide PNG/PDF)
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

# 3b. percent and number-of-cases heatmaps side by side
p_both <- ((p_pct + labs(title = "A. Mean % vs 'Cases last month'", subtitle = NULL)) |
             (p_n   + labs(title = "B. Mean extra cases prevented per year vs 'Cases last month'", subtitle = NULL))) +
  plot_annotation(
    title = paste("Out-of-sample weighted rank blend, 2 km buffers,", yr_txt),
    subtitle = paste("Each test year predicted from a model fit only on earlier years.",
                     "Cell: mean over test years [lowest, highest test year]. Box = best weight per budget."))
ggsave(file.path(plot_dir, "rolling_blend_pct_and_cases_2km.png"), p_both, width = 24, height = 8, dpi = 300)
ggsave(file.path(plot_dir, "rolling_blend_pct_and_cases_2km.pdf"), p_both, width = 24, height = 8)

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
#    (same layout as targeting_monthly_budget_2km.pdf), for all localities
#    and separately for low- and high-transmission localities
# -----------------------------------------------------------------
load_holdout <- function(suffix) {
  fl <- sapply(test_years, function(y)
    file.path(res_root, paste0("locality_models_2km_train", y - 1), paste0("holdout_", y),
              paste0("All_capture_monthly", suffix, ".csv")))
  ok <- file.exists(fl)
  if (!any(ok)) return(NULL)
  mm <- rbindlist(lapply(which(ok), function(i) fread(fl[i])[, test_year := test_years[i]]), fill = TRUE)
  bb <- mm[rule == "Cases last month", .(test_year, budget, base_prevented = cases_prevented)]
  mm <- merge(mm, bb, by = c("test_year", "budget"))
  mm[, extra := cases_prevented - base_prevented]
  mm[, pct   := 100 * extra / base_prevented]
  mm[, rule_key := fifelse(is.na(blend_weight), rule, sprintf("blend w=%.1f", blend_weight))]
  mm[]
}

rule_levels <- c("Best combination (last month + model)", "Cases last month", "Model: predicted cases",
                 "Primary deforestation only", "Random")
rule_cols <- c("Best combination (last month + model)" = "#7b3294", "Cases last month" = "#ff7f0e",
               "Model: predicted cases" = "#1f77b4", "Primary deforestation only" = "#2ca02c", "Random" = "grey55")
rule_lty  <- c("Best combination (last month + model)" = "dashed", "Cases last month" = "solid",
               "Model: predicted cases" = "solid", "Primary deforestation only" = "solid", "Random" = "solid")
x_budget <- scale_x_log10(breaks = c(0.0025, 0.01, 0.05, 0.2, 0.5),
                          labels = scales::label_percent(accuracy = 0.01, drop0trailing = TRUE))
line_theme <- theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank(), legend.position = "bottom")

summarise_holdout <- function(mm) {
  avg <- mm[, .(prevented = mean(cases_prevented), waste = mean(share_visits_wasted),
                extra_mean = mean(extra), extra_min = min(extra), extra_max = max(extra),
                pct_mean = mean(pct), pct_min = min(pct), pct_max = max(pct)),
            by = .(rule, rule_key, blend_weight, budget)]
  comb <- avg[rule == "Split budget: half last month, half model" | (!is.na(blend_weight) & blend_weight < 1)]
  comb[, short := fifelse(rule == "Split budget: half last month, half model", "split budget", rule_key)]
  list(avg = avg, best = comb[, .SD[which.max(prevented)], by = budget])
}

targeting_figure <- function(mm, group_label, file_stub) {
  sm <- summarise_holdout(mm); avg <- sm$avg; best_c <- sm$best
  main <- rbind(avg[rule %in% c("Random", "Primary deforestation only", "Model: predicted cases", "Cases last month"),
                    .(rule, budget, prevented, waste)],
                best_c[, .(rule = "Best combination (last month + model)", budget, prevented, waste)])
  main[, rule := factor(rule, levels = rule_levels)]
  total_per_year <- mm[rule == "Random", mean(cases_prevented / share_cases)]
  
  p_A <- ggplot(main, aes(budget, prevented, colour = rule, linetype = rule)) +
    geom_line(linewidth = 0.9) + geom_point(size = 1.6) + x_budget +
    scale_y_continuous(labels = scales::comma, limits = c(0, NA),
                       sec.axis = sec_axis(~ . / total_per_year, labels = scales::percent, name = "Share of the group's cases")) +
    scale_colour_manual(values = rule_cols) + scale_linetype_manual(values = rule_lty) +
    labs(title = "A. Cases prevented per year (mean over test years)", x = "Monthly budget (share of the group's localities visited)",
         y = "Cases prevented per year", colour = NULL, linetype = NULL) + line_theme
  p_B <- ggplot(best_c, aes(budget, extra_mean)) +
    geom_hline(yintercept = 0, colour = "grey50") +
    geom_col(fill = "#7b3294", width = 0.08) +
    geom_errorbar(aes(ymin = extra_min, ymax = extra_max), width = 0.04, colour = "grey20") +
    geom_text(aes(y = pmax(extra_max, 0), label = sprintf("%s\n%+.0f (%+.1f%%)", short, extra_mean, pct_mean)),
              vjust = -0.3, size = 2.5, lineheight = 0.9) + x_budget +
    scale_y_continuous(labels = scales::comma, expand = expansion(mult = c(0.05, 0.3))) +
    labs(title = "B. Extra cases prevented per year vs 'Cases last month'",
         subtitle = "Best of split budget and blend weights w < 1 (mean over test years); bars = lowest to highest test year",
         x = "Monthly budget (share of the group's localities visited)", y = "Additional cases prevented per year") + line_theme
  p_C <- ggplot(main, aes(budget, waste, colour = rule, linetype = rule)) +
    geom_line(linewidth = 0.9) + geom_point(size = 1.6) + x_budget +
    scale_y_continuous(labels = scales::percent, limits = c(0, 1)) +
    scale_colour_manual(values = rule_cols) + scale_linetype_manual(values = rule_lty) +
    labs(title = "C. Wasted visits (no cases that month)", x = "Monthly budget (share of the group's localities visited)",
         y = "Share of visits wasted", colour = NULL, linetype = NULL) + line_theme
  pg <- (p_A | p_B | p_C) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
  pg <- pg + plot_annotation(
    title = paste0("Targeting ", group_label, ": All-states model, 2 km buffers (out-of-sample, ", yr_txt, ")"),
    subtitle = paste("Each test year predicted from a model fit only on earlier years; values are means over test years.",
                     "Each rule visits the same number of localities each month. Assumes a visit prevents every case that month (upper bound)."))
  ggsave(file.path(plot_dir, paste0("rolling_targeting_monthly_budget_2km", file_stub, ".pdf")), pg, width = 18, height = 6.5)
  fwrite(best_c[order(budget), .(budget_pct = budget * 100, best_rule = short, mean_prevented = round(prevented),
                                 extra_mean = round(extra_mean), extra_min = round(extra_min), extra_max = round(extra_max),
                                 pct_mean = round(pct_mean, 1), pct_min = round(pct_min, 1), pct_max = round(pct_max, 1))],
         file.path(plot_dir, paste0("rolling_best_combination_by_budget_2km", file_stub, ".csv")))
  print(pg)
  invisible(sm)
}

m[, rule_key := fifelse(is.na(blend_weight), rule, sprintf("blend w=%.1f", blend_weight))]
sm_all  <- targeting_figure(m, "localities for visits", "")
m_low   <- load_holdout("_low")
m_high  <- load_holdout("_high")
has_tiers <- !is.null(m_low) && !is.null(m_high)

# -----------------------------------------------------------------
# 7. Low vs high transmission contrast
# -----------------------------------------------------------------
if (has_tiers) {
  sm_low  <- targeting_figure(m_low,  "low-transmission localities",  "_low")
  sm_high <- targeting_figure(m_high, "high-transmission localities", "_high")
  tier_cols <- c("Low transmission" = "#1b9e77", "High transmission" = "#d95f02")
  
  # (a) gain of the best combination, low vs high
  bc <- rbind(sm_low$best[,  .(group = "Low transmission",  budget, pct_mean, pct_min, pct_max, short)],
              sm_high$best[, .(group = "High transmission", budget, pct_mean, pct_min, pct_max, short)])
  bc[, group := factor(group, levels = names(tier_cols))]
  p_gain <- ggplot(bc, aes(budget, pct_mean, colour = group, fill = group)) +
    geom_hline(yintercept = 0, colour = "grey50") +
    geom_ribbon(aes(ymin = pct_min, ymax = pct_max), alpha = 0.15, colour = NA) +
    geom_line(linewidth = 1) + geom_point(size = 2) + x_budget +
    scale_colour_manual(values = tier_cols) + scale_fill_manual(values = tier_cols) +
    labs(title = "A. Gain of the best combination over 'Cases last month'",
         subtitle = "Mean over test years; band = lowest to highest test year",
         x = "Monthly budget (share of the group's localities visited)", y = "% more cases prevented", colour = NULL, fill = NULL) +
    line_theme
  
  # (b) best weight on last month's cases, low vs high (lower w = more weight on the model)
  bw <- rbind(sm_low$avg[!is.na(blend_weight)][,  .SD[which.max(prevented)], by = budget][, group := "Low transmission"],
              sm_high$avg[!is.na(blend_weight)][, .SD[which.max(prevented)], by = budget][, group := "High transmission"])
  bw[, group := factor(group, levels = names(tier_cols))]
  p_w <- ggplot(bw, aes(budget, blend_weight, colour = group)) +
    geom_line(linewidth = 1) + geom_point(size = 2) + x_budget +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
    scale_colour_manual(values = tier_cols) +
    labs(title = "B. Best blend weight on last month's cases",
         subtitle = "Lower = more weight on the model",
         x = "Monthly budget (share of the group's localities visited)", y = "Best weight w", colour = NULL) +
    line_theme
  
  # (c) model alone vs last month alone, low vs high
  ma <- rbind(sm_low$avg[rule == "Model: predicted cases",  .(group = "Low transmission",  budget, pct_mean)],
              sm_high$avg[rule == "Model: predicted cases", .(group = "High transmission", budget, pct_mean)])
  ma[, group := factor(group, levels = names(tier_cols))]
  p_model <- ggplot(ma, aes(budget, pct_mean, colour = group)) +
    geom_hline(yintercept = 0, colour = "grey50") +
    geom_line(linewidth = 1) + geom_point(size = 2) + x_budget +
    scale_colour_manual(values = tier_cols) +
    labs(title = "C. Model alone vs 'Cases last month'",
         subtitle = "Mean % difference in cases prevented over test years",
         x = "Monthly budget (share of the group's localities visited)", y = "% vs 'Cases last month'", colour = NULL) +
    line_theme
  
  contrast <- (p_gain | p_w | p_model) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
  contrast <- contrast + plot_annotation(
    title = paste0("Does the model help more in low-transmission localities? (out-of-sample, ", yr_txt, ")"),
    subtitle = paste("Localities grouped by cases in the 3 years before each test year (high = top 25%).",
                     "Targeting is done within each group, with the budget as a share of that group's localities."))
  ggsave(file.path(plot_dir, "rolling_low_vs_high_transmission_2km.pdf"), contrast, width = 18, height = 6.5)
  fwrite(merge(bc, bw[, .(group, budget, best_w = blend_weight)], by = c("group", "budget")),
         file.path(plot_dir, "rolling_low_vs_high_transmission_2km.csv"))
  print(contrast)
} else message("No low/high transmission results found: rerun the current predict_holdout.R for the tier contrast")

# -----------------------------------------------------------------
# 8. How low and high transmission were defined in each test year
# -----------------------------------------------------------------
tier_files <- sapply(test_years, function(y)
  file.path(res_root, paste0("locality_models_2km_train", y - 1), paste0("holdout_", y), "transmission_tiers.csv"))
if (any(file.exists(tier_files))) {
  tiers <- rbindlist(lapply(which(file.exists(tier_files)), function(i)
    fread(tier_files[i])[, test_year := test_years[i]]))
  tiers[, tier := factor(tier, levels = c("Low", "High"))]
  tier_cols2 <- c("Low" = "#1b9e77", "High" = "#d95f02")
  
  ts <- tiers[, .(localities = .N, prior_cases = sum(prior_cases),
                  min_cases = min(prior_cases), max_cases = max(prior_cases),
                  median_cases = median(prior_cases)), by = .(test_year, tier)]
  ts[, share_localities := localities / sum(localities), by = test_year]
  ts[, share_cases      := prior_cases / sum(prior_cases), by = test_year]
  cutoff <- ts[tier == "Low", .(test_year, cutoff = max_cases)]   # High = more cases than this
  fwrite(merge(ts, cutoff, by = "test_year")[order(test_year, tier)],
         file.path(plot_dir, "rolling_transmission_tiers_2km.csv"))
  cat("\nTransmission tiers by test year (cases in the 3 previous years):\n")
  print(ts[order(test_year, tier), .(test_year, tier, localities, share_localities = round(share_localities, 3),
                                     share_cases = round(share_cases, 3), min_cases, median_cases, max_cases)])
  
  yr_window <- function(y) paste0(y, "\n(", y - 3, "-", y - 1, ")")
  yr_labels <- setNames(yr_window(sort(unique(tiers$test_year))), sort(unique(tiers$test_year)))
  
  # A. distribution of prior cases per locality, by tier and test year
  p_dist <- ggplot(tiers, aes(factor(test_year), prior_cases, fill = tier)) +
    geom_boxplot(outlier.size = 0.3, outlier.alpha = 0.3, position = position_dodge(width = 0.8), width = 0.7) +
    geom_point(data = cutoff, aes(factor(test_year), cutoff), inherit.aes = FALSE, shape = 95, size = 12, colour = "black") +
    scale_y_continuous(trans = scales::pseudo_log_trans(sigma = 1, base = 10),
                       breaks = c(0, 1, 10, 100, 1000, 10000), labels = scales::comma) +
    scale_x_discrete(labels = yr_labels) +
    scale_fill_manual(values = tier_cols2) +
    labs(title = "A. Cases per locality in the 3 years before each test year",
         subtitle = "Black dash = cutoff (high transmission = more cases than this)",
         x = "Test year (window used to classify)", y = "Cases in previous 3 years (log scale)", fill = "Transmission") +
    line_theme
  
  # B. number of localities in each tier
  # (named p_nloc so it does not overwrite the extra-cases heatmap p_n)
  p_nloc <- ggplot(ts, aes(factor(test_year), localities, fill = tier)) +
    geom_col() +
    geom_text(aes(label = scales::comma(localities)), position = position_stack(vjust = 0.5), size = 3, colour = "white") +
    scale_x_discrete(labels = yr_labels) +
    scale_y_continuous(labels = scales::comma) +
    scale_fill_manual(values = tier_cols2) +
    labs(title = "B. Number of localities", x = "Test year", y = "Localities", fill = "Transmission") +
    line_theme
  
  # C. share of the previous 3 years' cases in each tier
  p_share <- ggplot(ts, aes(factor(test_year), share_cases, fill = tier)) +
    geom_col() +
    geom_text(aes(label = scales::percent(share_cases, accuracy = 1)), position = position_stack(vjust = 0.5),
              size = 3, colour = "white") +
    scale_x_discrete(labels = yr_labels) +
    scale_y_continuous(labels = scales::percent) +
    scale_fill_manual(values = tier_cols2) +
    labs(title = "C. Share of cases (previous 3 years)", x = "Test year", y = "Share of cases", fill = "Transmission") +
    line_theme
  
  tier_page <- (p_dist | p_nloc | p_share) + plot_layout(widths = c(2, 1, 1), guides = "collect") &
    theme(legend.position = "bottom")
  tier_page <- tier_page + plot_annotation(
    title = "How low- and high-transmission localities were defined for each test year",
    subtitle = "High = top 25% of localities by cases in the 3 years before the test year; Low = all others (including localities with no cases)")
  ggsave(file.path(plot_dir, "rolling_transmission_tiers_2km.pdf"), tier_page, width = 18, height = 6.5)
  print(tier_page)
} else message("No transmission_tiers.csv files found: include them when bundling the hold-out results")

# -----------------------------------------------------------------
# Save
# -----------------------------------------------------------------
# page order: % gain, extra cases, both side by side (wider page),
#             share with cases last month, sequential rule
pdf(file.path(plot_dir, "rolling_out_of_sample_2km.pdf"), width = 14, height = 8)
print(p_pct)
print(p_n)
invisible(dev.off())

# append the side-by-side page at a wider size, then the remaining pages
tmp_both <- tempfile(fileext = ".pdf"); tmp_rest <- tempfile(fileext = ".pdf")
ggsave(tmp_both, p_both, width = 24, height = 8)
pdf(tmp_rest, width = 14, height = 8)
if (has_lm) print(p_lm)
print(p_seq)
invisible(dev.off())
if (requireNamespace("qpdf", quietly = TRUE)) {
  first <- tempfile(fileext = ".pdf")
  file.copy(file.path(plot_dir, "rolling_out_of_sample_2km.pdf"), first, overwrite = TRUE)
  qpdf::pdf_combine(c(first, tmp_both, tmp_rest), output = file.path(plot_dir, "rolling_out_of_sample_2km.pdf"))
} else {
  # no qpdf: write everything at 14 x 8 (side-by-side page will be cramped)
  message("Package qpdf not installed: side-by-side page drawn at 14 x 8; see rolling_blend_pct_and_cases_2km.pdf for the wide version")
  pdf(file.path(plot_dir, "rolling_out_of_sample_2km.pdf"), width = 14, height = 8)
  print(p_pct); print(p_n); print(p_both)
  if (has_lm) print(p_lm)
  print(p_seq)
  invisible(dev.off())
}
cat("Saved to", plot_dir, "\n")