# =================================================================
# Rolling out-of-sample evaluation of the NEIGHBOUR-SMOOTHED blend
# (2 km, test years 2020-2024).
#   smoothed = own cases last month + alpha * neighbours' cases last month
#   score    = w * rank(smoothed) + (1 - w) * rank(model prediction)
# alpha = 0 is the usual two-way blend, so every comparison is like for like.
#
# Reads  <res_root>/locality_models_2km_train<Y-1>/holdout_<Y>/All_capture_monthly_nb.csv
#        (from predict_holdout.R) and the 'Cases last month' rows of All_capture_monthly.csv
# Writes <res_root>/rolling_2km/rolling_nb_2km.pdf and CSVs
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)

res_root   <- '~/pixelMalariaBrazil/results/'
test_years <- 2020:2024
plot_dir   <- file.path(res_root, "rolling_2km")
suffix     <- ""          # "" = all localities; "_high" / "_low" for the transmission tiers
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

hold_dir <- function(y) file.path(res_root, paste0("locality_models_2km_train", y - 1), paste0("holdout_", y))
nb_files <- sapply(test_years, function(y) file.path(hold_dir(y), paste0("All_capture_monthly_nb", suffix, ".csv")))
ok <- file.exists(nb_files)
if (!any(ok)) stop("No All_capture_monthly_nb files: rerun predict_holdout.R (current version)")
if (!all(ok)) message("Missing test years (skipped): ", paste(test_years[!ok], collapse = ", "))
test_years <- test_years[ok]

nb <- rbindlist(lapply(test_years, function(y)
  fread(file.path(hold_dir(y), paste0("All_capture_monthly_nb", suffix, ".csv")))[, test_year := y]))
base <- rbindlist(lapply(test_years, function(y)
  fread(file.path(hold_dir(y), paste0("All_capture_monthly", suffix, ".csv")))[
    rule == "Cases last month", .(test_year = y, budget, base_prevented = cases_prevented, visits_per_month)]))
nb <- merge(nb[, !"visits_per_month"], base, by = c("test_year", "budget"))
nb[, extra := cases_prevented - base_prevented]
nb[, pct   := 100 * extra / base_prevented]
fwrite(nb, file.path(plot_dir, paste0("rolling_nb_gain_by_year_2km", suffix, ".csv")))

yrs    <- sort(unique(nb$test_year))
yr_txt <- paste0(min(yrs), "-", max(yrs), " (", length(yrs), " test years)")
vpm    <- base[, .(visits = round(mean(visits_per_month))), by = budget]
lab_levels <- vpm[order(budget), paste0(budget * 100, "% (~", visits, "/mo)")]
blab <- function(b) factor(paste0(b * 100, "% (~", vpm$visits[match(b, vpm$budget)], "/mo)"), levels = lab_levels)

# -----------------------------------------------------------------
# 1. Mean gain over test years for every alpha x w x budget
# -----------------------------------------------------------------
agg <- nb[, .(mean_pct = mean(pct), min_pct = min(pct), max_pct = max(pct),
              mean_extra = mean(extra), n_better = sum(extra > 0), n_years = .N,
              waste = mean(share_visits_wasted)), by = .(nb_alpha, blend_weight, budget)]
agg[, budget_lab := blab(budget)]
agg[, alpha_lab := factor(paste0("alpha = ", nb_alpha), levels = paste0("alpha = ", sort(unique(nb_alpha))))]
fwrite(agg[order(budget, nb_alpha, blend_weight)], file.path(plot_dir, paste0("rolling_nb_summary_2km", suffix, ".csv")))

best_panel <- agg[, .SD[which.max(mean_pct)], by = .(nb_alpha, budget)]
best_all   <- agg[, .SD[which.max(mean_pct)], by = budget]
cat("\nBest alpha and w per budget (mean over test years):\n")
print(best_all[order(budget), .(budget_pct = budget * 100, alpha = nb_alpha, w = blend_weight,
                                mean_pct = round(mean_pct, 1), mean_extra = round(mean_extra),
                                years_better = paste0(n_better, "/", n_years))])

x_lab <- scale_x_discrete(labels = c("0\nmodel\nonly", seq(0.1, 0.9, 0.1), "1\ncases\nonly"))
heat_theme <- theme_minimal(base_size = 11) + theme(panel.grid = element_blank())

p_heat <- ggplot(agg, aes(factor(blend_weight), budget_lab, fill = mean_pct)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = sprintf("%+.1f", mean_pct)), size = 2.2) +
  geom_tile(data = best_panel, fill = NA, colour = "black", linewidth = 0.6) +
  geom_tile(data = best_all, fill = NA, colour = "#7b3294", linewidth = 1.2) +
  facet_wrap(~ alpha_lab, nrow = 1) +
  scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac", midpoint = 0, name = "Mean %\nvs 'Cases\nlast month'") +
  x_lab +
  labs(title = paste("Out-of-sample: neighbour-smoothed blend vs 'Cases last month',", yr_txt),
       subtitle = paste("smoothed = own cases last month + alpha x neighbours' cases last month; score = w x rank(smoothed) + (1 - w) x rank(model).",
                        "\nalpha = 0 is the usual blend. Black box = best w for that alpha; purple box = best overall for that budget."),
       x = "Weight w on (smoothed) last month's cases", y = "Monthly budget") +
  heat_theme

# -----------------------------------------------------------------
# 2. Best gain per budget for each alpha (best w at each alpha)
# -----------------------------------------------------------------
bp <- copy(best_panel)
bp[, alpha_f := factor(nb_alpha)]
p_alpha <- ggplot(bp, aes(budget, mean_pct, colour = alpha_f, group = alpha_f)) +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_line(linewidth = 0.9) + geom_point(size = 1.8) +
  scale_x_log10(breaks = c(0.0025, 0.01, 0.05, 0.2, 0.5), labels = scales::label_percent(accuracy = 0.01, drop0trailing = TRUE)) +
  scale_colour_viridis_d(end = 0.9, name = "alpha\n(neighbour\nweight)") +
  labs(title = "Best gain over 'Cases last month' for each neighbour weight alpha",
       subtitle = "Mean over test years, using the best w for each alpha and budget (alpha = 0 = current blend)",
       x = "Monthly budget (share of localities visited)", y = "% more cases prevented") +
  theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank())

# -----------------------------------------------------------------
# 3. Sequential rule (no look-ahead): choose from earlier test years only
#    two-way: w with alpha = 0;  neighbour: alpha and w together
# -----------------------------------------------------------------
pick_seq <- function(dt, label) rbindlist(lapply(yrs[-1], function(y) {
  prior  <- dt[test_year < y, .(prior_pct = mean(pct)), by = .(budget, nb_alpha, blend_weight)]
  chosen <- prior[, .SD[which.max(prior_pct)], by = budget][, .(budget, nb_alpha, blend_weight)]
  merge(chosen, dt[test_year == y, .(budget, nb_alpha, blend_weight, extra, pct)],
        by = c("budget", "nb_alpha", "blend_weight"))[, `:=`(test_year = y, rule = label)]
}))
seq_rows <- rbind(pick_seq(nb[nb_alpha == 0], "Two-way blend (alpha = 0)"),
                  pick_seq(nb, "Neighbour-smoothed blend (alpha chosen)"))
seq_sum <- seq_rows[, .(mean_pct = mean(pct), mean_extra = mean(extra),
                        years_better = paste0(sum(extra > 0), "/", .N)), by = .(rule, budget)][order(budget, rule)]
cat("\nSequential rule (choices from earlier test years only), mean over",
    paste(range(seq_rows$test_year), collapse = "-"), ":\n")
print(dcast(seq_sum, budget ~ rule, value.var = "mean_pct", fun.aggregate = function(x) round(x, 1)))
fwrite(seq_rows, file.path(plot_dir, paste0("rolling_nb_sequential_by_year_2km", suffix, ".csv")))
fwrite(seq_sum,  file.path(plot_dir, paste0("rolling_nb_sequential_summary_2km", suffix, ".csv")))

p_seq <- ggplot(seq_sum, aes(budget, mean_pct, colour = rule)) +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_line(linewidth = 1) + geom_point(size = 2) +
  scale_x_log10(breaks = c(0.0025, 0.01, 0.05, 0.2, 0.5), labels = scales::label_percent(accuracy = 0.01, drop0trailing = TRUE)) +
  scale_colour_manual(values = c("Two-way blend (alpha = 0)" = "#7b3294", "Neighbour-smoothed blend (alpha chosen)" = "#1b9e77")) +
  labs(title = "Sequential rule: settings chosen from earlier test years only (no look-ahead)",
       subtitle = "Mean % more cases prevented than 'Cases last month' over the later test years",
       x = "Monthly budget (share of localities visited)", y = "% more cases prevented", colour = NULL) +
  theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank(), legend.position = "bottom")

# -----------------------------------------------------------------
# Save
# -----------------------------------------------------------------
pdf(file.path(plot_dir, paste0("rolling_nb_2km", suffix, ".pdf")), width = 22, height = 8)
print(p_heat)
invisible(dev.off())
pdf(file.path(plot_dir, paste0("rolling_nb_2km", suffix, "_summary.pdf")), width = 16, height = 6)
print((p_alpha | p_seq))
invisible(dev.off())
print(p_heat); print(p_alpha | p_seq)
cat("Saved to", plot_dir, "\n")