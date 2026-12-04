# =================================================================
# In-sample predicted cases from the All-states locality model,
# and how well different targeting rules capture cases.
#
# Rebuilds the model data exactly as locality_models.R does, then
# computes the linear predictor from posterior means (plug-in, so
# no posterior uncertainty) and the hurdle-model expected count:
#   mu = exp(eta)
#   E[cases] = (1 - p) * mu / (1 - P_NB(0 | mu, size))
# Outputs (in results/locality_models/):
#   All_predictions.csv.gz   one row per locality-month
#   All_capture_curves.csv   pooled: share of cases captured vs share
#                            of all locality-months visited, per rule
#   All_capture_monthly.csv  fixed monthly budget: each month, visit the
#                            top X% of localities by each rule
# =================================================================
library(data.table)

# Same settings as locality_models.R (defaults = original 7 km run):
#   DATA_DIR=$HOME/pixelMalariaBrazil_secrets/twokm  OUT_DIR=$HOME/pixelMalariaBrazil/results/locality_models_2km
data_dir <- Sys.getenv("DATA_DIR", "~/pixelMalariaBrazil_secrets/twokm")
out_dir  <- paste0(sub("/+$", "", Sys.getenv("OUT_DIR", "~/pixelMalariaBrazil/results/locality_models")), "/")
cat("Data:", file.path(data_dir, "merged.csv"), "\nFit and outputs:", out_dir, "\n")
load(paste0(out_dir, "All_locality.RData"))          # -> res
cat("Loaded All fit\n")

# -----------------------------------------------------------------
# 1. Rebuild the All data (same steps as locality_models.R)
# -----------------------------------------------------------------
merged <- fread(file.path(data_dir, "merged.csv"))
merged[, unique_id := as.character(unique_id)]
setorder(merged, unique_id, year, month)
drop_ids <- as.character(fread('~/pixelMalariaBrazil_secrets/dropped_localities_coords.csv')$unique_id)
merged <- merged[!unique_id %in% drop_ids]
if (!"edge_change_lag1" %in% names(merged)) {
  merged[, edge_change := edge_prop - shift(edge_prop, 12), by = unique_id]
  merged[, edge_change_lag1 := shift(edge_change, 1), by = unique_id]
}
merged <- merged[UF_IBGE != 23]
uf_code <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazônas", "14" = "Roraima",
             "15" = "Pará", "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão",
             "51" = "Mato Grosso")
merged[, state_name := uf_code[as.character(UF_IBGE)]]

fixed_vars <- c("primary_prop_lag1", "secondary_prop_lag1",
                "deforestation_change_12mo_period_primary",
                "forest_area_prop", "population", "imp_share_lag1", "protected_prop",
                "garimpo_cases_perc_lag1", "settlement_cases_perc_lag1",
                "rural_cases_perc_lag1", "indigenous_cases_perc_lag1",
                "unpaved_km", "paved_km", "edge_change_lag1")
exclude_vars <- c("imp_share_lag1", "garimpo_cases_perc_lag1", "settlement_cases_perc_lag1",
                  "rural_cases_perc_lag1", "indigenous_cases_perc_lag1")
climate_vars <- c("temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1", "ONI_lag1")

keep <- c("unique_id", "year", "month", "cases", "state_name", fixed_vars, climate_vars)
d <- merged[, ..keep]
rm(merged); gc()
d <- d[complete.cases(d[, c(fixed_vars, climate_vars), with = FALSE])]

# raw primary deforestation (previous month), kept for the deforestation-only targeting rule
d[, defo_raw := primary_prop_lag1]

use_vars <- fixed_vars[vapply(fixed_vars, function(v) sd(d[[v]]) > 0, logical(1))]
use_vars <- setdiff(use_vars, exclude_vars)
d[, (paste0("z_", use_vars)) := lapply(.SD, function(x) as.numeric(scale(x))), .SDcols = use_vars]

ids <- sort(unique(d$unique_id))
d[, loc_idx := match(unique_id, ids)]
amplitude <- (1.193519 - 0.8383214) / 2                  # "All" seasonal curve
d[, month_control_cosine := amplitude * cos(pi / 5 * (month - 8.033213)) + 1.02]

equal_bins <- function(x, n) {
  grid <- seq(min(x), max(x), length.out = n)
  grid[findInterval(x, grid, all.inside = TRUE)]
}
d[, tmax_grouped := equal_bins(temp_c_monthly_max_lag1,      26)]
d[, ptot_grouped := equal_bins(precip_mm_monthly_total_lag1, 26)]
d[, ONI_grouped  := equal_bins(ONI_lag1,                     51)]
cat("Rows:", nrow(d), " Localities:", length(ids), "\n")

# -----------------------------------------------------------------
# 2. Linear predictor from posterior means
# -----------------------------------------------------------------
b   <- setNames(res$summary.fixed$mean, rownames(res$summary.fixed))
eta <- numeric(nrow(d))
for (nm in names(b)) {
  x <- if (nm == "(Intercept)") 1
  else if (startsWith(nm, "factor(year)"))
    as.numeric(d$year == as.integer(sub("factor(year)", "", nm, fixed = TRUE)))
  else if (grepl(":", nm)) { pr <- strsplit(nm, ":", fixed = TRUE)[[1]]; d[[pr[1]]] * d[[pr[2]]] }
  else d[[nm]]
  if (is.null(x)) stop("Fixed-effect term not found in data: ", nm)
  eta <- eta + b[[nm]] * x
}

# binned climate effects: look up each observation's bin (nearest ID, robust to rounding)
re_lookup <- function(name, key) {
  sr <- res$summary.random[[name]]
  o  <- order(sr$ID); id <- sr$ID[o]; m <- sr$mean[o]
  m[findInterval(key, (head(id, -1) + tail(id, -1)) / 2) + 1]
}
eta <- eta + re_lookup("tmax_grouped", d$tmax_grouped) +
             re_lookup("ptot_grouped", d$ptot_grouped) +
             re_lookup("ONI_grouped",  d$ONI_grouped)

# BYM2: the first n rows are the total locality effect
sr_loc <- res$summary.random$loc_idx
if (nrow(sr_loc) != 2 * length(ids)) stop("Unexpected size of loc_idx random effect")
eta <- eta + sr_loc$mean[d$loc_idx]

# -----------------------------------------------------------------
# 3. Hurdle expected count
# -----------------------------------------------------------------
hp   <- res$summary.hyperpar
size <- hp[grep("^size", rownames(hp)), "0.5quant"]
p0   <- hp[grep("zero-probability", rownames(hp)), "0.5quant"]
cat("size =", signif(size, 3), "  zero probability =", signif(p0, 3), "\n")

mu <- exp(eta)
one_minus_P0 <- -expm1(-size * log1p(mu / size))          # 1 - P_NB(0), numerically stable
d[, expected := (1 - p0) * mu / one_minus_P0]

cat("Observed total cases:", sum(d$cases), "  Predicted total:", round(sum(d$expected)), "\n")
cat("Correlation (observed, predicted):", round(cor(d$cases, d$expected), 3), "\n")

fwrite(d[, .(unique_id, state_name, year, month, cases, expected, eta, primary_defo_lag1 = defo_raw)],
       paste0(out_dir, "All_predictions.csv.gz"))

# -----------------------------------------------------------------
# 4. Targeting rules (higher score = visit first)
# -----------------------------------------------------------------
d[, t := year * 12L + month]
d[, cases_lag1 := fifelse(t - shift(t) == 1L, shift(cases), NA_integer_), by = unique_id]

d[, lag_score := fifelse(is.na(cases_lag1), -1, as.numeric(cases_lag1))]
# within-month percentile ranks, used by the weighted rank blend below
d[, pr_lag   := frank(lag_score, ties.method = "average") / .N, by = .(year, month)]
d[, pr_model := frank(expected,  ties.method = "average") / .N, by = .(year, month)]

rules <- list(
  "Model: predicted cases"           = d$expected,
  "Primary deforestation only"       = d$defo_raw,
  "Cases last month"                 = d$lag_score                                    # ties broken at random
)
total_cases <- sum(d$cases)
set.seed(324)

# --- 4a. Pooled: top X% of all locality-months across the whole period ---
shares <- c(0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
capture_pooled <- function(score, label) {
  o  <- order(-score, sample.int(length(score)))       # random tie-breaking
  cs <- cumsum(as.numeric(d$cases[o])) / total_cases
  k  <- pmax(1L, round(shares * length(o)))
  data.table(rule = label, share_visited = shares, share_cases = cs[k])
}
curves <- rbindlist(c(lapply(names(rules), function(r) capture_pooled(rules[[r]], r)),
                      list(data.table(rule = "Random", share_visited = shares, share_cases = shares))))
curves[, lift := round(share_cases / share_visited, 2)]
fwrite(curves, paste0(out_dir, "All_capture_curves.csv"))
cat("\n--- Pooled: share of all cases captured ---\n")
print(dcast(curves, share_visited ~ rule, value.var = "share_cases"))

# --- 4b. Fixed monthly budget: each month, visit the top X% of localities ---
# ASSUMPTION: a visit prevents every case in that locality in that month
# (100% effective). So cases prevented = cases in the visited locality-months.
# This is an upper bound on what a real intervention would achieve.
# Wasted visits ("regret"): visited locality-months that had zero cases.
budgets <- c(0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50)   # share of localities visited each month
d[, n_month := .N, by = .(year, month)]
n_months <- uniqueN(d[, .(year, month)])
monthly_detail <- list()                      # cases prevented in each month, for confidence intervals
budget_metrics <- function(rule_name, b, visited, w = NA_real_) {
  monthly_detail[[length(monthly_detail) + 1]] <<-
    data.table(year = d$year, month = d$month, prev = as.numeric(d$cases) * visited)[
      , .(prevented = sum(prev)), by = .(year, month)][
      , `:=`(rule = rule_name, budget = b, blend_weight = w)]
  prevented <- sum(as.numeric(d$cases[visited]))
  data.table(rule                = rule_name,
             budget              = b,
             visits_per_month    = round(sum(visited) / n_months),
             cases_prevented     = prevented,
             cases_prevented_per_year = round(prevented / (n_months / 12)),
             share_cases         = prevented / total_cases,
             cases_per_visit     = prevented / sum(visited),
             wasted_visits       = sum(visited & d$cases == 0),
             wasted_visits_per_year = round(sum(visited & d$cases == 0) / (n_months / 12)),
             share_visits_wasted = sum(visited & d$cases == 0) / sum(visited),
             # share of visited localities that had at least one case the previous month
             share_visited_cases_last_month = mean(d$lag_score[visited] > 0))
}
monthly <- rbindlist(lapply(names(rules), function(r) {
  d[, score_tmp := rules[[r]]]
  d[, rank_tmp := frank(-score_tmp, ties.method = "random"), by = .(year, month)]
  rbindlist(lapply(budgets, function(b) budget_metrics(r, b, d$rank_tmp <= ceiling(b * d$n_month))))
}))

# combined: split budget. Half the visits go to the top localities by last month's cases,
# the other half to the highest model predictions among the localities not yet chosen.
d[, rank_lag := frank(-lag_score, ties.method = "random"), by = .(year, month)]
monthly <- rbind(monthly, rbindlist(lapply(budgets, function(b) {
  d[, k_total := ceiling(b * n_month)]
  d[, k_lag   := ceiling(k_total / 2)]
  d[, first_half := rank_lag <= k_lag]
  d[, rank_rest := frank(-fifelse(first_half, -Inf, expected), ties.method = "random"), by = .(year, month)]
  budget_metrics("Split budget: half last month, half model", b,
                 d$first_half | d$rank_rest <= (d$k_total - d$k_lag))
})))
d[, c("rank_lag", "k_total", "k_lag", "first_half", "rank_rest") := NULL]

# combined: weighted rank blend, sweeping the weight w on last month's cases
#   score = w * (percentile rank of last month's cases) + (1 - w) * (percentile rank of model prediction)
#   w = 1 is last month only (ties at random), w = 0 is the model only
blend_weights <- seq(0, 1, by = 0.1)
sweep <- rbindlist(lapply(blend_weights, function(w) {
  d[, score_tmp := w * pr_lag + (1 - w) * pr_model]
  d[, rank_tmp := frank(-score_tmp, ties.method = "random"), by = .(year, month)]
  rbindlist(lapply(budgets, function(b)
    budget_metrics(sprintf("Rank blend (w = %.1f)", w), b, d$rank_tmp <= ceiling(b * d$n_month), w)))[, blend_weight := w]
}))
monthly[, blend_weight := NA_real_]
monthly <- rbind(monthly, sweep)
d[, c("score_tmp", "rank_tmp") := NULL]
monthly <- rbind(monthly,
                 data.table(rule = "Random", budget = budgets,
                            visits_per_month = monthly[rule == names(rules)[1], visits_per_month],
                            cases_prevented = round(budgets * total_cases),
                            cases_prevented_per_year = round(budgets * total_cases / (n_months / 12)),
                            share_cases = budgets,
                            cases_per_visit = total_cases / nrow(d),
                            wasted_visits = round(monthly[rule == names(rules)[1], visits_per_month] *
                                                  n_months * mean(d$cases == 0)),
                            wasted_visits_per_year = round(monthly[rule == names(rules)[1], visits_per_month] *
                                                           12 * mean(d$cases == 0)),
                            share_visits_wasted = mean(d$cases == 0),
                            share_visited_cases_last_month = mean(d$lag_score > 0),
                            blend_weight = NA_real_))
monthly[, `:=`(share_cases = round(share_cases, 4), cases_per_visit = round(cases_per_visit, 2),
               share_visits_wasted = round(share_visits_wasted, 4))]
fwrite(monthly, paste0(out_dir, "All_capture_monthly.csv"))
fwrite(rbindlist(monthly_detail), paste0(out_dir, "All_capture_by_month.csv"))   # per calendar month, for CIs
cat("\nTotal cases:", total_cases, " over", n_months, "months\n")
cat("\n--- Fixed monthly budget: cases prevented per year (assuming visits prevent all cases) ---\n")
print(dcast(monthly, budget + visits_per_month ~ rule, value.var = "cases_prevented_per_year"))
cat("\n--- Fixed monthly budget: share of all cases prevented ---\n")
print(dcast(monthly, budget + visits_per_month ~ rule, value.var = "share_cases"))
cat("\n--- Fixed monthly budget: share of visits wasted (locality had zero cases that month) ---\n")
print(dcast(monthly, budget + visits_per_month ~ rule, value.var = "share_visits_wasted"))
cat("Done\n")
