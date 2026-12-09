# NEIGHBOUR VARIANT (copy of cluster/zinb2/predict_holdout_zinb2.R): adds nb10_log_lag1 and nb10_change, cases in the localities within 10 km
# last period and their change (DATA_DIR/neighbour_features_10km.csv.gz, pipeline/neighbours/neighbour_features.py),
# as standardized fixed effects next to the mining terms. Otherwise unchanged.
# ZINB2 VARIANT (copy of cluster/predict_holdout.R): family zeroinflatednbinomial2, whose chance of a structural zero falls as the
# expected count rises, p0 = 1 - (mu / (1 + mu))^alpha, instead of one p0 for every locality (zeroinflatednbinomial0).
# Y is then 0 with probability p0, else NB(mu, size) (zeros possible), so E[Y] = mu * (mu / (1 + mu))^alpha.
# =================================================================
# OUT-OF-SAMPLE test of the All-states model.
# Uses an All fit trained on years <= TRAIN_END_YEAR (run locality_models.R
# with TRAIN_END_YEAR set) and predicts a later TEST_YEAR it has never seen.
# Then runs the same targeting comparison as predict_All.R on that year only.
#
#   DATA_DIR  = folder with merged.csv            (same data as the fit)
#   OUT_DIR   = folder with the hold-out fit      (All_locality.RData, All_prep.rds)
#   TEST_YEAR = year to predict (default 2024)
#   MAP_BUDGETS = budgets for which to save which localities were visited
#                 (comma-separated, default "0.05")
# Outputs go to OUT_DIR/holdout_<TEST_YEAR>/ with the same file names as
# predict_All.R, so plot_capture.R can be pointed at that folder.
# Additional output (new; nothing else changes):
#   All_visited<suffix>.csv.gz  one row per locality-month x MAP_BUDGETS budget,
#     with cases, last month's cases, prediction, and a 0/1 column per rule
#     saying whether that locality was visited that month:
#     last_month, model, defo, split, w0.0 ... w1.0 (rank blend weight)
#   All_capture_monthly_nb<suffix>.csv and All_capture_by_month_nb<suffix>.csv:
#     neighbour-smoothed blend. Last month's cases are smoothed with the
#     neighbours' cases last month,  smoothed = own + alpha * sum(neighbours),
#     then blended with the model:  w * rank(smoothed) + (1 - w) * rank(model).
#     One row per alpha x w x budget (alpha = 0 is the usual blend).
#   NB_K      = neighbours per locality (symmetric k-nearest, as in the model graph; default 6)
#   NB_ALPHAS = alphas to try (comma-separated, default "0,0.25,0.5,1,2")
#
# Notes
# - Covariates are standardized with the TRAINING means/SDs and binned
#   with the TRAINING climate grids (values outside are put in the edge bins).
# - The test year has no year effect; the last training year's is used.
#   This shifts every locality equally, so it does not change any ranking.
# - Last month's cases come from the real data (known in real time), so
#   January uses December of the previous year.
# =================================================================
library(data.table)

data_dir  <- Sys.getenv("DATA_DIR", "~/pixelMalariaBrazil_secrets/twokm")
out_dir   <- paste0(sub("/+$", "", Sys.getenv("OUT_DIR")), "/")
test_year <- as.integer(Sys.getenv("TEST_YEAR", "2024"))
map_budgets <- as.numeric(strsplit(Sys.getenv("MAP_BUDGETS", "0.05"), ",")[[1]])
if (out_dir == "/") stop("Set OUT_DIR to the folder with the hold-out fit")
# INSAMPLE=1: predict a year the fit was trained on (e.g. the full fit, for targeting),
# using that year's own effect. Outputs go to OUT_DIR/insample_<TEST_YEAR>/ instead.
insample <- Sys.getenv("INSAMPLE") == "1"
hold_dir <- paste0(out_dir, if (insample) "insample_" else "holdout_", test_year, "/")
dir.create(hold_dir, recursive = TRUE, showWarnings = FALSE)

load(paste0(out_dir, "All_locality.RData"))           # -> res
prep <- readRDS(paste0(out_dir, "All_prep.rds"))
if (!insample) {
  if (is.na(prep$train_end)) stop("This fit was not a hold-out fit (TRAIN_END_YEAR was not set); use INSAMPLE=1")
  if (test_year <= prep$train_end) stop("TEST_YEAR must be after the training years (<= ", prep$train_end, ")")
} else if (!is.na(prep$train_end) && test_year > prep$train_end) stop("INSAMPLE=1 but ", test_year, " was not in the fit")
if (insample) cat("IN-SAMPLE prediction: the fit was trained on", test_year, "\n")
cat("Data:", file.path(data_dir, "merged.csv"), "\nFit trained on years up to", prep$train_end,
    "\nTesting on", test_year, "\nOutputs:", hold_dir, "\n")

# -----------------------------------------------------------------
# 1. Rebuild the data (same steps as locality_models.R), all years for the lags
# -----------------------------------------------------------------
merged <- fread(file.path(data_dir, "merged.csv"))
if (any(startsWith(prep$fixed_vars, "mine_"))) {              # a MINING=1 fit: add its mining terms
  mv <- grep("^mine_", prep$fixed_vars, value = TRUE)
  mf <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "mining_features.csv.gz")))), select = c("unique_id", "year", "month", mv))
  mf[, unique_id := as.character(unique_id)]
  merged[, unique_id := as.character(unique_id)]
  merged <- merge(merged, mf, by = c("unique_id", "year", "month"), all.x = TRUE)
  for (v in mv) set(merged, which(is.na(merged[[v]])), v, 0)
  cat("Mining terms:", paste(mv, collapse = ", "), "\n")
}
if ("nb10_log_lag1" %in% prep$fixed_vars) {
  nf <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "neighbour_features_10km.csv.gz")))),
              select = c("unique_id", "year", "month", "nb10_log_lag1", "nb10_change"))
  nf[, unique_id := as.character(unique_id)]
  merged[, unique_id := as.character(unique_id)]
  merged <- merge(merged, nf, by = c("unique_id", "year", "month"), all.x = TRUE); rm(nf)
  cat("Neighbour terms: nb10_log_lag1, nb10_change\n")
}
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

# last month's cases from the full series (known in real time)
merged[, t := year * 12L + month]
merged[, cases_lag1 := fifelse(t - shift(t) == 1L, shift(cases), NA_integer_), by = unique_id]

# forecasting fits (CASE_LAGS=1 in locality_models.R): rebuild the case-lag terms exactly
# as in the fit, from the full series, so the test year uses the observed earlier months
case_lags <- isTRUE(prep$case_lags)
lag_vars  <- if (case_lags) prep$lag_vars else character()
if (case_lags) {
  cat("Case-lag fit", if (isTRUE(prep$lags_only)) "(lags only)", ": building", paste(lag_vars, collapse = ", "), "\n")
  setorder(merged, unique_id, t)
  merged[, `:=`(ok1  = (t - shift(t, 1L))  == 1L,
                ok12 = (t - shift(t, 12L)) == 12L,
                m12  = frollmean(shift(cases, 1L), n = 12L, align = "right")), by = unique_id]
  merged[, `:=`(log_cases_lag1 = fifelse(ok1  %in% TRUE, log1p(cases_lag1), NA_real_),
                log_cases_m12  = fifelse(ok12 %in% TRUE, log1p(m12), NA_real_),
                zero_lag1      = fifelse(ok1  %in% TRUE, as.numeric(cases_lag1 == 0), NA_real_))]
  merged[, c("ok1", "ok12", "m12") := NULL]
}

fixed_vars   <- prep$fixed_vars
climate_vars <- prep$climate_vars
keep <- c("unique_id", "year", "month", "t", "cases", "cases_lag1", "state_name", fixed_vars, climate_vars, lag_vars)
d <- merged[, ..keep]
# transmission tier of each locality, from cases in the 3 years before the test year
# (known at the time of targeting). High = top 25% of localities by those cases; Low = the rest.
tier_share <- as.numeric(Sys.getenv("TIER_SHARE", "0.25"))
prior <- merged[year %in% (test_year - 3):(test_year - 1), .(prior_cases = sum(cases)), by = unique_id]
q_hi  <- quantile(prior$prior_cases, 1 - tier_share, names = FALSE)
prior[, tier := fifelse(prior_cases > q_hi | (q_hi == 0 & prior_cases > 0), "High", "Low")]
cat(sprintf("Transmission tiers (cases in %d-%d): High = more than %s cases (%d localities), Low = the rest (%d localities)\n",
            test_year - 3, test_year - 1, format(q_hi), prior[tier == "High", .N], prior[tier == "Low", .N]))
rm(merged); gc()
d <- d[complete.cases(d[, c(fixed_vars, climate_vars, lag_vars), with = FALSE])]
d <- d[year == test_year]
if (nrow(d) == 0) stop("No rows with complete covariates in ", test_year)
cat("Test rows:", nrow(d), " Localities:", uniqueN(d$unique_id), "\n")

d[, defo_raw := primary_prop_lag1]

# standardize with the TRAINING means and SDs
for (i in seq_len(nrow(prep$scale_info))) {
  v <- prep$scale_info$var[i]
  set(d, j = paste0("z_", v), value = (d[[v]] - prep$scale_info$mean[i]) / prep$scale_info$sd[i])
}

d[, loc_idx := match(unique_id, prep$ids)]
n_new <- d[is.na(loc_idx), uniqueN(unique_id)]
if (n_new) cat("Note:", n_new, "localities not in the training data get a locality effect of 0\n")

amplitude <- (1.193519 - 0.8383214) / 2                  # "All" seasonal curve
d[, month_control_cosine := amplitude * cos(pi / 5 * (month - 8.033213)) + 1.02]

# bin climate with the TRAINING grids (same rule as the fit; out-of-range values go to the edge bins)
bin_with <- function(x, grid) grid[findInterval(x, grid, all.inside = TRUE)]
d[, tmax_grouped := bin_with(temp_c_monthly_max_lag1,      prep$tmax_grid)]
d[, ptot_grouped := bin_with(precip_mm_monthly_total_lag1, prep$ptot_grid)]
d[, ONI_grouped  := bin_with(ONI_lag1,                     prep$ONI_grid)]
for (v in c("temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1", "ONI_lag1")) {
  g <- prep[[c(temp_c_monthly_max_lag1 = "tmax_grid", precip_mm_monthly_total_lag1 = "ptot_grid", ONI_lag1 = "ONI_grid")[v]]]
  out <- mean(d[[v]] < min(g) | d[[v]] > max(g))
  if (out > 0) cat(sprintf("Note: %.1f%% of %s values are outside the training range (edge bins used)\n", 100 * out, v))
}

# -----------------------------------------------------------------
# 2. Linear predictor from posterior means
# -----------------------------------------------------------------
b   <- setNames(res$summary.fixed$mean, rownames(res$summary.fixed))
year_fe <- if (insample) d$year else pmin(d$year, prep$train_end)   # hold-out: last training year's effect
eta <- numeric(nrow(d))
# per-term pieces of eta (log scale), saved to All_contributions.csv.gz: c_<term> = coefficient x value,
# x_<term> = the value it multiplies (standardized z for z_ terms). Year dummies are summed into c_year.
contrib <- list(); xval <- list(); contrib$c_year <- numeric(nrow(d))
for (nm in names(b)) {
  x <- if (nm == "(Intercept)") 1
  else if (startsWith(nm, "factor(year)"))
    as.numeric(year_fe == as.integer(sub("factor(year)", "", nm, fixed = TRUE)))
  else if (grepl(":", nm)) { pr <- strsplit(nm, ":", fixed = TRUE)[[1]]; d[[pr[1]]] * d[[pr[2]]] }
  else d[[nm]]
  if (is.null(x)) stop("Fixed-effect term not found in data: ", nm)
  eta <- eta + b[[nm]] * x
  if (startsWith(nm, "factor(year)")) contrib$c_year <- contrib$c_year + b[[nm]] * x
  else { contrib[[paste0("c_", nm)]] <- b[[nm]] * x + numeric(nrow(d)); if (nm != "(Intercept)") xval[[paste0("x_", nm)]] <- x }
}
re_lookup <- function(name, key) {
  sr <- res$summary.random[[name]]
  o  <- order(sr$ID); id <- sr$ID[o]; m <- sr$mean[o]
  m[findInterval(key, (head(id, -1) + tail(id, -1)) / 2) + 1]
}
# binned climate effects (absent in the LAGS_ONLY fit)
for (re in intersect(c("tmax_grouped", "ptot_grouped", "ONI_grouped"), names(res$summary.random))) {
  contrib[[paste0("c_", re)]] <- re_lookup(re, d[[re]])
  eta <- eta + contrib[[paste0("c_", re)]]
}
sr_loc <- res$summary.random$loc_idx
if (nrow(sr_loc) != 2 * length(prep$ids)) stop("Unexpected size of loc_idx random effect")
contrib$c_locality <- fifelse(is.na(d$loc_idx), 0, sr_loc$mean[pmax(d$loc_idx, 1L)])
eta <- eta + contrib$c_locality
cb <- as.data.table(contrib)
if (max(abs(rowSums(cb) - eta)) > 1e-8) stop("Contributions do not add up to eta")
fwrite(cbind(d[, .(unique_id, year, month)], cb, as.data.table(xval),
             d[, .(temp_c_monthly_max_lag1, precip_mm_monthly_total_lag1, ONI_lag1)]),
       paste0(hold_dir, "All_contributions.csv.gz"))
rm(cb)

# -----------------------------------------------------------------
# 3. Hurdle expected count
# -----------------------------------------------------------------
hp   <- res$summary.hyperpar
size  <- hp[grep("^size", rownames(hp)), "0.5quant"]
alpha <- hp[grep("alpha", rownames(hp)), "0.5quant"]
mu <- exp(eta)
d[, expected := mu * (mu / (1 + mu))^alpha]                  # zeroinflatednbinomial2 mean
cat("Observed cases in", test_year, ":", sum(d$cases), "  Predicted:", round(sum(d$expected)), "\n")
cat("Correlation (observed, predicted):", round(cor(d$cases, d$expected), 3), "\n")
fwrite(d[, .(unique_id, state_name, year, month, cases, expected, eta, primary_defo_lag1 = defo_raw)],
       paste0(hold_dir, "All_predictions.csv.gz"))

# -----------------------------------------------------------------
# 4. Targeting rules (higher score = visit first)
# -----------------------------------------------------------------

run_targeting <- function(d, suffix = "", label = "all localities") {
  cat("\n================ Targeting:", label, "(", uniqueN(d$unique_id), "localities ) ================\n")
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
  fwrite(curves, paste0(hold_dir, "All_capture_curves", suffix, ".csv"))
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
  # which localities each rule visited, for the budgets in MAP_BUDGETS (for maps)
  rule_key <- c("Model: predicted cases" = "model", "Primary deforestation only" = "defo",
                "Cases last month" = "last_month", "Split budget: half last month, half model" = "split")
  visit_flags <- setNames(lapply(map_budgets, function(x) list()), as.character(map_budgets))
  budget_metrics <- function(rule_name, b, visited, w = NA_real_) {
    if (any(abs(b - map_budgets) < 1e-9)) {
      bk  <- as.character(map_budgets[which.min(abs(b - map_budgets))])
      key <- if (!is.na(w)) sprintf("w%.1f", w) else rule_key[[rule_name]]
      visit_flags[[bk]][[key]] <<- as.integer(visited)
    }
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
  fwrite(monthly, paste0(hold_dir, "All_capture_monthly", suffix, ".csv"))
  fwrite(rbindlist(monthly_detail), paste0(hold_dir, "All_capture_by_month", suffix, ".csv"))   # per calendar month, for CIs
  # new: which localities were visited, per rule, at the MAP_BUDGETS budgets
  vis <- rbindlist(lapply(names(visit_flags), function(bk)
    cbind(d[, .(unique_id, year, month, cases, cases_lag1, expected)],
          budget = as.numeric(bk), as.data.table(visit_flags[[bk]]))), use.names = TRUE)
  fwrite(vis, paste0(hold_dir, "All_visited", suffix, ".csv.gz"))
  cat("\nTotal cases:", total_cases, " over", n_months, "months\n")
  cat("\n--- Fixed monthly budget: cases prevented per year (assuming visits prevent all cases) ---\n")
  print(dcast(monthly, budget + visits_per_month ~ rule, value.var = "cases_prevented_per_year"))
  cat("\n--- Fixed monthly budget: share of all cases prevented ---\n")
  print(dcast(monthly, budget + visits_per_month ~ rule, value.var = "share_cases"))
  cat("\n--- Fixed monthly budget: share of visits wasted (locality had zero cases that month) ---\n")
  print(dcast(monthly, budget + visits_per_month ~ rule, value.var = "share_visits_wasted"))

  # --- new: neighbour-smoothed blend (separate files; runs after everything above,
  #     so it does not change any of the results above) ---
  if ("nb_lag" %in% names(d) && length(nb_alphas)) {
    nb_rows <- list(); nb_detail <- list()
    for (a in nb_alphas) {
      d[, sm_score := lag_score + a * nb_lag]
      d[, pr_sm := frank(sm_score, ties.method = "average") / .N, by = .(year, month)]
      for (w in blend_weights) {
        d[, score_tmp := w * pr_sm + (1 - w) * pr_model]
        d[, rank_tmp := frank(-score_tmp, ties.method = "random"), by = .(year, month)]
        for (b in budgets) {
          visited <- d$rank_tmp <= ceiling(b * d$n_month)
          prevented <- sum(as.numeric(d$cases[visited]))
          nb_detail[[length(nb_detail) + 1]] <-
            data.table(year = d$year, month = d$month, prev = as.numeric(d$cases) * visited)[
              , .(prevented = sum(prev)), by = .(year, month)][, `:=`(nb_alpha = a, blend_weight = w, budget = b)]
          nb_rows[[length(nb_rows) + 1]] <- data.table(
            rule = sprintf("Neighbour blend (alpha = %g, w = %.1f)", a, w), nb_alpha = a, blend_weight = w,
            budget = b, visits_per_month = round(sum(visited) / n_months),
            cases_prevented = prevented, cases_prevented_per_year = round(prevented / (n_months / 12)),
            share_cases = round(prevented / total_cases, 4),
            wasted_visits = sum(visited & d$cases == 0),
            share_visits_wasted = round(sum(visited & d$cases == 0) / sum(visited), 4),
            share_visited_cases_last_month = mean(d$lag_score[visited] > 0),
            share_visited_nb_cases_last_month = mean(d$nb_lag[visited] > 0))
        }
      }
    }
    d[, c("sm_score", "pr_sm", "score_tmp", "rank_tmp") := NULL]
    nb_out <- rbindlist(nb_rows)
    fwrite(nb_out, paste0(hold_dir, "All_capture_monthly_nb", suffix, ".csv"))
    fwrite(rbindlist(nb_detail), paste0(hold_dir, "All_capture_by_month_nb", suffix, ".csv"))
    cat("\n--- Neighbour-smoothed blend: best alpha and w per budget (cases prevented per year) ---\n")
    print(nb_out[, .SD[which.max(cases_prevented)], by = budget][
      , .(budget, nb_alpha, blend_weight, cases_prevented_per_year, share_visits_wasted)])
  }
  invisible(monthly)
}

# -----------------------------------------------------------------
# Neighbours' cases last month (known in real time), for the neighbour-smoothed blend.
# Neighbours = symmetric k-nearest localities, built the same way as the model's graph.
# -----------------------------------------------------------------
nb_k      <- as.integer(Sys.getenv("NB_K", "6"))
nb_alphas <- as.numeric(strsplit(Sys.getenv("NB_ALPHAS", "0,0.25,0.5,1,2"), ",")[[1]])
if (length(nb_alphas)) {
  suppressPackageStartupMessages({ library(sf); library(spdep); library(Matrix) })
  locs_nb <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)
  locs_nb$unique_id <- as.character(locs_nb$unique_id)
  nb_ids <- sort(unique(d$unique_id))
  miss <- setdiff(nb_ids, locs_nb$unique_id)
  if (length(miss)) stop(length(miss), " localities not in the shapefile, e.g. ", paste(head(miss), collapse = ", "))
  pts <- st_transform(locs_nb[match(nb_ids, locs_nb$unique_id), ], 5880)
  nb  <- make.sym.nb(knn2nb(knearneigh(st_coordinates(pts), k = nb_k)))
  W   <- sparseMatrix(i = rep(seq_along(nb), lengths(nb)), j = unlist(nb), x = 1,
                      dims = c(length(nb_ids), length(nb_ids)))
  d[, nb_pos := match(unique_id, nb_ids)]
  d[, own0 := fifelse(is.na(cases_lag1), 0, as.numeric(cases_lag1))]
  d[, nb_lag := { v <- numeric(length(nb_ids)); v[nb_pos] <- own0; as.numeric(W %*% v)[nb_pos] }, by = .(year, month)]
  d[, c("nb_pos", "own0") := NULL]
  cat(sprintf("Neighbours: k = %d (symmetric), mean %.1f per locality; alphas: %s\n",
              nb_k, mean(lengths(nb)), paste(nb_alphas, collapse = ", ")))
  rm(locs_nb, pts); gc()
}

# all localities, then each transmission tier separately (budget = share of that tier's localities)
d <- merge(d, prior[, .(unique_id, tier, prior_cases)], by = "unique_id", all.x = TRUE)
d[is.na(tier), `:=`(tier = "Low", prior_cases = 0)]
setorder(d, unique_id, year, month)
fwrite(unique(d[, .(unique_id, state_name, tier, prior_cases)]), paste0(hold_dir, "transmission_tiers.csv"))
run_targeting(copy(d))
run_targeting(d[tier == "High"], "_high", "high-transmission localities")
run_targeting(d[tier == "Low"],  "_low",  "low-transmission localities")
cat("Done\n")
