# NEIGHBOUR VARIANT, 4-WEEK WINDOWS (cases within 10 km over the last 4 weeks, and the change from the 4 weeks before; file
# neighbour_features_10km_4wk.csv.gz from neighbour_features.py --weekly --window 4). Otherwise as (copy of cluster/zinb2/predict_holdout_weekly_zinb2.R): adds nb10_log_lag1 and nb10_change, cases in the localities within 10 km
# last period and their change (DATA_DIR/neighbour_features_10km_4wk.csv.gz, pipeline/neighbours/neighbour_features.py),
# as standardized fixed effects next to the mining terms. Otherwise unchanged.
# ZINB2 VARIANT (copy of cluster/weekly/predict_holdout_weekly.R): family zeroinflatednbinomial2, whose chance of a structural zero falls as the
# expected count rises, p0 = 1 - (mu / (1 + mu))^alpha, instead of one p0 for every locality (zeroinflatednbinomial0).
# Y is then 0 with probability p0, else NB(mu, size) (zeros possible), so E[Y] = mu * (mu / (1 + mu))^alpha.
# =================================================================
# WEEKLY hold-out predictions of the weekly All-states INLA fit (locality_models_weekly.R), as
# cluster/predict_holdout.R does for the monthly fit: the test epi year is never seen by the fit.
#
#   DATA_DIR  = folder with merged.csv.gz and mining_features.csv.gz (same data as the fit)
#   OUT_DIR   = folder with the fit (All_fit_summary.rds, All_prep.rds)
#   TEST_YEAR = epi year to predict (default 2024)
#
# Writes OUT_DIR/holdout_<TEST_YEAR>/All_predictions.csv.gz:
#   unique_id, state_name, year, week, cases, cases_lag1, expected, eta     <- holds case counts: keep local
# Same steps as the monthly script: training means/SDs and climate grids, last training year's year effect
# (shifts every locality equally, so no ranking changes), last week's cases from the observed series.
# Targeting scores are left to dl/weekly/compare_weekly.py, which scores INLA and the transformer together.
# =================================================================
library(data.table)

data_dir  <- Sys.getenv("DATA_DIR", "~/pixelMalariaBrazil_secrets/twokm_weekly")
out_dir   <- paste0(sub("/+$", "", Sys.getenv("OUT_DIR", "~/pixelMalariaBrazil/results/weekly/holdout_2km/train2023")), "/")
test_year <- as.integer(Sys.getenv("TEST_YEAR", "2024"))
hold_dir  <- paste0(out_dir, "holdout_", test_year, "/")
dir.create(hold_dir, recursive = TRUE, showWarnings = FALSE)

fit  <- readRDS(paste0(out_dir, "All_fit_summary.rds"))
prep <- readRDS(paste0(out_dir, "All_prep.rds"))
if (test_year <= prep$train_end) stop("TEST_YEAR must be after the training years (<= ", prep$train_end, ")")
cat("Fit trained on epi years up to", prep$train_end, "; testing on", test_year, "\n")

# -----------------------------------------------------------------
# 1. Rebuild the inputs exactly as in the fit, from the full series
# -----------------------------------------------------------------
raw_cols <- c("unique_id", "year", "week", "cases", "UF_IBGE", setdiff(prep$fixed_vars, c("edge_change_lag1", "mine_map_w10", "mine_alerta_w10", "nb10_log_lag1", "nb10_change")),
              "edge_prop", prep$climate_vars)
merged <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "merged.csv.gz")))), select = raw_cols)
merged <- merged[year >= test_year - 2]                    # 52-week lags and edge change need at most two years back
merged[, unique_id := as.character(unique_id)]
mv <- grep("^mine_", prep$fixed_vars, value = TRUE)
mf <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "mining_features.csv.gz")))),
            select = c("unique_id", "year", "week", mv))[year >= test_year - 2]
mf[, unique_id := as.character(unique_id)]
merged <- merge(merged, mf, by = c("unique_id", "year", "week"), all.x = TRUE); rm(mf)
for (v in mv) set(merged, which(is.na(merged[[v]])), v, 0)
nf <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "neighbour_features_10km_4wk.csv.gz")))),
            select = c("unique_id", "year", "week", "nb10_log_lag1", "nb10_change"))[year >= test_year - 2]
nf[, unique_id := as.character(unique_id)]
merged[, unique_id := as.character(unique_id)]
merged <- merge(merged, nf, by = c("unique_id", "year", "week"), all.x = TRUE); rm(nf)
cat("Neighbour terms: nb10_log_lag1, nb10_change\n")

drop_ids <- as.character(fread("~/pixelMalariaBrazil_secrets/dropped_localities_coords.csv")$unique_id)
merged <- merged[!unique_id %in% drop_ids & UF_IBGE != 23]
uf_code <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazônas", "14" = "Roraima", "15" = "Pará", "16" = "Amapá",
             "17" = "Tocantins", "21" = "Maranhão", "51" = "Mato Grosso")
merged[, state_name := uf_code[as.character(UF_IBGE)]]

wk <- unique(merged[, .(year, week)])[order(year, week)][, t := .I]
merged <- merge(merged, wk, by = c("year", "week"))
setorder(merged, unique_id, t)
merged[, edge_change_lag1 := shift(edge_prop - shift(edge_prop, 52L), 1L), by = unique_id]
merged[, `:=`(ok1  = (t - shift(t, 1L))  == 1L,
              ok52 = (t - shift(t, 52L)) == 52L,
              cases_lag1 = shift(cases, 1L),
              m52  = frollmean(shift(cases, 1L), n = 52L, align = "right")), by = unique_id]
merged[, `:=`(log_cases_lag1 = fifelse(ok1  %in% TRUE, log1p(cases_lag1), NA_real_),
              log_cases_m52  = fifelse(ok52 %in% TRUE, log1p(m52), NA_real_),
              zero_lag1      = fifelse(ok1  %in% TRUE, as.numeric(cases_lag1 == 0), NA_real_))]

keep <- c("unique_id", "state_name", "year", "week", "cases", "cases_lag1", prep$fixed_vars, prep$climate_vars, prep$lag_vars)
d <- merged[year == test_year, ..keep]; rm(merged); gc()
d <- d[complete.cases(d[, c(prep$fixed_vars, prep$climate_vars, prep$lag_vars), with = FALSE])]
cat("Test rows:", nrow(d), " Localities:", uniqueN(d$unique_id), " Weeks:", uniqueN(d$week), "\n")

for (i in seq_len(nrow(prep$scale_info))) {
  v <- prep$scale_info$var[i]
  set(d, j = paste0("z_", v), value = (d[[v]] - prep$scale_info$mean[i]) / prep$scale_info$sd[i])
}
d[, loc_idx := match(unique_id, prep$ids)]
n_new <- d[is.na(loc_idx), uniqueN(unique_id)]
if (n_new) cat("Note:", n_new, "localities not in the training data get a locality effect of 0\n")

week_to_month <- function(week) (week - 0.5) * 12 / (365.2425 / 7) + 0.5
d[, month_control_cosine := (1.193519 - 0.8383214) / 2 * cos(pi / 5 * (week_to_month(week) - 8.033213)) + 1.02]

bin_with <- function(x, grid) grid[findInterval(x, grid, all.inside = TRUE)]
d[, tmax_grouped := bin_with(temp_c_weekly_max_lag2,      prep$tmax_grid)]
d[, ptot_grouped := bin_with(precip_mm_weekly_total_lag2, prep$ptot_grid)]
d[, ONI_grouped  := bin_with(ONI_lag1,                    prep$ONI_grid)]

# -----------------------------------------------------------------
# 2. Linear predictor from posterior means, hurdle expected count
# -----------------------------------------------------------------
b <- setNames(fit$summary.fixed$mean, rownames(fit$summary.fixed))
year_fe <- pmin(d$year, prep$train_end)
eta <- numeric(nrow(d))
for (nm in names(b)) {
  x <- if (nm == "(Intercept)") 1
  else if (startsWith(nm, "factor(year)")) as.numeric(year_fe == as.integer(sub("factor(year)", "", nm, fixed = TRUE)))
  else if (grepl(":", nm)) { pr <- strsplit(nm, ":", fixed = TRUE)[[1]]; d[[pr[1]]] * d[[pr[2]]] }
  else d[[nm]]
  if (is.null(x)) stop("Fixed-effect term not found in data: ", nm)
  eta <- eta + b[[nm]] * x
}
re_lookup <- function(name, key) {
  sr <- fit$summary.random[[name]]; o <- order(sr$ID); id <- sr$ID[o]; m <- sr$mean[o]
  m[findInterval(key, (head(id, -1) + tail(id, -1)) / 2) + 1]
}
for (re in c("tmax_grouped", "ptot_grouped", "ONI_grouped")) eta <- eta + re_lookup(re, d[[re]])
sr_loc <- fit$summary.random$loc_idx
if (nrow(sr_loc) != 2 * length(prep$ids)) stop("Unexpected size of loc_idx random effect")
eta <- eta + fifelse(is.na(d$loc_idx), 0, sr_loc$mean[pmax(d$loc_idx, 1L)])
d[, eta := eta]

hp   <- fit$summary.hyperpar
size  <- hp[grep("^size", rownames(hp)), "0.5quant"]
alpha <- hp[grep("alpha", rownames(hp)), "0.5quant"]
mu    <- exp(d$eta)
d[, expected := mu * (mu / (1 + mu))^alpha]                  # zeroinflatednbinomial2 mean
cat("Observed cases in", test_year, ":", sum(d$cases), "  Predicted:", round(sum(d$expected)), "\n")
cat("Correlation (observed, predicted):", round(cor(d$cases, d$expected), 3), "\n")
fwrite(d[, .(unique_id, state_name, year, week, cases, cases_lag1, expected, eta)], paste0(hold_dir, "All_predictions.csv.gz"))
cat("Wrote", paste0(hold_dir, "All_predictions.csv.gz"), "\n")
