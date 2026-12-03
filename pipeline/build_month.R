# =================================================================
# Builds the model data for predicting one month, from the history plus the pulled months.
#
#   Rscript pipeline/build_month.R 2025-03
#
# To predict month t it needs, for every month after the history ends up to t-1, the folder
#   <out_dir>/<YYYY-MM>/ with era5.csv, oni.csv, alerta.csv (pull_*.py) and cases from the latest
#   build_cases.R run (the newest cases.csv up to t-1 is used, so nowcast values replace older ones).
# Writes <out_dir>/<t>/model_data/merged.csv: the last 3 years of history plus the new months, in the
# columns of the original merged.csv, with the target month's cases left empty. Lags follow
# src/data/1_merge.R; yearly layers (population, forest, edge, roads, protected areas) are carried
# forward from each locality's latest row. Mining area is added as mining_prop when pulled.
#
# Then predict with the saved fit, e.g. on the cluster:
#   DATA_DIR=<out_dir>/<t>/model_data TEST_YEAR=<year> OUT_DIR=<fit dir> Rscript cluster/predict_holdout.R
# (predict_holdout.R scores against observed cases; the target month has none, so it needs a
#  forecast-only mode that skips scoring before it can run on these files.)
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(yaml) })

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) || !grepl("^\\d{4}-\\d{2}$", args[1])) stop("Usage: Rscript pipeline/build_month.R YYYY-MM")
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
cfg  <- read_yaml(Sys.getenv("PIPELINE_CONFIG", file.path(here, "config.yml"))); out_dir <- path.expand(cfg$out_dir)
ty <- as.integer(substr(args[1], 1, 4)); tm <- as.integer(substr(args[1], 6, 7)); tt <- ty * 12L + tm
lab <- function(t) sprintf("%04d-%02d", (t - 1L) %/% 12L, (t - 1L) %% 12L + 1L)
buffer_km2 <- pi * cfg$buffer_km^2

# --- history: last 3 years before the target year (enough for tiers and 12-month lags) -------
hist <- fread(path.expand(cfg$history))[year >= ty - 3]
hist[, `:=`(unique_id = as.character(unique_id), t = year * 12L + month)]
h_end <- max(hist$t)
if (tt <= h_end) stop(args[1], " is inside the history (ends ", lab(h_end), "): nothing to build.")
new_t <- (h_end + 1L):tt
cat("History to", lab(h_end), "; building", lab(min(new_t)), "to", args[1], "\n")

# --- pulled monthly inputs -----------------------------------------------------------
need <- function(t, f) {
  p <- file.path(out_dir, lab(t), f)
  if (!file.exists(p)) stop("Missing ", p, ": run the pull for ", lab(t), " first.")
  d <- fread(p); d[, unique_id := as.character(unique_id)]; d
}
data_t <- setdiff(new_t, tt)                      # months with data; the target month has none yet
era5   <- rbindlist(lapply(data_t, need, "era5.csv"))
alerta <- rbindlist(lapply(data_t, need, "alerta.csv"))
oni    <- rbindlist(lapply(data_t, function(t) fread(file.path(out_dir, lab(t), "oni.csv"))), fill = TRUE)
# the first new month's ONI_lag1 needs the ONI of the history's last month: from the original ONI file
oh <- fread(path.expand(cfg$oni$history_file))[, .(year = Year, month = Month, ONI)]
oni <- rbind(oh[year * 12L + month == h_end], oni, fill = TRUE)
if (!any(oni$year * 12L + oni$month == h_end)) stop("No ONI for ", lab(h_end), " in ", cfg$oni$history_file)
if (anyNA(oni$ONI)) {
  warning("ONI not yet published for ", paste(oni[is.na(ONI), sprintf("%d-%02d", year, month)], collapse = ", "),
          ": using the monthly Niño 3.4 anomaly there (a different index: check before trusting it).")
  oni[is.na(ONI), ONI := nino34_anom]
}
case_files <- Filter(file.exists, file.path(out_dir, vapply(rev(data_t), lab, ""), "cases.csv"))
if (!length(case_files)) stop("No cases.csv for ", lab(min(data_t)), "-", lab(max(data_t)), ": run build_cases.R.")
cs <- unique(rbindlist(lapply(case_files, fread)), by = c("unique_id", "year", "month"))   # newest first wins
cs[, unique_id := as.character(unique_id)]
miss <- setdiff(data_t, cs[, unique(year * 12L + month)])
if (length(miss)) stop("No case counts for ", paste(vapply(miss, lab, ""), collapse = ", "))
cat(sprintf("Cases: %s reported, %s after nowcast, over %d months\n",
            format(sum(cs[(year * 12L + month) %in% data_t, cases_reported]), big.mark = ","),
            format(round(sum(cs[(year * 12L + month) %in% data_t, cases])), big.mark = ","), length(data_t)))

# --- new rows: carry yearly and fixed columns forward, set the monthly ones -----------------
last <- hist[hist[, .I[which.max(t)], by = unique_id]$V1]
monthly <- c("cases", grep("_cases$|^imported|^local$", names(hist), value = TRUE),
             "primary_km2", "secondary_km2", "primary_prop", "secondary_prop", "has_data_prim", "has_data_sec",
             "temp_c_monthly_max", "precip_mm_monthly_total",
             grep("_perc$|_perc_lag1$|^imp_share", names(hist), value = TRUE),
             grep("_lag1$|^sum_|^deforestation_change", names(hist), value = TRUE))
monthly <- intersect(unique(monthly), names(hist))
new <- rbindlist(lapply(new_t, function(tk) copy(last)[, `:=`(src_t = t, src_year = year, t = tk)]))
new[, (monthly) := lapply(monthly, function(x) rep(NA_real_, .N))][, `:=`(year = (t - 1L) %/% 12L, month = (t - 1L) %% 12L + 1L)]
if ("time_idx" %in% names(new)) new[, time_idx := time_idx + (t - src_t)]
if ("year_idx" %in% names(new)) new[, year_idx := year_idx + (year - src_year)]
if ("loc_time_idx" %in% names(new)) new[, loc_time_idx := NA_real_]
new[, c("src_t", "src_year") := NULL]

new[cs, on = .(unique_id, year, month), cases := i.cases]
new[t %in% data_t & is.na(cases), cases := 0]     # localities with no notification that month
new[era5, on = .(unique_id, year, month), `:=`(temp_c_monthly_max = i.temp_c_monthly_max,
                                                precip_mm_monthly_total = i.precip_mm_monthly_total)]
new[alerta, on = .(unique_id, year, month), `:=`(primary_km2 = i.primary_m2 / 1e6, secondary_km2 = i.secondary_m2 / 1e6)]
new[t %in% data_t, `:=`(primary_prop = primary_km2 / buffer_km2, secondary_prop = secondary_km2 / buffer_km2,
                        has_data_prim = 1L, has_data_sec = 1L)]
# yearly layers: use <out_dir>/yearly_<year>.csv (pull_yearly.py) where pulled, else carried forward
for (yy in unique(new$year)) {
  fy <- file.path(out_dir, sprintf("yearly_%d.csv", yy))
  if (!file.exists(fy)) { cat("Yearly layers for", yy, ": carried forward (no", basename(fy), ")\n"); next }
  ly <- fread(fy)[, unique_id := as.character(unique_id)]
  if ("forest_area_ha" %in% names(ly)) new[ly, on = .(unique_id), `:=`(forest_area_km2 = fifelse(year == yy, i.forest_area_ha / 100, forest_area_km2))]
  if ("edge_ha" %in% names(ly))        new[ly, on = .(unique_id), `:=`(edge_km2 = fifelse(year == yy, i.edge_ha / 100, edge_km2))]
  if ("population" %in% names(ly))     new[ly, on = .(unique_id), `:=`(population = fifelse(year == yy, i.population, population))]
  new[year == yy, `:=`(forest_area_prop = forest_area_km2 / buffer_km2, edge_prop = edge_km2 / buffer_km2)]
  cat("Yearly layers for", yy, ": from", basename(fy), "\n")
}
# case-mix shares are left out of the model; 0 keeps the rows complete for predict_holdout.R
mix <- intersect(grep("_perc(_lag1)?$|^imp_share", names(new), value = TRUE), names(new))
new[, (mix) := 0]

# --- lags, on history + new rows (only the new rows' values are replaced) -------------------
all <- rbind(hist, new, fill = TRUE)
setorder(all, unique_id, t)
lag_vars <- c("primary_prop", "secondary_prop", "temp_c_monthly_max", "precip_mm_monthly_total")
all[, (paste0(lag_vars, "_lag1")) := lapply(.SD, shift, n = 1), by = unique_id, .SDcols = lag_vars]
roll12 <- function(x) { cs <- cumsum(fcoalesce(x, 0)); cs - shift(cs, 12, fill = 0) }
all[, `:=`(sum_last_12_pri = roll12(primary_prop_lag1), sum_last_12_sec = roll12(secondary_prop_lag1)), by = unique_id]
all[, `:=`(sum_prev_12_pri = shift(sum_last_12_pri, 12), sum_prev_12_sec = shift(sum_last_12_sec, 12)), by = unique_id]
all[, `:=`(deforestation_change_12mo_period_primary   = sum_last_12_pri - fcoalesce(sum_prev_12_pri, 0),
           deforestation_change_12mo_period_secondary = sum_last_12_sec - fcoalesce(sum_prev_12_sec, 0))]
# ONI_lag1 at month t = ONI of month t-1 (history keeps its own values)
oni_new <- oni[, .(t = year * 12L + month + 1L, ONI_lag1_new = ONI)]
all[oni_new, on = "t", ONI_lag1_new := i.ONI_lag1_new]
all[t > h_end, ONI_lag1 := ONI_lag1_new][, ONI_lag1_new := NULL]
# history rows keep the values computed from the full series (the tail would truncate their windows)
recomputed <- c(paste0(lag_vars, "_lag1"), grep("^sum_|^deforestation_change", names(all), value = TRUE))
orig <- hist[, c("unique_id", "t", recomputed), with = FALSE]
all[orig, on = .(unique_id, t), (recomputed) := mget(paste0("i.", recomputed))]

# --- optional: mining area (latest year pulled, up to the target year's previous year) --------
mf <- Sys.glob(file.path(out_dir, "mining_*.csv"))
if (length(mf)) {
  yrs <- as.integer(sub(".*mining_(\\d{4})\\.csv$", "\\1", mf))
  mine <- rbindlist(lapply(mf, fread))[, unique_id := as.character(unique_id)]
  all[, mining_year := pmin(year - 1L, max(yrs))]
  all[mine, on = .(unique_id, mining_year = year), mining_prop := i.mining_m2 / 1e6 / buffer_km2]
  all[is.na(mining_prop), mining_prop := 0][, mining_year := NULL]
  cat("Mining: added mining_prop from", paste(sort(yrs), collapse = ", "), "(not in the current model)\n")
}

# --- checks and output -------------------------------------------------------------------
tgt <- all[t > h_end]
need_cols <- c("primary_prop_lag1", "secondary_prop_lag1", "temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1",
               "ONI_lag1", "deforestation_change_12mo_period_primary", "population", "forest_area_prop")
na <- tgt[, lapply(.SD, function(x) sum(is.na(x))), .SDcols = intersect(need_cols, names(tgt))]
cat(sprintf("New months %s to %s (%s localities); missing values per input (should all be 0):\n",
            lab(min(new_t)), args[1], format(uniqueN(tgt$unique_id), big.mark = ",")))
print(na)
all[, t := NULL]
dir <- file.path(out_dir, args[1], "model_data"); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
fwrite(all, file.path(dir, "merged.csv"))
cat("Wrote", file.path(dir, "merged.csv"), sprintf("(%s rows)\n", format(nrow(all), big.mark = ",")))
