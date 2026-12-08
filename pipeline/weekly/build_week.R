# =================================================================
# Builds the model data for predicting one epi week, from the weekly history plus the pulled weeks
# (weekly copy of pipeline/build_month.R).
#
#   Rscript pipeline/weekly/build_week.R 2025-W07
#
# To predict week t it needs, for every week after the history ends up to t-1, the folder
#   <out_dir>/<YYYY-Www>/ with alerta.csv (and era5.csv up to t-2: climate enters as _lag2) (weekly/pull_*.py), cases from the latest
#   weekly/build_cases.R run (the newest cases.csv up to t-1 wins), and <out_dir>/oni/<YYYY-MM>.csv for the
#   months whose ONI the new weeks lag on (weekly/pull_oni.py).
# Writes <out_dir>/<t>/model_data/merged.csv: the last 3 epi years of history plus the new weeks, in the columns
# of the weekly merged.csv (src/data/weekly/1_merge.R), with the target week's cases left empty. Yearly layers
# (population, forest, edge, roads, protected areas) are carried forward from each locality's latest row,
# or taken from <monthly out_dir>/yearly_<year>.csv (pipeline/pull_yearly.py) where pulled.
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(yaml) })
source(file.path(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))), "epiweek.R"))

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) || !grepl("^\\d{4}-W\\d{2}$", args[1])) stop("Usage: Rscript pipeline/weekly/build_week.R YYYY-Www")
cfg <- weekly_config(); out_dir <- path.expand(cfg$out_dir)
tt <- parse_week(args[1]); ty <- idx_year(tt)
buffer_km2 <- pi * cfg$buffer_km^2

# --- history: last 3 epi years before the target year (enough for 52-week windows) -------------------
hist <- fread(path.expand(cfg$history))[year >= ty - 3]
hist[, `:=`(unique_id = as.character(unique_id), t = week_idx(epi_year_start(year)) + week - 1L)]
h_end <- max(hist$t)
if (tt <= h_end) stop(args[1], " is inside the history (ends ", week_lab(h_end), "): nothing to build.")
new_t <- (h_end + 1L):tt
cat("History to", week_lab(h_end), "; building", week_lab(min(new_t)), "to", args[1], "\n")

# --- pulled weekly inputs ------------------------------------------------------------------------------
need <- function(t, f) {
  p <- file.path(out_dir, week_lab(t), f)
  if (!file.exists(p)) stop("Missing ", p, ": run the weekly pull for ", week_lab(t), " first.")
  d <- fread(p); d[, unique_id := as.character(unique_id)]; d
}
data_t <- setdiff(new_t, tt)
clim_t <- setdiff(data_t, max(data_t))            # climate only to t-2 (ERA5-Land lag); the model uses _lag2
era5   <- rbindlist(lapply(clim_t, need, "era5.csv"))
alerta <- rbindlist(lapply(data_t, need, "alerta.csv"))
case_files <- Filter(file.exists, file.path(out_dir, vapply(rev(data_t), week_lab, ""), "cases.csv"))
if (!length(case_files)) stop("No cases.csv for ", week_lab(min(data_t)), "-", week_lab(max(data_t)), ": run weekly/build_cases.R.")
cs <- unique(rbindlist(lapply(case_files, fread)), by = c("unique_id", "year", "week"))     # newest first wins
cs[, `:=`(unique_id = as.character(unique_id), t = week_idx(epi_year_start(year)) + week - 1L)]
miss <- setdiff(data_t, cs$t)
if (length(miss)) stop("No case counts for ", paste(vapply(miss, week_lab, ""), collapse = ", "))
cat(sprintf("Cases: %s reported, %s after nowcast, over %d weeks\n",
            format(sum(cs[t %in% data_t, cases_reported]), big.mark = ","), format(round(sum(cs[t %in% data_t, cases])), big.mark = ","), length(data_t)))

# ONI: week t gets ONI_lag1 = ONI of the month before the month holding its Wednesday
wed <- idx_start(new_t) + 3L
oni_months <- unique(data.table(y = year(wed), m = month(wed))[, .(oy = (y * 12L + m - 2L) %/% 12L, om = (y * 12L + m - 2L) %% 12L + 1L)])
oh <- fread(path.expand(cfg$oni$history_file))[, .(oy = Year, om = Month, ONI, nino34_anom = NA_real_)]
oni <- rbindlist(lapply(seq_len(nrow(oni_months)), function(i) {
  r <- oni_months[i]; f <- file.path(out_dir, "oni", sprintf("%d-%02d.csv", r$oy, r$om))
  if (file.exists(f)) fread(f)[, .(oy = year, om = month, ONI, nino34_anom)]
  else if (nrow(oh[oy == r$oy & om == r$om])) oh[oy == r$oy & om == r$om]
  else stop("No ONI for ", sprintf("%d-%02d", r$oy, r$om), ": run pipeline/weekly/pull_oni.py --month ", sprintf("%d-%02d", r$oy, r$om))
}), fill = TRUE)
if (anyNA(oni$ONI)) {
  warning("ONI not yet published for ", paste(oni[is.na(ONI), sprintf("%d-%02d", oy, om)], collapse = ", "),
          ": using the monthly Niño 3.4 anomaly there (a different index: check before trusting it).")
  oni[is.na(ONI), ONI := nino34_anom]
}

# --- new rows: carry yearly and fixed columns forward, set the weekly ones ----------------------------------
last <- hist[hist[, .I[which.max(t)], by = unique_id]$V1]
weekly <- intersect(c("cases", "primary_km2", "secondary_km2", "primary_prop", "secondary_prop", "has_data_prim", "has_data_sec",
                      "temp_c_weekly_max", "precip_mm_weekly_total", "ONI_lag1",
                      grep("_lag1$|^sum_|^deforestation_change", names(hist), value = TRUE)), names(hist))
new <- rbindlist(lapply(new_t, function(tk) copy(last)[, `:=`(src_t = t, src_year = year, t = tk)]))
new[, (weekly) := lapply(weekly, function(x) rep(NA_real_, .N))][, `:=`(year = idx_year(t), week = idx_week(t))]
if ("time_idx" %in% names(new)) new[, time_idx := time_idx + (t - src_t)]
if ("year_idx" %in% names(new)) new[, year_idx := year_idx + (year - src_year)]
if ("loc_time_idx" %in% names(new)) new[, loc_time_idx := NA_real_]
new[, c("src_t", "src_year") := NULL]

new[cs, on = .(unique_id, t), cases := i.cases]
new[t %in% data_t & is.na(cases), cases := 0]
new[era5, on = .(unique_id, year, week), `:=`(temp_c_weekly_max = i.temp_c_weekly_max, precip_mm_weekly_total = i.precip_mm_weekly_total)]
new[alerta, on = .(unique_id, year, week), `:=`(primary_km2 = i.primary_m2 / 1e6, secondary_km2 = i.secondary_m2 / 1e6)]
new[t %in% data_t, `:=`(primary_prop = primary_km2 / buffer_km2, secondary_prop = secondary_km2 / buffer_km2,
                        has_data_prim = 1L, has_data_sec = 1L)]
new[, `:=`(oy = year(idx_start(t) + 3L), om = month(idx_start(t) + 3L))]
new[, `:=`(oy = (oy * 12L + om - 2L) %/% 12L, om = (oy * 12L + om - 2L) %% 12L + 1L)]
new[oni, on = .(oy, om), ONI_lag1 := i.ONI][, c("oy", "om") := NULL]

monthly_out <- path.expand(yaml::read_yaml(file.path(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))), "..", "config.yml"))$out_dir)
for (yy in unique(new$year)) {
  fy <- file.path(monthly_out, sprintf("yearly_%d.csv", yy))
  if (!file.exists(fy)) { cat("Yearly layers for", yy, ": carried forward (no", basename(fy), ")\n"); next }
  ly <- fread(fy)[, unique_id := as.character(unique_id)]
  if ("forest_area_ha" %in% names(ly)) new[ly, on = .(unique_id), forest_area_km2 := fifelse(year == yy, i.forest_area_ha / 100, forest_area_km2)]
  if ("edge_ha" %in% names(ly))        new[ly, on = .(unique_id), edge_km2 := fifelse(year == yy, i.edge_ha / 100, edge_km2)]
  if ("population" %in% names(ly))     new[ly, on = .(unique_id), population := fifelse(year == yy, i.population, population)]
  new[year == yy, `:=`(forest_area_prop = forest_area_km2 / buffer_km2, edge_prop = edge_km2 / buffer_km2)]
  cat("Yearly layers for", yy, ": from", basename(fy), "\n")
}

# --- lags on history + new rows (history rows keep their own values) ------------------------------------------
all <- rbind(hist, new, fill = TRUE)
setorder(all, unique_id, t)
lag_vars <- c("primary_prop", "secondary_prop")
all[, (paste0(lag_vars, "_lag1")) := lapply(.SD, shift, n = 1), by = unique_id, .SDcols = lag_vars]
clim_vars <- c("temp_c_weekly_max", "precip_mm_weekly_total")
all[, (paste0(clim_vars, "_lag2")) := lapply(.SD, shift, n = 2), by = unique_id, .SDcols = clim_vars]
roll52 <- function(x) { cs <- cumsum(fcoalesce(x, 0)); cs - shift(cs, 52, fill = 0) }
all[, `:=`(sum_last_52_pri = roll52(primary_prop_lag1), sum_last_52_sec = roll52(secondary_prop_lag1)), by = unique_id]
all[, `:=`(sum_prev_52_pri = shift(sum_last_52_pri, 52), sum_prev_52_sec = shift(sum_last_52_sec, 52)), by = unique_id]
all[, `:=`(deforestation_change_52wk_period_primary   = sum_last_52_pri - fcoalesce(sum_prev_52_pri, 0),
           deforestation_change_52wk_period_secondary = sum_last_52_sec - fcoalesce(sum_prev_52_sec, 0))]
recomputed <- c(paste0(lag_vars, "_lag1"), paste0(clim_vars, "_lag2"), grep("^sum_|^deforestation_change", names(all), value = TRUE))
orig <- hist[, c("unique_id", "t", recomputed), with = FALSE]
all[orig, on = .(unique_id, t), (recomputed) := mget(paste0("i.", recomputed))]

# --- checks and output ---------------------------------------------------------------------------------------
tgt <- all[t > h_end]
need_cols <- c("primary_prop_lag1", "secondary_prop_lag1", "temp_c_weekly_max_lag2", "precip_mm_weekly_total_lag2",
               "ONI_lag1", "deforestation_change_52wk_period_primary", "population", "forest_area_prop")
cat(sprintf("New weeks %s to %s (%s localities); missing values per input (should all be 0):\n",
            week_lab(min(new_t)), args[1], format(uniqueN(tgt$unique_id), big.mark = ",")))
print(tgt[, lapply(.SD, function(x) sum(is.na(x))), .SDcols = intersect(need_cols, names(tgt))])
all[, t := NULL]
dir <- file.path(out_dir, args[1], "model_data"); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
fwrite(all, file.path(dir, "merged.csv"))
cat("Wrote", file.path(dir, "merged.csv"), sprintf("(%s rows)\n", format(nrow(all), big.mark = ",")))
