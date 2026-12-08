# =================================================================
# Weekly model data (2 km buffers): one row per locality and epi week. Weekly copy of src/data/1_merge.R.
#
#   Rscript src/data/weekly/1_merge.R          (after 0_cases.R and 0_allocate.R)
#
# Reads
#   cases        twokm_weekly/locality_case_weekly.csv                       (0_cases.R)
#   deforest.    twokm_weekly/locality_weekly_allocated.csv                  (0_allocate.R)
#   climate      data/predict_twokm/predict_climate_weekly/Climate_ERA5_Weekly_2km_<year>.csv
#                (gee/weekly/climate_era5_weekly.js) or <history_pulls>/era5_<year>.csv (pipeline/weekly/pull_era5.py --year)
#   yearly       the monthly build's population, edge, forest and roads exports, unchanged (yearly or fixed)
#   ONI          the monthly ONI file; each week takes the month holding its Wednesday
#   protected    uc/ti/protected area per locality, from the monthly twokm/merged.csv (fixed over time)
# Writes ~/pixelMalariaBrazil_secrets/twokm_weekly/merged.csv.gz (gzipped: ~17M rows)
#
# Differences from the monthly merged.csv, besides week for month:
#   - temp_c_weekly_max / precip_mm_weekly_total (for temp_c_monthly_max / precip_mm_monthly_total)
#   - lag1 = previous week for deforestation; climate enters two weeks back (_lag2); the 12-month deforestation windows are 52-week windows (column names say 52wk)
#   - the case-mix columns (imported, urban, garimpo, ... and their shares) are not rebuilt
#   - starts in epi year 2004 (the raw SIVEP release starts in 2004); 2003 is read only to fill the first lags
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(sf); library(yaml) })
source("~/pixelMalariaBrazil/pipeline/weekly/epiweek.R")
cfg <- read_yaml(Sys.getenv("WEEKLY_PIPELINE_CONFIG", "~/pixelMalariaBrazil/pipeline/weekly/config.yml"))
yrs <- cfg$weekly$history_years
years <- (yrs[1] - 1L):yrs[2]                       # one lead year for the lags, dropped at the end
out_dir <- path.expand("~/pixelMalariaBrazil_secrets/twokm_weekly")
buffer_km2 <- pi * cfg$buffer_km^2

locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)
loc_ids <- unique(as.character(locs$unique_id))

# --- inputs -------------------------------------------------------------------------------------------
cases <- fread(file.path(out_dir, "locality_case_weekly.csv"))
defo  <- fread(file.path(out_dir, "locality_weekly_allocated.csv"))[, .(unique_id = static_id, year, week,
                 primary_m2, secondary_m2, has_data_prim, has_data_sec)]
clim_file <- function(y) {
  js <- sprintf("~/pixelMalariaBrazil/data/predict_twokm/predict_climate_weekly/Climate_ERA5_Weekly_2km_%d.csv", y)
  py <- file.path(path.expand(cfg$history_pulls), sprintf("era5_%d.csv", y))
  if (file.exists(path.expand(js))) js else if (file.exists(py)) py else stop("No weekly climate for ", y, ": run gee/weekly/climate_era5_weekly.js or pipeline/weekly/pull_era5.py --year ", y)
}
clim <- rbindlist(lapply(years, function(y) fread(clim_file(y))[, .(unique_id, year, week, temp_c_weekly_max, precip_mm_weekly_total)]))

gather <- function(prefix, n = 10) rbindlist(lapply(seq_len(n), function(b) fread(paste0(prefix, b, ".csv"))), fill = TRUE)
pop    <- gather("~/pixelMalariaBrazil/data/predict_twokm/predict_pop/Buffer7km_LandScan_2002_2024_B")
edge   <- gather("~/pixelMalariaBrazil/data/predict_twokm/predict_edge/Forest_Edge_7km_2002_2024_B")
forest <- gather("~/pixelMalariaBrazil/data/predict_twokm/predict_forest/MapBiomas_Forest_7km_2003_2024_B")
roads  <- gather("~/pixelMalariaBrazil/data/predict_twokm/predict_roads/Road_Length_7km_B")

# --- fixed pieces, computed once ------------------------------------------------------------------------
wk <- rbindlist(lapply(years, function(y) data.table(year = y, week = seq_len(idx_week(week_idx(epi_year_start(y + 1L)) - 1L)))))
wk[, t := week_idx(epi_year_start(year)) + week - 1L]
t_first <- min(wk[year >= yrs[1], t])
# localities with no climate (9 in the monthly build): dropped, as there
bad <- unique(clim[is.na(temp_c_weekly_max) | is.na(precip_mm_weekly_total), as.character(unique_id)])
bad <- union(bad, setdiff(loc_ids, as.character(clim$unique_id)))
cat("Localities without climate, dropped:", length(bad), "\n")
loc_ids <- sort(setdiff(loc_ids, bad)); locs <- locs[as.character(locs$unique_id) %in% loc_ids, ]
miss_w <- clim[unique_id %in% loc_ids & year %in% years, .N, by = .(year, week)][N < length(loc_ids)]
if (nrow(miss_w)) { print(miss_w); stop("Weeks with climate missing for some localities") }

# protected areas (fixed per locality): taken from the monthly 2 km merged.csv, which computed them from geobr's
# conservation units and indigenous lands in the same 2 km buffers
prot <- unique(fread("~/pixelMalariaBrazil_secrets/twokm/merged.csv", select = c("unique_id", "uc_km2", "ti_km2", "protected_km2", "protected_prop")))
prot[, unique_id := as.character(unique_id)]
stopifnot(!anyDuplicated(prot$unique_id))
cat("Protected areas from the monthly merged.csv for", sum(loc_ids %in% prot$unique_id), "of", length(loc_ids), "localities\n")

uf <- as.data.table(st_drop_geometry(locs))[, .(unique_id = as.character(unique_id), UF_IBGE)]
stopifnot(!anyDuplicated(uf$unique_id))
uf[, `:=`(loc_idx = match(unique_id, loc_ids), state_idx = as.integer(factor(UF_IBGE)))]

# ONI: each week takes ONI_lag1 of the month holding its Wednesday (= ONI of the month before)
soi <- fread(path.expand(cfg$oni$history_file))
setnames(soi, c("Year", "Month"), c("oyear", "omonth"), skip_absent = TRUE)
setorder(soi, oyear, omonth)[, ONI_lag1 := shift(ONI, 1)]
wk[, `:=`(oyear = year(idx_start(t) + 3L), omonth = month(idx_start(t) + 3L))]
wk[soi, on = .(oyear, omonth), ONI_lag1 := i.ONI_lag1][, c("oyear", "omonth") := NULL]

datasets <- list(cases = cases, defo = defo, clim = clim, pop = pop, edge = edge, forest = forest, roads = roads)
drop_cols <- c("system:index", ".geo", "static_id", "MUN_INFE", "LOC_INFE", "time_code")
for (nm in names(datasets)) {                     # tidy every input once, keyed for fast subsetting
  d <- datasets[[nm]]
  d[, unique_id := as.character(unique_id)]
  d <- d[unique_id %in% loc_ids]
  d[, intersect(drop_cols, names(d)) := NULL]
  keys <- intersect(c("unique_id", "year", "week"), names(d))
  for (k in setdiff(keys, "unique_id")) set(d, j = k, value = as.integer(d[[k]]))
  if ("year" %in% keys) d <- d[year %in% years]
  n_dup <- d[, .N, by = keys][N > 1, .N]
  if (n_dup > 0) stop(nm, ": ", n_dup, " duplicated ", paste(keys, collapse = "/"), " combinations")
  setkeyv(d, keys); datasets[[nm]] <- d
}
rm(cases, defo, clim, pop, edge, forest, roads); gc(verbose = FALSE)

# --- build in chunks of localities (lags run within a locality, so chunks don't interact) ------------------
roll52 <- function(x) { cs <- cumsum(fcoalesce(x, 0)); cs - shift(cs, 52, fill = 0) }
out_f <- file.path(out_dir, "merged.csv.gz"); unlink(out_f)
chunks <- split(loc_ids, ceiling(seq_along(loc_ids) / 1500))
n_rows <- 0; n_cases <- 0; na_tot <- NULL
need <- c("primary_prop_lag1", "secondary_prop_lag1", "temp_c_weekly_max_lag2", "precip_mm_weekly_total_lag2",
          "ONI_lag1", "deforestation_change_52wk_period_primary", "population", "forest_area_prop")
for (ci in seq_along(chunks)) {
  ids <- chunks[[ci]]
  m <- CJ(unique_id = ids, k = seq_len(nrow(wk)))[, `:=`(year = wk$year[k], week = wk$week[k], t = wk$t[k], ONI_lag1 = wk$ONI_lag1[k])][, k := NULL]
  for (nm in names(datasets)) {
    d <- datasets[[nm]][.(ids), nomatch = NULL]
    keys <- key(datasets[[nm]])
    vals <- setdiff(names(d), keys); clash <- intersect(vals, names(m))
    if (length(clash)) setnames(d, clash, paste0(nm, "_", clash))
    m <- merge(m, d, by = keys, all.x = TRUE)
  }
  m[is.na(cases), cases := 0]
  # units
  m2_cols <- grep("_m2$", names(m), value = TRUE); ha_cols <- grep("_ha$", names(m), value = TRUE)
  m[, (m2_cols) := lapply(.SD, function(x) x / 1e6), .SDcols = m2_cols]
  m[, (ha_cols) := lapply(.SD, function(x) x / 100), .SDcols = ha_cols]
  setnames(m, c(m2_cols, ha_cols), sub("_(m2|ha)$", "_km2", c(m2_cols, ha_cols)))
  km2_cols <- grep("_km2$", names(m), value = TRUE)
  m[, (sub("_km2$", "_prop", km2_cols)) := lapply(.SD, function(x) x / buffer_km2), .SDcols = km2_cols]
  m <- merge(m, prot, by = "unique_id", all.x = TRUE)
  m <- merge(m, uf, by = "unique_id", all.x = TRUE)
  # lags
  setorder(m, unique_id, t)
  m[, `:=`(primary_prop_lag1 = shift(primary_prop, 1), secondary_prop_lag1 = shift(secondary_prop, 1)), by = unique_id]
  # climate two weeks back: ERA5-Land reaches Earth Engine ~5 days late, so on a Monday plan only week t-2 is in
  m[, `:=`(temp_c_weekly_max_lag2 = shift(temp_c_weekly_max, 2), precip_mm_weekly_total_lag2 = shift(precip_mm_weekly_total, 2)), by = unique_id]
  m[, `:=`(sum_last_52_pri = roll52(primary_prop_lag1), sum_last_52_sec = roll52(secondary_prop_lag1)), by = unique_id]
  m[, `:=`(sum_prev_52_pri = shift(sum_last_52_pri, 52), sum_prev_52_sec = shift(sum_last_52_sec, 52)), by = unique_id]
  m[, `:=`(deforestation_change_52wk_period_primary   = sum_last_52_pri - fcoalesce(sum_prev_52_pri, 0),
           deforestation_change_52wk_period_secondary = sum_last_52_sec - fcoalesce(sum_prev_52_sec, 0))]
  # drop the lead year, indices
  m <- m[year >= yrs[1]]
  m[, `:=`(time_idx = t - t_first + 1L, year_idx = year - yrs[1] + 1L)][, t := NULL]
  m[, loc_time_idx := n_rows + seq_len(.N)]
  if (ci == 1) cols <- names(m) else setcolorder(m, cols)
  na <- m[, lapply(.SD, function(x) sum(is.na(x))), .SDcols = intersect(need, names(m))]
  na_tot <- if (is.null(na_tot)) na else na_tot + na
  n_rows <- n_rows + nrow(m); n_cases <- n_cases + sum(m$cases)
  fwrite(m, out_f, append = ci > 1)
  cat(sprintf("chunk %d of %d: %s rows so far\n", ci, length(chunks), format(n_rows, big.mark = ",")))
  rm(m); gc(verbose = FALSE)
}
cat("Missing values per model input (should be 0):\n"); print(na_tot)
cat(sprintf("%s localities x %d weeks (%d-W01 to %d-W%02d); %s rows; %s cases\n", format(length(loc_ids), big.mark = ","),
            nrow(wk[year >= yrs[1]]), yrs[1], yrs[2], max(wk[year == yrs[2], week]), format(n_rows, big.mark = ","), format(n_cases, big.mark = ",")))
cat("Wrote", out_f, "\n")
