# =================================================================
# Weekly deforestation per locality (2 km buffers): yearly MapBiomas totals spread over epi weeks with
# MapBiomas Alerta weekly profiles. Weekly copy of src/data/0_allocate.R (same method, weeks for months).
#
#   Rscript src/data/weekly/0_allocate.R
#
# Reads
#   - the yearly MapBiomas exports the monthly build used (Buffer7km_Standing_and_Defo_2002_2024_batch_*.csv)
#   - weekly Alerta by detection week, 2019-2024 (replaces the monthly Monthly_Alerta_PrimSec export), from either
#     data/predict_twokm/predict_defo_alerta_weekly/Weekly_Alerta_PrimSec_2km_batch_*.csv (gee/weekly/alerta_primsec_weekly.js)
#     or <history_pulls>/alerta_vintages_weekly.csv (pipeline/weekly/pull_alerta_vintages.py, summed over known_from)
# Writes ~/pixelMalariaBrazil_secrets/twokm_weekly/locality_weekly_allocated.csv
#   static_id, year, week, primary_m2, has_data_prim, secondary_m2, has_data_sec, time_code (= year * 100 + week)
#
# Weeks: the profile is by week of the epi year; week 53 (some years) shares week 52's profile, and the shares
# are renormalised within each year, so every year's total is kept. MapBiomas years are calendar years and are
# spread over the epi weeks of the same-numbered epi year (they differ by at most 3 days at each end).
# January 2020: Alerta's backlog was logged then; as in the monthly build, the alerts of the weeks whose Sunday
# falls in January 2020 are spread evenly over every week of 2020.
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(yaml) })
source("~/pixelMalariaBrazil/pipeline/weekly/epiweek.R")
set.seed(0)
cfg <- read_yaml(Sys.getenv("WEEKLY_PIPELINE_CONFIG", "~/pixelMalariaBrazil/pipeline/weekly/config.yml"))
yrs <- cfg$weekly$history_years

# --- 1. yearly MapBiomas deforestation (same files as the monthly build) ---------------------------
annual_defo <- rbindlist(lapply(1:10, function(b) fread(sprintf(
  "~/pixelMalariaBrazil/data/predict_twokm/predict_defo_mb/Buffer7km_Standing_and_Defo_2002_2024_batch_%d.csv", b))))
setnames(annual_defo, "unique_id", "static_id")
annual_defo[, static_id := as.character(static_id)]

# --- 2. weekly Alerta by detection week ----------------------------------------------------------
# either the Code Editor export (gee/weekly/alerta_primsec_weekly.js) or the Python pull, whichever is there
js <- Sys.glob(path.expand("~/pixelMalariaBrazil/data/predict_twokm/predict_defo_alerta_weekly/Weekly_Alerta_PrimSec_2km_batch_*.csv"))
if (length(js)) {
  v <- rbindlist(lapply(js, fread))[, static_id := as.character(static_id)]
  cat("Weekly Alerta from", length(js), "Code Editor batch files\n")
} else {
  v <- fread(file.path(path.expand(cfg$history_pulls), "alerta_vintages_weekly.csv"))
  v[, `:=`(static_id = as.character(unique_id), year = as.integer(substr(det_week, 1, 4)),
           week = as.integer(substr(det_week, 7, 8)))]
  cat("Weekly Alerta from alerta_vintages_weekly.csv (summed over known_from)\n")
}
v[, deforestation_m2 := as.numeric(deforestation_m2)]
defo <- dcast(v, static_id + year + week ~ defo_type, value.var = "deforestation_m2", fun.aggregate = sum, fill = 0)
type_cols <- intersect(c("primary", "secondary", "other"), names(defo))
a_years <- sort(unique(defo$year))
ids <- unique(as.character(sf::st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)$unique_id))
grid <- rbindlist(lapply(a_years, function(y) CJ(static_id = ids, year = y, week = seq_len(idx_week(week_idx(epi_year_start(y + 1L)) - 1L)))))
defo <- defo[grid, on = .(static_id, year, week)]
for (x in type_cols) set(defo, which(is.na(defo[[x]])), x, 0)
cat("Alerta km² by year and type:\n")
print(dcast(melt(defo, id.vars = c("static_id", "year", "week"), measure.vars = type_cols)[, .(km2 = round(sum(value) / 1e6)), by = .(year, variable)], year ~ variable))
# January 2020 backlog -> spread over all weeks of 2020. January weeks = epi weeks of 2020 whose Wednesday
# falls in January (weeks 1-5, 29 Dec 2019 - 1 Feb 2020)
w1_2020 <- week_idx(epi_year_start(2020L))
jan_weeks <- which(month(idx_start(w1_2020 + 0:52) + 3L) == 1L)
n20 <- defo[year == 2020L, uniqueN(week)]
for (x in type_cols) {
  defo[, jan_ := sum(get(x)[year == 2020L & week %in% jan_weeks]), by = static_id]
  defo[year == 2020L, (x) := fifelse(week %in% jan_weeks, 0, get(x)) + jan_ / n20]
}
defo[, jan_ := NULL]
cat("January 2020 weeks spread over 2020:", paste(jan_weeks, collapse = ", "), "\n")

# --- 3. weekly intensity profiles (zeros observed), week 53 -> 52 --------------------------------
defo[, pweek := pmin(week, 52L)]
analyze <- function(d) {
  m <- d[, .(area = sum(area)), by = .(static_id, year, pweek)]
  m[, tot := sum(area), by = .(static_id, year)]
  m <- m[tot > 0][, pct := area / tot]
  out <- m[, .(mean_pct = mean(pct), calc_sd = fcoalesce(sd(pct), 0)), by = .(static_id, pweek)]
  out[, cv_scaled := fifelse(mean_pct > 0, (calc_sd / mean_pct) / 100, 0)]
  out[, normalized_intensity := mean_pct / sum(mean_pct), by = static_id][, calc_sd := NULL][]
}
prim_long <- defo[, .(static_id, year, pweek, area = primary + if ("other" %in% type_cols) other else 0)]
sec_long  <- defo[, .(static_id, year, pweek, area = secondary)]
intensity_prim <- analyze(prim_long); intensity_sec <- analyze(sec_long)
global_prim <- intensity_prim[, .(mean_intensity = mean(normalized_intensity)), by = pweek]
global_sec  <- intensity_sec[,  .(mean_intensity = mean(normalized_intensity)), by = pweek]

# --- 4. allocate each epi year's MapBiomas total over its weeks ---------------------------------------
allocate_weekly <- function(annual, intensity, global, value_col, stochastic = TRUE) {
  a <- annual[year >= yrs[1] - 1L & year <= yrs[2], .(static_id, year, annual_m2 = get(value_col))]
  a[is.na(annual_m2), annual_m2 := 0]
  nw <- data.table(year = unique(a$year))[, nweeks := vapply(year, function(y) idx_week(week_idx(epi_year_start(y + 1L)) - 1L), 1L)]
  a <- a[nw, on = "year"]
  ex <- a[rep(seq_len(.N), nweeks)][, week := seq_len(.N), by = .(static_id, year)][, pweek := pmin(week, 52L)]
  ex <- merge(ex, intensity[, .(static_id, pweek, normalized_intensity, cv_scaled)], by = c("static_id", "pweek"), all.x = TRUE)
  ex <- merge(ex, global, by = "pweek", all.x = TRUE)
  gcv <- mean(intensity$cv_scaled, na.rm = TRUE)
  ex[, has_data := any(!is.na(normalized_intensity)), by = .(static_id, year)]
  ex[, fi := fifelse(has_data, fcoalesce(normalized_intensity, 0), mean_intensity)]
  ex[, fcv := fifelse(has_data, fcoalesce(cv_scaled, 0), gcv)]
  ex[!is.finite(fi), fi := 0][!is.finite(fcv), fcv := 0]
  ex[, draw := if (stochastic) pmax(fi + rnorm(.N, 0, fcv), 0) else fi]
  ex[, sd_ := sum(draw), by = .(static_id, year)]
  ex[, weekly_m2 := annual_m2 * fifelse(sd_ > 0, draw / sd_, 1 / nweeks)]
  ex[, .(static_id, year, week, annual_m2, weekly_m2, has_data)]
}
ann <- annual_defo[, .(static_id, year, primary_deforest_m2, secondary_deforest_m2)]
prim <- allocate_weekly(ann, intensity_prim, global_prim, "primary_deforest_m2")
sec  <- allocate_weekly(ann, intensity_sec,  global_sec,  "secondary_deforest_m2")
for (p in list(list(prim, "Primary"), list(sec, "Secondary"))) {
  d <- p[[1]][, .(diff = first(annual_m2) - sum(weekly_m2)), by = .(static_id, year)]
  cat(p[[2]], "- mass balance (should be ~0): max |diff|", signif(max(abs(d$diff)), 3),
      "; share using a local profile:", round(100 * p[[1]][, mean(has_data)], 1), "%\n")
}

out <- merge(prim[, .(static_id, year, week, primary_m2 = weekly_m2, has_data_prim = has_data)],
             sec[,  .(static_id, year, week, secondary_m2 = weekly_m2, has_data_sec = has_data)],
             by = c("static_id", "year", "week"), all = TRUE)
out <- out[year >= yrs[1] - 1L][, time_code := year * 100L + week]     # one year before for the 52-week windows
setorder(out, static_id, year, week)
dir <- "~/pixelMalariaBrazil_secrets/twokm_weekly"; dir.create(path.expand(dir), showWarnings = FALSE, recursive = TRUE)
fwrite(out, file.path(dir, "locality_weekly_allocated.csv"))
cat("Wrote", file.path(dir, "locality_weekly_allocated.csv"), sprintf("(%s rows)\n", format(nrow(out), big.mark = ",")))
