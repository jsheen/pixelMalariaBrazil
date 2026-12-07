# Libraries
# Buffers: every locality covariate is measured in a 2 km buffer around the locality. Some data file names
# below still say "7km" (and the monthly Alerta exports sit in a folder named predict_defo_deter): those are
# names left over from the original 7 km exports; the files themselves are 2 km (e.g. forest area never
# exceeds the 12.6 km2 of a 2 km buffer). The names are kept so the paths keep working.
# 7 km copy of src/data/0_allocate.R (the 2 km original is left as it is). Reads the original 7 km exports, unzipped
# from data/Archive.zip into data/predict_sevenkm, and writes to ~/pixelMalariaBrazil_secrets/sevenkm (docs/buffer_radius.md).
# Run from any folder: Rscript src/data/sevenkm/0_allocate.R. BUFFER_KM=2 is refused if it would overwrite the 2 km outputs.
BUFFER_KM <- as.numeric(Sys.getenv("BUFFER_KM", "7"))
build_name <- c("2" = "twokm", "7" = "sevenkm")[as.character(BUFFER_KM)]
if (is.na(build_name)) stop("BUFFER_KM must be 2 or 7")
in_dir  <- path.expand(file.path("~/pixelMalariaBrazil/data", paste0("predict_", build_name)))
out_dir <- path.expand(file.path("~/pixelMalariaBrazil_secrets", build_name))
dir.create(out_dir, showWarnings = FALSE)
# the 2 km outputs (twokm/merged.csv was finished by hand) are never overwritten unless asked for explicitly
if (build_name == "twokm" && Sys.getenv("OVERWRITE_2KM") != "1" &&
    any(file.exists(file.path(out_dir, c("locality_monthly_allocated.csv", "merged.csv")))))
  stop("Would overwrite the 2 km outputs in ", out_dir, ": set OVERWRITE_2KM=1 to allow it, or BUFFER_KM=7")
cat("Buffer:", BUFFER_KM, "km  inputs:", in_dir, " outputs:", out_dir, "\n")
library(dplyr)
library(reshape2)
library(lubridate)
library(zoo)
library(geobr)
library(ggplot2)
library(pscl)
library(sf)
library(data.table)
library(tidyr)
library(caret)
library(MASS)
library(randomForest)
library(dplyr)
library(gridExtra)
library(sdmTMB)
library(pak)
library(glmmTMB)
library(dbscan)
library(scales)
library(viridis)
library(units)
set.seed(0)

# # Check average size of localities (it's a little over 1 square km)
# test <- st_read("~/malaria/weekly/code/loc/loc_data/Localidade_29072025")
# # 1. Check geometry type and CRS
# table(st_geometry_type(test))
# st_crs(test)
# # 2. Fix any invalid polygons
# test <- st_make_valid(test)
# # 3. Project to an equal-area CRS for Brazil (Albers, SIRGAS 2000)
# test_ea <- st_transform(test, "+proj=aea +lat_1=-2 +lat_2=-22 +lat_0=-12 +lon_0=-54 +datum=WGS84 +units=m")
# # 4. Area in km²
# test_ea$area_km2 <- as.numeric(set_units(st_area(test_ea), km^2))
# # 5. Summaries
# mean(test_ea$area_km2, na.rm = TRUE)
# median(test_ea$area_km2, na.rm = TRUE)
# summary(test_ea$area_km2)

# Look at overlap of spatial points
# st_read accepts the folder or the .shp file itself
locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf")
nrow(locs)
st_crs(locs)
# project to meters (Brazil Polyconic) so distances are exact and fast
locs_m <- st_transform(locs, 5880)
# neighbors within 4 km (each list includes the point itself, so subtract 1)
nb14 <- st_is_within_distance(locs_m, dist = 4000)
n_close <- lengths(nb14) - 1
mean(n_close > 0) * 100        # % of localities with at least one other within 14 km
summary(n_close)               # how many neighbors they typically have
table(cut(n_close, c(-1, 0, 1, 3, 10, Inf),
          labels = c("0", "1", "2-3", "4-10", ">10")))

# nearest-neighbor distance for each locality (km)

xy <- st_coordinates(locs_m)        # EPSG:5880, meters
nn_res <- kNN(xy, k = 1)            # leaves out the point itself

nn     <- nn_res$id[, 1]            # index of nearest other locality (same as st_nearest_feature)
nn_km  <- nn_res$dist[, 1] / 1000   # distance to it, km
summary(nn_km)
sum(nn_km == 0)                     # duplicate coordinates, if any

summary(nn_km)
mean(nn_km < 2) * 100                     # % essentially on top of another locality


# Annual deforestation
batches <- c(1:10)
for (batch in batches) {
  batch_defo <- fread(file.path(in_dir, paste0('predict_defo_mb/Buffer7km_Standing_and_Defo_2002_2024_batch_', batch, '.csv')))
  if (batch == 1) {
    annual_defo <- batch_defo
  } else {
    annual_defo <- rbind(annual_defo, batch_defo)
  }
}

years <- 2003:2024
tots_prim <- c()
tots_sec <- c()
for (fyear in 2003:2024) {
  tots_prim <- c(tots_prim, sum(annual_defo$primary_deforest_m2[which(annual_defo$year == fyear)]))
  tots_sec <- c(tots_sec, sum(annual_defo$secondary_deforest_m2[which(annual_defo$year == fyear)]))
}
plot(years, tots_prim, type='l', ylim=c(0, max(tots_prim)))
lines(years, tots_sec)

# Monthly deforestation 2019-2024 (16,000 localities)
# =================================================================
# Locality-level monthly deforestation (MapBiomas Alerta, 2 km buffers)
# 2019-2024, ~16,000 localities
# =================================================================
library(data.table)
library(ggplot2)
library(sf)

# -----------------------------------------------------------------
# 1. Load GEE batches
# -----------------------------------------------------------------
defo <- rbindlist(lapply(1:10, function(b)
  fread(file.path(in_dir, sprintf('predict_defo_deter/Monthly_Alerta_PrimSec_7km_batch_%d.csv', b)))))
defo[, deforestation_m2 := as.numeric(deforestation_m2)]   # avoid integer overflow / type clashes
defo_wide <- dcast(defo, static_id + year + month ~ defo_type,
                   value.var = "deforestation_m2", fill = 0)
locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)
ids  <- unique(locs$unique_id)
# make id types match before joining
if (is.character(ids) || is.character(defo_wide$static_id)) {
  ids <- as.character(ids)
  defo_wide[, static_id := as.character(static_id)]
}
missing_ids <- setdiff(unique(defo_wide$static_id), ids)
if (length(missing_ids) > 0)
  warning(length(missing_ids), " ids in the GEE output are not in the locality file")
grid <- CJ(static_id = ids, year = 2019:2024, month = 1:12)
defo_full <- defo_wide[grid, on = .(static_id, year, month)]
type_cols <- intersect(c("primary", "secondary", "other"), names(defo_full))
for (v in type_cols) set(defo_full, which(is.na(defo_full[[v]])), v, 0)
setorder(defo_full, static_id, year, month)
defo_full[, time_code := year * 100L + month]
stopifnot(nrow(defo_full) == length(ids) * 72)
long_full <- melt(defo_full, id.vars = c("static_id", "year", "month"),
                  measure.vars = type_cols, variable.name = "defo_type",
                  value.name = "deforestation_m2")
tot <- long_full[, .(km2 = sum(deforestation_m2) / 1e6), by = .(year, month, defo_type)]
ggplot(tot, aes(month, km2, colour = factor(year))) +
  geom_line(linewidth = 0.8) +
  facet_wrap(~ defo_type, scales = "free_y", ncol = 1) +
  scale_x_continuous(breaks = 1:12, labels = month.abb) +
  labs(x = NULL, y = "Deforestation within 2 km buffers (km²)", colour = "Year") +
  theme_minimal()
annual <- long_full[, .(km2 = sum(deforestation_m2) / 1e6), by = .(year, defo_type)]
ggplot(annual, aes(factor(year), km2, fill = defo_type)) +
  geom_col(position = "dodge") +
  labs(x = NULL, y = "Deforestation within 2 km buffers (km²)", fill = NULL) +
  theme_minimal()
tot[, date := as.IDate(sprintf("%d-%02d-01", year, month))]
ggplot(tot, aes(date, km2, colour = defo_type)) +
  geom_line(linewidth = 0.7) +
  scale_x_date(date_breaks = "1 year", date_labels = "%Y") +
  labs(x = NULL, y = "Deforestation within 2 km buffers (km²)", colour = NULL) +
  theme_minimal()
realloc_jan2020_wide <- function(d, id = "static_id", cols = type_cols) {
  d <- copy(as.data.table(d))
  cols <- intersect(cols, names(d))
  d[, `:=`(year = as.integer(year), month = as.integer(month))]
  d[, (cols) := lapply(.SD, as.numeric), .SDcols = cols]
  
  # safety: make sure every id has all 12 months of 2020
  g <- CJ(tmp = unique(d[[id]]), year = 2020L, month = 1:12)
  setnames(g, "tmp", id)
  d <- merge(d, g, by = c(id, "year", "month"), all = TRUE)
  for (v in cols) set(d, which(is.na(d[[v]])), v, 0)
  
  for (v in cols) {
    adj <- paste0(v, "_adjusted")
    d[, jan_ := sum(get(v)[year == 2020L & month == 1L]), by = id]
    d[, (adj) := fcase(year == 2020L & month == 1L, jan_ / 12,
                       year == 2020L,                get(v) + jan_ / 12,
                       default = get(v))]
  }
  d[, jan_ := NULL]
  d[, time_code := year * 100L + month]
  setorderv(d, c(id, "year", "month"))
  d[]
}
check_realloc_wide <- function(out, cols = type_cols) {
  chk <- rbindlist(lapply(cols, function(v) out[year == 2020, .(
    type   = v,
    before = sum(get(v)),
    after  = sum(get(paste0(v, "_adjusted"))))]))
  print(chk)
  if (!isTRUE(all.equal(chk$before, chk$after))) stop("2020 totals changed in reallocation")
  message("OK: 2020 totals preserved for every type")
}
plot_realloc_wide <- function(out, cols = type_cols) {
  s <- rbindlist(lapply(cols, function(v) out[, .(
    type          = v,
    Original      = sum(get(v)) / 1e6,
    Redistributed = sum(get(paste0(v, "_adjusted"))) / 1e6), by = .(year, month)]))
  s[, date := as.IDate(sprintf("%d-%02d-01", year, month))]
  s <- melt(s, measure.vars = c("Original", "Redistributed"),
            variable.name = "Status", value.name = "km2")
  ggplot(s, aes(date, km2, colour = Status, linetype = Status)) +
    geom_line(linewidth = 0.8) +
    facet_wrap(~ type, ncol = 1, scales = "free_y") +
    scale_colour_manual(values = c(Original = "gray60", Redistributed = "firebrick")) +
    scale_linetype_manual(values = c(Original = "dashed", Redistributed = "solid")) +
    scale_x_date(date_breaks = "1 year", date_labels = "%Y") +
    labs(x = NULL, y = "Deforestation within 2 km buffers (km²)",
         title = "January 2020 redistribution") +
    theme_minimal() + theme(legend.position = "bottom")
}
defo_realloc <- realloc_jan2020_wide(defo_full)
check_realloc_wide(defo_realloc)
plot_realloc_wide(defo_realloc)
profile_ba <- rbind(
  defo_realloc[, .(km2 = sum(primary + secondary + other) / 1e6,
                   version = "Before reallocation"), by = .(year, month)],
  defo_realloc[, .(km2 = sum(primary_adjusted + secondary_adjusted + other_adjusted) / 1e6,
                   version = "After reallocation"), by = .(year, month)]
)
profile_ba[, version := factor(version, levels = c("Before reallocation", "After reallocation"))]
ggplot(profile_ba, aes(month, km2, colour = factor(year))) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 1.5) +
  facet_wrap(~ version, nrow = 1) +
  scale_x_continuous(breaks = 1:12, labels = month.abb) +
  labs(x = NULL, y = "Total deforestation within 2 km buffers (km²)", colour = "Year",
       title = "Monthly profile, all types combined") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# Seasonality profiles
seasonal_data <- melt(
  defo_realloc,
  id.vars = c("static_id", "year", "month"),
  measure.vars = paste0(type_cols, "_adjusted"),
  variable.name = "defo_type", value.name = "m2"
)[, .(total_km2 = sum(m2) / 1e6), by = .(month, defo_type)]
seasonal_data[, defo_type := sub("_adjusted", "", defo_type)]
ggplot(seasonal_data, aes(x = factor(month), y = total_km2, group = 1)) +
  geom_area(fill = "steelblue", alpha = 0.3) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "steelblue", size = 2) +
  facet_wrap(~ defo_type, ncol = 1, scales = "free_y") +
  scale_x_discrete(labels = month.abb) +
  theme_minimal() +
  labs(
    title = "Seasonality of Deforestation in the Brazilian Amazon",
    subtitle = "Monthly totals within 2 km locality buffers, 2019–2024 (post-2020 redistribution)",
    y = "Total area (km²)"
  ) +
  theme(panel.grid.minor = element_blank(), axis.title.x = element_blank())

# =================================================================
# Alert intensity distributions (seasonal profiles) by locality
# Uses output of locality_monthly_defo.R (Jan 2020 already reallocated)
# =================================================================

# -----------------------------------------------------------------
# Load reallocated locality-month data (complete grid, zeros included)
# -----------------------------------------------------------------
type_cols <- intersect(c("primary", "secondary", "other"), names(defo_realloc))

defo_long <- melt(defo_realloc,
                  id.vars = c("static_id", "year", "month"),
                  measure.vars = paste0(type_cols, "_adjusted"),
                  variable.name = "defo_type", value.name = "area")
defo_long[, defo_type := sub("_adjusted", "", defo_type)]

# -----------------------------------------------------------------
# Intensity function
#    zeros_as_unobserved = TRUE  -> only months with alerts enter the average
#    zeros_as_unobserved = FALSE -> months without alerts count as 0
#    (years with no deforestation at all are dropped either way)
# -----------------------------------------------------------------
analyze_deforest <- function(d, id = "static_id", zeros_as_unobserved = FALSE) {
  d <- as.data.table(d)
  if (zeros_as_unobserved) d <- d[area > 0]
  if (nrow(d) == 0) return(NULL)
  
  m <- d[, .(month_area = sum(area)), by = c(id, "year", "month")]
  m[, total_year_area := sum(month_area), by = c(id, "year")]
  m <- m[total_year_area > 0]
  m[, pct := month_area / total_year_area]
  
  out <- m[, .(mean_pct = mean(pct),
               calc_sd  = fcoalesce(sd(pct), 0)), by = c(id, "month")]
  out[, cv_scaled := fifelse(mean_pct > 0, (calc_sd / mean_pct) / 100, 0)]
  out[, normalized_intensity := mean_pct / sum(mean_pct), by = id]
  out[, calc_sd := NULL]
  setorderv(out, c(id, "month"))
  out[]
}

run_all_types <- function(zeros_as_unobserved) {
  rbindlist(lapply(type_cols, function(tp) {
    r <- analyze_deforest(defo_long[defo_type == tp], zeros_as_unobserved = zeros_as_unobserved)
    if (!is.null(r)) r[, defo_type := tp]
    r
  }))
}

# main version: zeros observed
results_zero  <- run_all_types(zeros_as_unobserved = FALSE)
# comparison version: zeros unobserved (Arisco et al.-style)
results_unobs <- run_all_types(zeros_as_unobserved = TRUE)

# -----------------------------------------------------------------
# Checks
# -----------------------------------------------------------------
# every locality should have all 12 months (zeros observed)
print(results_zero[, .N, by = .(defo_type, static_id)][, .N, by = .(defo_type, months = N)])

# each locality's intensities sum to 1
discrepancies <- results_zero[, .(sum_intensity = sum(normalized_intensity)),
                              by = .(defo_type, static_id)][abs(sum_intensity - 1) > 1e-10]
if (nrow(discrepancies) == 0) {
  message("Success: normalized_intensity sums to 1 for every locality and type.")
} else {
  warning("Discrepancies found in ", nrow(discrepancies), " locality-types.")
  print(head(discrepancies))
}

# coverage: localities with a profile per type
n_total <- uniqueN(defo_realloc$static_id)
coverage <- results_zero[, .(n_localities = uniqueN(static_id)), by = defo_type]
coverage[, pct := round(100 * n_localities / n_total, 1)]
print(coverage)
cat("Total localities:", n_total, "\n")

# -----------------------------------------------------------------
# Plot: intensities for 50 sampled localities (zeros observed)
# -----------------------------------------------------------------
common_locs <- Reduce(intersect, split(results_zero$static_id, results_zero$defo_type))
sample_50   <- sample(common_locs, min(50, length(common_locs)))

ggplot(results_zero[static_id %in% sample_50],
       aes(month, normalized_intensity, group = static_id)) +
  geom_line(alpha = 0.2, colour = "grey") +
  stat_summary(aes(group = 1), fun = mean, geom = "line", colour = "blue", linewidth = 1) +
  facet_wrap(~ defo_type) +
  scale_x_continuous(breaks = 1:12, labels = month.abb) +
  theme_minimal() +
  labs(title = "Seasonal intensity by deforestation type (50 sampled localities, zeros observed)",
       y = "Normalized intensity", x = NULL)

# -----------------------------------------------------------------
# Global seasonality profiles (zeros observed)
# -----------------------------------------------------------------
global_intensity <- results_zero[, .(mean_intensity = mean(normalized_intensity),
                                     sd_intensity   = sd(normalized_intensity)),
                                 by = .(defo_type, month)][order(defo_type, month)]
global_intensity[, month_label := factor(month, levels = 1:12, labels = month.abb)]
print(global_intensity[, .(profile_sum = sum(mean_intensity)), by = defo_type])  # should be 1

ggplot(global_intensity, aes(month_label, mean_intensity, group = 1)) +
  geom_ribbon(aes(ymin = mean_intensity - sd_intensity,
                  ymax = mean_intensity + sd_intensity),
              fill = "steelblue", alpha = 0.2) +
  geom_line(colour = "steelblue", linewidth = 1.2) +
  geom_point(colour = "steelblue", size = 2.5) +
  facet_wrap(~ defo_type, ncol = 1, scales = "free_y") +
  theme_minimal() +
  labs(title = "Modeled seasonality profile by deforestation type (zeros observed)",
       x = NULL, y = "Mean normalized intensity") +
  theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold"))

# -----------------------------------------------------------------
# Compare: zeros observed vs unobserved (a bit of a grey area)
# -----------------------------------------------------------------
compare <- rbind(
  results_unobs[, .(mean_intensity = mean(normalized_intensity)), by = .(defo_type, month)][, method := "Zeros unobserved"],
  results_zero[,  .(mean_intensity = mean(normalized_intensity)), by = .(defo_type, month)][, method := "Zeros observed"]
)
compare[, mean_intensity := mean_intensity / sum(mean_intensity), by = .(defo_type, method)]

ggplot(compare, aes(month, mean_intensity, colour = method)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  facet_wrap(~ defo_type, ncol = 1, scales = "free_y") +
  scale_x_continuous(breaks = 1:12, labels = month.abb) +
  labs(x = NULL, y = "Mean normalized intensity (rescaled to sum to 1)", colour = NULL,
       title = "Seasonal profile: zeros unobserved vs observed") +
  theme_minimal() + theme(legend.position = "bottom")

# Now allocate annual data to monthly level ------------------------------------
# =================================================================
# Allocate annual MapBiomas deforestation to months using the
# alert intensity distributions (Arisco et al.-style allocation)
#
# Requires from locality_alert_intensity.R:
#   analyze_deforest(), defo_long, results_zero (or results_unobs)
# =================================================================
# -----------------------------------------------------------------
# 1. Intensity profiles to use
#    MapBiomas annual data only has primary and secondary, so the
#    primary profile is built from primary + other alerts combined.
# -----------------------------------------------------------------
zeros_as_unobserved <- FALSE      # TRUE for the Arisco et al.-style profiles

prim_long <- defo_long[defo_type %in% c("primary", "other"),
                       .(area = sum(area)), by = .(static_id, year, month)]
sec_long  <- defo_long[defo_type == "secondary"]

intensity_prim <- analyze_deforest(prim_long, id = "static_id",
                                   zeros_as_unobserved = zeros_as_unobserved)
intensity_sec  <- analyze_deforest(sec_long,  id = "static_id",
                                   zeros_as_unobserved = zeros_as_unobserved)

global_profile <- function(intensity) {
  intensity[, .(mean_intensity = mean(normalized_intensity)), by = month][order(month)]
}
global_prim <- global_profile(intensity_prim)
global_sec  <- global_profile(intensity_sec)

# -----------------------------------------------------------------
# 2. Allocation function
#    annual:    one row per id x year, with the annual total in value_col (m2)
#    intensity: id x month profile (normalized_intensity, cv_scaled)
#    global:    month x mean_intensity fallback for ids without alerts
#    stochastic = TRUE adds the N(0, cv_scaled) term; FALSE uses the
#    expected profile (useful as a sensitivity check)
# -----------------------------------------------------------------
allocate_monthly <- function(annual, intensity, global, id, value_col,
                             stochastic = TRUE) {
  a <- as.data.table(annual)[, c(id, "year", value_col), with = FALSE]
  setnames(a, value_col, "annual_m2")
  a[is.na(annual_m2), annual_m2 := 0]
  
  # expand each id-year to 12 months
  ex <- a[rep(seq_len(.N), each = 12)]
  ex[, month := rep(1:12, times = nrow(a))]
  
  # join local and global profiles
  ex <- merge(ex, intensity[, c(id, "month", "normalized_intensity", "cv_scaled"), with = FALSE],
              by = c(id, "month"), all.x = TRUE)
  ex <- merge(ex, global, by = "month", all.x = TRUE)
  global_avg_cv <- mean(intensity$cv_scaled, na.rm = TRUE)
  
  # local profile if the id has any alert data, otherwise global
  ex[, has_data := any(!is.na(normalized_intensity)), by = c(id, "year")]
  ex[, final_intensity := fifelse(has_data, fcoalesce(normalized_intensity, 0), mean_intensity)]
  ex[, final_cv        := fifelse(has_data, fcoalesce(cv_scaled, 0), global_avg_cv)]
  ex[!is.finite(final_intensity), final_intensity := 0]
  ex[!is.finite(final_cv),        final_cv := 0]
  
  # stochastic draw, truncated at 0, renormalized to preserve the annual total
  if (stochastic) {
    ex[, draw := pmax(final_intensity + rnorm(.N, 0, final_cv), 0)]
  } else {
    ex[, draw := final_intensity]
  }
  ex[, sum_draw := sum(draw), by = c(id, "year")]
  ex[, share := fifelse(sum_draw > 0, draw / sum_draw, 1 / 12)]
  ex[, monthly_m2 := annual_m2 * share]
  
  ex[, c("normalized_intensity", "cv_scaled", "mean_intensity",
         "final_cv", "draw", "sum_draw") := NULL]
  setorderv(ex, c(id, "year", "month"))
  ex[]
}

check_allocation <- function(alloc, id, label) {
  v <- alloc[, .(diff = first(annual_m2) - sum(monthly_m2)), by = c(id, "year")]
  cat("\n", label, "- mass balance (should be ~0):\n"); print(summary(v$diff))
  cat(label, "- share using local profile:",
      round(100 * alloc[, mean(has_data)], 1), "%\n")
}

plot_seasonal <- function(alloc, label, colour) {
  s <- alloc[, .(total_km2 = sum(monthly_m2) / 1e6), by = month][order(month)]
  ggplot(s, aes(factor(month), total_km2, group = 1)) +
    geom_area(fill = colour, alpha = 0.2) +
    geom_line(colour = colour, linewidth = 1.2) +
    geom_point(colour = colour, size = 2) +
    scale_x_discrete(labels = month.abb) +
    theme_minimal() +
    labs(title = paste("Monthly seasonality profile:", label),
         x = NULL, y = "Total allocated deforestation (km²)") +
    theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold"))
}

# -----------------------------------------------------------------
# 3. Annual MapBiomas deforestation per locality (2 km buffers)
#    Needs: static_id, year, primary_deforest_m2, secondary_deforest_m2
# -----------------------------------------------------------------
annual_loc <- annual_defo
setnames(annual_loc, "unique_id", "static_id")

# make id types match the intensity tables before joining
annual_loc[, static_id := as(static_id, class(intensity_prim$static_id))]

prim_allocated <- allocate_monthly(annual_loc, intensity_prim, global_prim,
                                   id = "static_id", value_col = "primary_deforest_m2")
sec_allocated  <- allocate_monthly(annual_loc, intensity_sec,  global_sec,
                                   id = "static_id", value_col = "secondary_deforest_m2")

check_allocation(prim_allocated, "static_id", "Primary")
check_allocation(sec_allocated,  "static_id", "Secondary")

plot_seasonal(prim_allocated, "Primary deforestation",   "forestgreen")
plot_seasonal(sec_allocated,  "Secondary deforestation", "steelblue")

range(annual_loc$year)                                   # which years get allocated
mean(unique(annual_loc$static_id) %in% intensity_prim$static_id)   # share of localities with a local profile. Defaults to global if there is no local profile

# -----------------------------------------------------------------
# 4. Combine and save
# -----------------------------------------------------------------
monthly_alloc <- merge(
  prim_allocated[, .(static_id, year, month, primary_m2 = monthly_m2, has_data_prim = has_data)],
  sec_allocated[,  .(static_id, year, month, secondary_m2 = monthly_m2, has_data_sec = has_data)],
  by = c("static_id", "year", "month"), all = TRUE)
monthly_alloc[, time_code := year * 100L + month]

monthly_alloc <- monthly_alloc[which(monthly_alloc$year != '2002'),]
fwrite(monthly_alloc, file.path(out_dir, 'locality_monthly_allocated.csv'))



