# Libraries
# Buffers: every locality covariate is measured in a 2 km buffer around the locality. Some data file names
# below still say "7km" (and the monthly Alerta exports sit in a folder named predict_defo_deter): those are
# names left over from the original 7 km exports; the files themselves are 2 km (e.g. forest area never
# exceeds the 12.6 km2 of a 2 km buffer). The names are kept so the paths keep working.
# 7 km copy of src/data/1_merge.R (the 2 km original is left as it is). Reads the original 7 km exports, unzipped
# from data/Archive.zip into data/predict_sevenkm, and writes to ~/pixelMalariaBrazil_secrets/sevenkm (docs/buffer_radius.md).
# Run from any folder: Rscript src/data/sevenkm/1_merge.R. BUFFER_KM=2 is refused if it would overwrite the 2 km outputs.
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
library(scales)
library(viridis)
library(units)
set.seed(0)

# Load locality shape files. Note that the area of each point is now the same: 153.9 km²
locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf")

# Case
# d_1 <- fread('~/malaria/weekly/out/d_1.csv')
# dmm <- d_1[d_1$case==1] %>%
#   group_by(MUN_INFE, LOC_INFE, month, year) %>%
#   summarise(cases=sum(case),
#             imported_diff_uf=sum(imported_diff_uf),
#             imported_same_uf=sum(imported_same_uf),
#             imported_intl=sum(imported_intl),
#             local=sum(local),
#             urban_cases=sum(urban_inf_loc),
#             settlement_cases=sum(settlement_proj_inf_loc),
#             indigenous_cases=sum(indigenous_inf_loc),
#             garimpo_cases=sum(garimpo_inf_loc),
#             rural_cases=sum(rural_inf_loc))
# fwrite(dmm, '~/pixelMalariaBrazil_secrets/locality_case.csv')
locality_case <- fread('~/pixelMalariaBrazil_secrets/locality_case.csv')
locality_case <- locality_case[which(locality_case$year >= 2003 & locality_case$year <= 2024),]
#colSums(is.na(locality_case))
locality_case <- locality_case[!is.na(MUN_INFE) & !is.na(LOC_INFE)]
# Check there is one per year and month
dups <- locality_case[, .N, by = .(MUN_INFE, LOC_INFE, year, month)][N > 1]
nrow(dups)   # 0 = already aggregated, so the step is redundant
locality_case$unique_id <- paste0(locality_case$MUN_INFE, '_', locality_case$LOC_INFE)

# Deforestation
defo <- fread(file.path(out_dir, 'locality_monthly_allocated.csv'))
defo <- defo %>% 
  rename(unique_id = static_id)

library(data.table)
edge_dir <- file.path(in_dir, "predict_edge")
e2 <- rbindlist(lapply(list.files(edge_dir, full.names = TRUE), fread))
max_2km_ha <- pi * BUFFER_KM^2 * 100                         # circle area in ha (1256.6 at 2 km)
cat("Max edge:", max(e2$edge_ha, na.rm = TRUE), "ha  (limit", round(max_2km_ha, 1), ")\n")
cat("Rows over the limit:", e2[edge_ha > max_2km_ha * 1.03, .N], "\n")

# Population
gather_data <- function(directory, is_annual) {
  if (is_annual) {
    batches <- c(2003:2024)
  } else {
    batches <- c(1:10)
  }
  for (batch in batches) {
    batch_data <- fread(paste0(directory, batch, '.csv'))
    if (batch == 1 | batch == 2003) {
      tot_data <- batch_data
    } else {
      tot_data <- rbind(tot_data, batch_data)
    }
  }
  if ('year' %in% colnames(tot_data)) {
    tot_data <- tot_data[which(tot_data$year > 2002 & tot_data$year < 2025),]
  }
  return(tot_data)
}
pop <- gather_data(file.path(in_dir, 'predict_pop/Buffer7km_LandScan_2002_2024_B'), FALSE)

# Climate
clim <- gather_data(file.path(in_dir, 'predict_climate/Climate_ERA5_Monthly_7km_'), TRUE)

# Edge
edge <- gather_data(file.path(in_dir, 'predict_edge/Forest_Edge_7km_2002_2024_B'), FALSE)

# Forest
forest <- gather_data(file.path(in_dir, 'predict_forest/MapBiomas_Forest_7km_2003_2024_B'), FALSE)

# Roads
roads <- gather_data(file.path(in_dir, 'predict_roads/Road_Length_7km_B'), FALSE)

# Check data loss
loc_ids <- unique(as.character(locs$unique_id))
datasets <- list(
  cases  = locality_case,
  defo   = defo,
  pop    = pop,
  clim   = clim,
  edge   = edge,
  forest = forest,
  roads  = roads
)
coverage <- rbindlist(lapply(names(datasets), function(nm) {
  ids <- unique(as.character(datasets[[nm]]$unique_id))
  data.table(
    dataset       = nm,
    n_ids         = length(ids),
    n_matched     = sum(ids %in% loc_ids),
    pct_of_locs   = round(100 * mean(loc_ids %in% ids), 1),   # % of locs present in dataset
    n_not_in_locs = sum(!ids %in% loc_ids)                    # ids in dataset but not in locs
  )
}))
print(coverage)
cat("Total localities in locs:", length(loc_ids), "\n")

# Merge
loc_ids <- unique(as.character(locs$unique_id))
years   <- 2003:2024

# base grid: every locality x every month
merged <- CJ(unique_id = loc_ids, year = years, month = 1:12)

datasets <- list(
  cases  = locality_case,
  defo   = defo,
  pop    = pop,
  clim   = clim,
  edge   = edge,
  forest = forest,
  roads  = roads
)

# columns to drop before merging (GEE export artifacts and redundant ids)
drop_cols <- c("system:index", ".geo", "static_id", "MUN_INFE", "LOC_INFE", "time_code")

for (nm in names(datasets)) {
  d <- as.data.table(copy(datasets[[nm]]))
  d[, unique_id := as.character(unique_id)]
  d <- d[unique_id %in% loc_ids]
  d[, intersect(drop_cols, names(d)) := NULL]
  
  keys <- intersect(c("unique_id", "year", "month"), names(d))
  for (k in setdiff(keys, "unique_id")) set(d, j = k, value = as.integer(d[[k]]))
  if ("year" %in% keys) d <- d[year %in% years]
  
  # duplicated keys would multiply rows in the merge
  n_dup <- d[, .N, by = keys][N > 1, .N]
  if (n_dup > 0) stop(nm, ": ", n_dup, " duplicated ", paste(keys, collapse = "/"), " combinations")
  
  # prefix value columns only if their names clash with existing ones
  vals  <- setdiff(names(d), keys)
  clash <- intersect(vals, names(merged))
  if (length(clash)) setnames(d, clash, paste0(nm, "_", clash))
  
  merged <- merge(merged, d, by = keys, all.x = TRUE)
  cat(sprintf("%-7s joined on %-24s (%d columns added)\n",
              nm, paste(keys, collapse = " + "), length(vals)))
}

setorder(merged, unique_id, year, month)

# localities with no reported cases in a month = 0 cases
case_cols <- c("cases", "imported_diff_uf", "imported_same_uf", "imported_intl", "local",
               "urban_cases", "settlement_cases", "indigenous_cases", "garimpo_cases", "rural_cases")
case_cols <- intersect(case_cols, names(merged))
for (v in case_cols) set(merged, which(is.na(merged[[v]])), v, 0)

# checks
stopifnot(nrow(merged) == length(loc_ids) * length(years) * 12)
na_share <- round(100 * colMeans(is.na(merged)), 1)
print(na_share[na_share > 0])   # % missing per column (excluding case columns, now 0-filled)

# Fix 9 localities
miss <- merged[is.na(temp_c_monthly_max) | is.na(precip_mm_monthly_total)]

uniqueN(miss$unique_id)                       # how many localities affected
miss[, .N, by = unique_id][order(-N)][1:10]   # 264 = missing in every month
miss[, .N, by = .(year, month)][order(-N)][1:10]
miss[, .N, by = unique_id]   # should show 9 localities, each with N = 264
# ids of the localities missing climate
# (if you already ran the fill, bad will be empty, so use donor$unique_id instead)
bad <- unique(merged[is.na(temp_c_monthly_max) | is.na(precip_mm_monthly_total), unique_id])
if (length(bad) == 0 && exists("donor")) bad <- donor$unique_id
length(bad)   # 9
merged  <- merged[!unique_id %in% bad]
loc_ids <- setdiff(loc_ids, bad)
locs    <- locs[!as.character(locs$unique_id) %in% bad, ]
# checks
stopifnot(!anyNA(merged[, .(temp_c_monthly_max, precip_mm_monthly_total)]))
stopifnot(nrow(merged) == length(loc_ids) * length(years) * 12)

# All to km2
m2_cols <- grep("_m2$", names(merged), value = TRUE)
ha_cols <- grep("_ha$", names(merged), value = TRUE)
merged[, (m2_cols) := lapply(.SD, function(x) x / 1e6), .SDcols = m2_cols]   # 1 km² = 1,000,000 m²
merged[, (ha_cols) := lapply(.SD, function(x) x / 100), .SDcols = ha_cols]   # 1 km² = 100 ha
setnames(merged, c(m2_cols, ha_cols),
         sub("_(m2|ha)$", "_km2", c(m2_cols, ha_cols)))
names(merged)[grepl("_km2$", names(merged))]

# Divide by area
buffer_km2 <- pi * BUFFER_KM^2   

km2_cols <- grep("_km2$", names(merged), value = TRUE)
merged[, (sub("_km2$", "_prop", km2_cols)) := lapply(.SD, function(x) x / buffer_km2),
       .SDcols = km2_cols]

# check: proportions should lie between 0 and 1
merged[, lapply(.SD, range, na.rm = TRUE), .SDcols = patterns("_prop$")]

# # Simple distribution plot
# prop_long <- melt(merged[, .(primary_prop, secondary_prop, edge_prop, forest_area_prop)],
#                   measure.vars = 1:4, variable.name = "variable", value.name = "value")
# 
# zero_share <- prop_long[, .(pct_zero = round(100 * mean(value == 0, na.rm = TRUE), 1)), by = variable]
# prop_long <- merge(prop_long, zero_share, by = "variable")
# prop_long[, label := paste0(variable, " (", pct_zero, "% zeros)")]
# 
# ggplot(prop_long[value > 0], aes(value)) +
#   geom_histogram(bins = 50, fill = "steelblue", colour = "white") +
#   facet_wrap(~ label, nrow = 1, scales = "free") +
#   labs(x = "Proportion of 2 km buffer", y = "Locality-months") +
#   theme_minimal()

# Add conservation area (conservation and indigenous lands)
buffers <- st_buffer(st_transform(locs, 5880), BUFFER_KM * 1000)   # same buffers as the exports
st_agr(buffers) <- "constant"
bb <- st_bbox(buffers)

# geobr 2.x needs a date. The 2 km build used older defaults (conservation units 201909, indigenous land 201907) that
# can no longer be downloaded; these are the closest available. At 2 km they reproduce the 2 km merged.csv values
# for 84% (units) and 86% (indigenous land; the rest within 0.23 km²) of localities.
uc <- read_conservation_units(date = 202402, showProgress = FALSE) |> st_transform(5880) |> st_make_valid() |> st_crop(bb)
ti <- read_indigenous_land(year = 2019, showProgress = FALSE) |> st_transform(5880) |> st_make_valid() |> st_crop(bb)

area_within <- function(buffers, polys) {
  p <- st_sf(geometry = st_geometry(polys))
  st_agr(p) <- "constant"
  
  # only buffers that touch any polygon (fast, uses spatial index)
  hit <- lengths(st_intersects(buffers, p)) > 0
  b   <- buffers[hit, "unique_id"]
  
  # small pieces: each buffer clipped by each polygon it overlaps
  i <- st_intersection(b, p)
  i <- st_collection_extract(i, "POLYGON", warn = FALSE)
  
  # dissolve overlaps within each buffer, then measure
  i <- i |> group_by(unique_id) |> summarise(do_union = TRUE)
  out <- data.table(unique_id = as.character(i$unique_id),
                    km2 = as.numeric(st_area(i)) / 1e6)
  
  res <- merge(data.table(unique_id = as.character(buffers$unique_id)),
               out, by = "unique_id", all.x = TRUE)
  res[is.na(km2), km2 := 0][]
}

prot <- area_within(buffers, uc)[, .(unique_id, uc_km2 = km2)]
prot <- merge(prot, area_within(buffers, ti)[, .(unique_id, ti_km2 = km2)], by = "unique_id")
# geobr 2.x names the geometry column "geometry", not "geom"
prot <- merge(prot, area_within(buffers, st_sf(geometry = c(st_geometry(uc), st_geometry(ti))))[, .(unique_id, protected_km2 = km2)],
              by = "unique_id")
prot[, protected_prop := protected_km2 / (pi * BUFFER_KM^2)]

merged <- merge(merged, prot, by = "unique_id", all.x = TRUE)

# Case variables
setorder(merged, unique_id, year, month)

# -----------------------------------------------------------------
# Imported share of cases
# -----------------------------------------------------------------
merged[, imported := imported_diff_uf + imported_same_uf + imported_intl]
merged[, imp_share := fifelse(imported + local > 0, imported / (imported + local), 0)]

# -----------------------------------------------------------------
# Percentage of cases by locality type
# -----------------------------------------------------------------
type_cols <- c("settlement_cases", "indigenous_cases", "garimpo_cases", "rural_cases", "urban_cases")
merged[, (paste0(type_cols, "_perc")) := lapply(.SD, function(x) fifelse(cases > 0, x / cases, 0)),
       .SDcols = type_cols]

# -----------------------------------------------------------------
# Lag by one month within each locality (see note below)
# -----------------------------------------------------------------
lag_cols <- c("imp_share", paste0(type_cols, "_perc"))
merged[, (paste0(lag_cols, "_lag1")) := lapply(.SD, shift, n = 1), by = unique_id, .SDcols = lag_cols]

# optional: standardize for the model
merged[, imp_share_lag1_s := as.numeric(scale(imp_share_lag1))]

# Time trend
setorder(merged, unique_id, year, month)

merged[, loc_idx  := as.integer(factor(unique_id))]                   # 1..n localities
merged[, time_idx := as.integer(factor(year * 100L + month))]         # 1..264 months
merged[, year_idx := year - min(year) + 1L]                           # 1..22 years

# locality x month interaction
merged[, loc_time_idx := .GRP, by = .(loc_idx, time_idx)]

uniqueN(merged$loc_time_idx) == nrow(merged)   # TRUE: one level per row

# Re-add state
uf <- as.data.table(st_drop_geometry(locs))[, .(unique_id = as.character(unique_id), UF_IBGE)]
stopifnot(!anyDuplicated(uf$unique_id))   # one state per locality

merged <- merge(merged, uf, by = "unique_id", all.x = TRUE)

# checks
merged[, sum(is.na(UF_IBGE))]                    # should be 0
merged[month == 1 & year == 2003, table(UF_IBGE)]   # localities per state

# index for INLA (state-level effects or per-state models)
merged[, state_idx := as.integer(factor(UF_IBGE))]

# Lags -------------------------------------------------------------------------
setorder(merged, unique_id, year, month)

# -----------------------------------------------------------------
# 1. One-month lags (within each locality)
# -----------------------------------------------------------------
lag_vars <- c("primary_prop", "secondary_prop", "temp_c_monthly_max", "precip_mm_monthly_total")
merged[, (paste0(lag_vars, "_lag1")) := lapply(.SD, shift, n = 1), by = unique_id, .SDcols = lag_vars]

# -----------------------------------------------------------------
# 2. Change in deforestation over the past year (from lagged values)
# -----------------------------------------------------------------
roll12 <- function(x) {
  cs <- cumsum(fcoalesce(x, 0))
  cs - shift(cs, 12, fill = 0)
}

merged[, `:=`(
  sum_last_12_pri = roll12(primary_prop_lag1),
  sum_last_12_sec = roll12(secondary_prop_lag1)
), by = unique_id]

merged[, `:=`(
  sum_prev_12_pri = shift(sum_last_12_pri, 12),
  sum_prev_12_sec = shift(sum_last_12_sec, 12)
), by = unique_id]

merged[, `:=`(
  deforestation_change_12mo_period_primary   = sum_last_12_pri - fcoalesce(sum_prev_12_pri, 0),
  deforestation_change_12mo_period_secondary = sum_last_12_sec - fcoalesce(sum_prev_12_sec, 0)
)]

# -----------------------------------------------------------------
# 3. Checks
# -----------------------------------------------------------------
# first month of each locality has NA lags (no previous month)
merged[, .(n_na_lag = sum(is.na(primary_prop_lag1))), by = .(year, month)][n_na_lag > 0]

# inspect one locality
if (interactive()) View(merged[unique_id == merged$unique_id[1],
            .(unique_id, year, month, primary_prop, primary_prop_lag1,
              sum_last_12_pri, sum_prev_12_pri, deforestation_change_12mo_period_primary,
              temp_c_monthly_max, temp_c_monthly_max_lag1)])

# Add in ONI
soi <- read.csv(file="~/Desktop/secDef/InteriorEdge/data/ONI/oniMonthly.csv")
colnames(soi)[2] <- 'year'
colnames(soi)[3] <- 'month'
soi <- as.data.table(soi)
soi[, `:=`(year = as.integer(year), month = as.integer(month))]
setorder(soi, year, month)

soi[, ONI_lag1 := shift(ONI, 1)]

merged <- merge(merged, soi[, .(year, month, ONI_lag1)], by = c("year", "month"), all.x = TRUE)
setorder(merged, unique_id, year, month)

merged[, sum(is.na(ONI_lag1))]   # should be 0

# Write merged
fwrite(merged, file.path(out_dir, 'merged.csv'))

