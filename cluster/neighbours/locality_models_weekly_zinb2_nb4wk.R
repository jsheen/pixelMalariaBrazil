# NEIGHBOUR VARIANT, 4-WEEK WINDOWS (cases within 10 km over the last 4 weeks, and the change from the 4 weeks before; file
# neighbour_features_10km_4wk.csv.gz from neighbour_features.py --weekly --window 4). Otherwise as (copy of cluster/zinb2/locality_models_weekly_zinb2.R): adds nb10_log_lag1 and nb10_change, cases in the localities within 10 km
# last period and their change (DATA_DIR/neighbour_features_10km_4wk.csv.gz, pipeline/neighbours/neighbour_features.py),
# as standardized fixed effects next to the mining terms. Otherwise unchanged.
# ZINB2 VARIANT (copy of cluster/weekly/locality_models_weekly.R): family zeroinflatednbinomial2, whose chance of a structural zero falls as the
# expected count rises, p0 = 1 - (mu / (1 + mu))^alpha, instead of one p0 for every locality (zeroinflatednbinomial0).
# Y is then 0 with probability p0, else NB(mu, size) (zeros possible), so E[Y] = mu * (mu / (1 + mu))^alpha.
# =================================================================
# WEEKLY All-states INLA hold-out fit, with case lags and mining (weekly copy of cluster/locality_models.R run
# with CASE_LAGS=1 MINING=1 TRAIN_END_YEAR=2023, the fit behind results/holdout_2km/train2023/caselags/mining).
#
#   Rscript --vanilla locality_models_weekly.R          (see run_weekly_inla.sh)
#
#   DATA_DIR        folder with merged.csv.gz and mining_features.csv.gz   (default ~/pixelMalariaBrazil_secrets/twokm_weekly)
#   OUT_DIR         results folder              (default ~/pixelMalariaBrazil/results/weekly/holdout_2km/train2023)
#   TRAIN_END_YEAR  last epi year fitted        (default 2023; 2024 is the hold-out)
#   START_RDS       starting values (internal scale); default: the monthly All fit with case lags and mining
#   TOLERANCE       optimiser tolerance         (default 0.005, as the monthly hold-out fits were run)
#   FIX_RHO         a monthly fit folder (with All_theta_mode.rds and All_prep.rds): fix the AR1 correlation of each
#                   binned climate curve at that fit's value, rescaled to the weekly bin width so the smoothness per
#                   degree / mm / ONI unit is the same (rho_weekly = rho_monthly ^ (weekly width / monthly width));
#                   only the curves' precisions are estimated (7 hyperparameters instead of 10). Default: off.
#   STUPID_SEARCH   0 = don't restart the Hessian when it finds a slightly better point (INLA's stupid.search off);
#                   the fit then always finishes. Default 1 (INLA's default).
#
# Same model as the monthly fit, week for month:
#   case lags    log(1 + cases last week), log(1 + mean weekly cases over the previous 52 weeks), no cases last week
#   climate      weekly max temperature and rainfall two weeks back (_lag2: ERA5-Land arrives ~5 days late), ONI_lag1
#   deforestation 52-week change instead of 12-month; edge change = edge_prop minus 52 weeks earlier, lagged a week
#   mining       mine_map_w10, mine_alerta_w10 (pipeline/weekly/mining_features.py: 52-week Alerta window)
#   seasonality  the All curve, evaluated at the week's position in the year in months (week 1 = 0.6, week 52 = 12.4)
#   year         factor(epi year)
# =================================================================
set.seed(324)
library(data.table)
library(sf)
library(spdep)
library(INLA)

data_dir  <- Sys.getenv("DATA_DIR", "~/pixelMalariaBrazil_secrets/twokm_weekly")
out_dir   <- paste0(sub("/+$", "", Sys.getenv("OUT_DIR", "~/pixelMalariaBrazil/results/weekly/holdout_2km/train2023")), "/")
train_end <- as.integer(Sys.getenv("TRAIN_END_YEAR", "2023"))
inla_tol  <- as.numeric(Sys.getenv("TOLERANCE", "0.005"))
fix_rho   <- Sys.getenv("FIX_RHO")
stupid    <- Sys.getenv("STUPID_SEARCH", "1") != "0"
cat("Fixed climate correlations from:", if (nzchar(fix_rho)) fix_rho else "no (estimated)", "\nstupid.search:", stupid, "\n")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
cat("Data:", data_dir, "\nResults:", out_dir, "\nTraining on epi years up to", train_end, "\n")

# -----------------------------------------------------------------
# 1. Data
# -----------------------------------------------------------------
raw_cols <- c("unique_id", "year", "week", "cases", "UF_IBGE", "primary_prop_lag1", "secondary_prop_lag1",
              "deforestation_change_52wk_period_primary", "forest_area_prop", "population", "protected_prop",
              "unpaved_km", "paved_km", "edge_prop", "temp_c_weekly_max_lag2", "precip_mm_weekly_total_lag2", "ONI_lag1")
merged <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "merged.csv.gz")))), select = raw_cols)
merged[, unique_id := as.character(unique_id)]
mf <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "mining_features.csv.gz")))),
            select = c("unique_id", "year", "week", "mine_map_w10", "mine_alerta_w10"))
mf[, unique_id := as.character(unique_id)]
merged <- merge(merged, mf, by = c("unique_id", "year", "week"), all.x = TRUE); rm(mf)
merged[is.na(mine_map_w10), mine_map_w10 := 0][is.na(mine_alerta_w10), mine_alerta_w10 := 0]
nf <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "neighbour_features_10km_4wk.csv.gz")))),
            select = c("unique_id", "year", "week", "nb10_log_lag1", "nb10_change"))
nf[, unique_id := as.character(unique_id)]
merged[, unique_id := as.character(unique_id)]
merged <- merge(merged, nf, by = c("unique_id", "year", "week"), all.x = TRUE); rm(nf)
cat("Neighbour terms: nb10_log_lag1, nb10_change\n")

locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)
locs$unique_id <- as.character(locs$unique_id)
drop_ids <- as.character(fread("~/pixelMalariaBrazil_secrets/dropped_localities_coords.csv")$unique_id)
cat("Dropping", uniqueN(merged[unique_id %in% drop_ids, unique_id]), "localities with coordinate errors\n")
merged <- merged[!unique_id %in% drop_ids & UF_IBGE != 23]        # Ceará is not in the Legal Amazon
locs_m <- st_transform(locs[locs$unique_id %in% unique(merged$unique_id), ], 5880)
gc()

# consecutive week index within the panel (the panel is complete: every locality has every week)
wk <- unique(merged[, .(year, week)])[order(year, week)][, t := .I]
merged <- merge(merged, wk, by = c("year", "week"))
setorder(merged, unique_id, t)
if (anyDuplicated(merged[, .(unique_id, t)])) stop("Duplicate locality-weeks")

merged[, edge_change_lag1 := shift(edge_prop - shift(edge_prop, 52L), 1L), by = unique_id][, edge_prop := NULL]

# case lags, from the full series before the hold-out split
merged[, `:=`(ok1  = (t - shift(t, 1L))  == 1L,
              ok52 = (t - shift(t, 52L)) == 52L,
              lag1 = shift(cases, 1L),
              m52  = frollmean(shift(cases, 1L), n = 52L, align = "right")), by = unique_id]
merged[, `:=`(log_cases_lag1 = fifelse(ok1  %in% TRUE, log1p(lag1), NA_real_),
              log_cases_m52  = fifelse(ok52 %in% TRUE, log1p(m52),  NA_real_),
              zero_lag1      = fifelse(ok1  %in% TRUE, as.numeric(lag1 == 0), NA_real_))]
merged[, c("ok1", "ok52", "lag1", "m52") := NULL]

# -----------------------------------------------------------------
# 2. Model inputs
# -----------------------------------------------------------------
fixed_vars   <- c("primary_prop_lag1", "secondary_prop_lag1", "deforestation_change_52wk_period_primary",
                  "forest_area_prop", "population", "protected_prop", "unpaved_km", "paved_km", "edge_change_lag1",
                  "mine_map_w10", "mine_alerta_w10", "nb10_log_lag1", "nb10_change")
climate_vars <- c("temp_c_weekly_max_lag2", "precip_mm_weekly_total_lag2", "ONI_lag1")
lag_vars     <- c("log_cases_lag1", "log_cases_m52", "zero_lag1")

keep <- c("unique_id", "year", "week", "cases", fixed_vars, climate_vars, lag_vars)
d <- merged[, ..keep]; rm(merged); gc()
d <- d[complete.cases(d[, c(fixed_vars, climate_vars, lag_vars), with = FALSE])]
d <- d[year <= train_end]
cat("Rows:", nrow(d), " Localities:", uniqueN(d$unique_id), " Cases:", sum(d$cases), "\n")

use_vars <- fixed_vars[vapply(fixed_vars, function(v) sd(d[[v]]) > 0, logical(1))]
dropped  <- setdiff(fixed_vars, use_vars)
if (length(dropped)) cat("Dropped (no variation):", paste(dropped, collapse = ", "), "\n")
scale_info <- data.table(var  = use_vars,
                         mean = vapply(use_vars, function(v) mean(d[[v]]), numeric(1)),
                         sd   = vapply(use_vars, function(v) sd(d[[v]]),   numeric(1)))
d[, (paste0("z_", use_vars)) := lapply(.SD, function(x) as.numeric(scale(x))), .SDcols = use_vars]
d[, (use_vars) := NULL]

ids <- sort(unique(d$unique_id))
pts <- locs_m[match(ids, locs_m$unique_id), ]
nb  <- make.sym.nb(knn2nb(knearneigh(st_coordinates(pts), k = 6)))
graph_file <- file.path(tempdir(), "loc_All_weekly.graph")
nb2INLA(graph_file, nb)
d[, loc_idx := match(unique_id, ids)]

week_to_month <- function(week) (week - 0.5) * 12 / (365.2425 / 7) + 0.5          # position in the year, in months
all_curve     <- function(m) (1.193519 - 0.8383214) / 2 * cos(pi / 5 * (m - 8.033213)) + 1.02
d[, month_control_cosine := all_curve(week_to_month(week))]

equal_bins <- function(x, n) { grid <- seq(min(x), max(x), length.out = n); list(grid = grid, grouped = grid[findInterval(x, grid, all.inside = TRUE)]) }
tb <- equal_bins(d$temp_c_weekly_max_lag2,      26); d[, tmax_grouped := tb$grouped]; tmax_grid <- tb$grid
pb <- equal_bins(d$precip_mm_weekly_total_lag2, 26); d[, ptot_grouped := pb$grouped]; ptot_grid <- pb$grid
ob <- equal_bins(d$ONI_lag1,                    51); d[, ONI_grouped  := ob$grouped]; ONI_grid  <- ob$grid
d[, c(climate_vars, "unique_id") := NULL]; gc()

pc_ar1_prior <- list(prec = list(prior = "pc.prec", param = c(2, 0.01)), rho = list(prior = "pc.cor0", param = c(0.5, 0.5)))
bym2_prior   <- list(prec = list(prior = "pc.prec", param = c(2, 0.01)), phi = list(prior = "pc", param = c(0.5, 2/3)))

# FIX_RHO: each climate curve's AR1 correlation fixed at the monthly fit's, rescaled to the weekly bin width
# (an AR1's correlation k bins apart is rho^k, so equal smoothness per unit means rho_w = rho_m ^ (width_w / width_m))
h_tmax <- h_ptot <- h_ONI <- pc_ar1_prior
fixed_rho <- NULL
if (nzchar(fix_rho)) {
  mth   <- readRDS(file.path(path.expand(fix_rho), "All_theta_mode.rds"))
  mprep <- readRDS(file.path(path.expand(fix_rho), "All_prep.rds"))
  fixed_rho <- rbindlist(lapply(c(tmax = "tmax", ptot = "ptot", ONI = "ONI"), function(k) {
    nm <- paste0("Rho_intern for ", k, "_grouped")
    if (!nm %in% names(mth)) stop("No '", nm, "' in ", fix_rho, "/All_theta_mode.rds")
    rho_m <- tanh(mth[[nm]] / 2)
    ratio <- diff(get(paste0(k, "_grid"))[1:2]) / diff(mprep[[paste0(k, "_grid")]][1:2])
    rho_w <- sign(rho_m) * abs(rho_m)^ratio
    data.table(curve = k, rho_monthly = rho_m, width_ratio = ratio, rho_weekly = rho_w, rho_intern = 2 * atanh(rho_w))
  }))
  print(fixed_rho)
  fix_h <- function(k) list(prec = pc_ar1_prior$prec, rho = list(initial = fixed_rho[curve == k, rho_intern], fixed = TRUE))
  h_tmax <- fix_h("tmax"); h_ptot <- fix_h("ptot"); h_ONI <- fix_h("ONI")
}

form <- cases ~ 1 +
  z_primary_prop_lag1 + z_secondary_prop_lag1 + z_deforestation_change_52wk_period_primary +
  z_forest_area_prop + z_primary_prop_lag1:z_forest_area_prop + z_edge_change_lag1 + z_protected_prop +
  z_population + z_unpaved_km + z_paved_km +
  month_control_cosine + factor(year) +
  f(tmax_grouped, model = "ar1", values = tmax_grid, hyper = h_tmax) +
  f(ptot_grouped, model = "ar1", values = ptot_grid, hyper = h_ptot) +
  f(ONI_grouped,  model = "ar1", values = ONI_grid,  hyper = h_ONI) +
  f(loc_idx, model = "bym2", graph = graph_file, scale.model = TRUE, adjust.for.con.comp = TRUE, hyper = bym2_prior) +
  z_mine_map_w10 + z_mine_alerta_w10 + z_nb10_log_lag1 + z_nb10_change +
  log_cases_lag1 + log_cases_m52 + zero_lag1
drop_terms <- paste0("z_", dropped)
if (any(c("primary_prop_lag1", "forest_area_prop") %in% dropped)) drop_terms <- c(drop_terms, "z_primary_prop_lag1:z_forest_area_prop")
if (length(drop_terms)) form <- update(form, as.formula(paste(". ~ . -", paste(drop_terms, collapse = " - "))))
print(form)

# starting values: the monthly All fit with case lags and mining (same 10 hyperparameters)
start_rds <- Sys.getenv("START_RDS", "~/pixelMalariaBrazil/results/holdout_2km/train2023/caselags/mining/All_theta_mode.rds")
theta0 <- if (file.exists(path.expand(start_rds))) readRDS(path.expand(start_rds)) else NULL
# with fixed correlations the fit has 7 hyperparameters: drop the 3 correlations from a 10-value start
if (!is.null(fixed_rho) && length(theta0) == 10) {
  rho_pos <- if (!is.null(names(theta0))) grep("^Rho_intern for", names(theta0)) else c(4L, 6L, 8L)
  theta0 <- theta0[-rho_pos]
}
# zinb2: the old fit's zero-probability start becomes log(alpha) = ALPHA_START (default 0, alpha = 1)
if (!is.null(theta0)) {
  zp <- if (!is.null(names(theta0))) grep("zero-probability", names(theta0)) else 2L
  if (length(zp) == 1) theta0[zp] <- as.numeric(Sys.getenv("ALPHA_START", "0"))
}
cat("Starting values:", if (is.null(theta0)) "none (INLA default)" else paste(start_rds, ":", paste(round(theta0, 3), collapse = ", ")), "\n")

n_cpu <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "6"))
inla_threads <- paste0(max(1, n_cpu %/% 2), ":2")
cat("INLA threads:", inla_threads, "\n")

# -----------------------------------------------------------------
# 3. Fit (as the monthly All fit: gaussian strategy, empirical Bayes)
# -----------------------------------------------------------------
t0 <- Sys.time()
res <- inla(form, family = "zeroinflatednbinomial2", data = d,
            inla.mode = "compact",
            control.mode = if (!is.null(theta0)) list(theta = unname(theta0), restart = TRUE) else list(),
            control.compute = list(dic = FALSE, waic = FALSE, cpo = FALSE, config = FALSE, return.marginals.predictor = FALSE),
            control.predictor = list(compute = FALSE),
            control.inla = list(strategy = "gaussian", int.strategy = "eb", tolerance = inla_tol, stupid.search = stupid),
            num.threads = inla_threads, verbose = TRUE, safe = TRUE)
cat("Fit time:", format(Sys.time() - t0), "\n")

sf_ <- res$summary.fixed
irr <- data.table(term = rownames(sf_), IRR = exp(sf_$mean), IRR_lower = exp(sf_$`0.025quant`),
                  IRR_median = exp(sf_$`0.5quant`), IRR_upper = exp(sf_$`0.975quant`), log_mean = sf_$mean, log_sd = sf_$sd)
fwrite(irr, paste0(out_dir, "All_locality.csv"))
fwrite(data.table(term = rownames(res$summary.hyperpar), res$summary.hyperpar), paste0(out_dir, "All_locality_hyperpar.csv"))
saveRDS(res$mode$theta, paste0(out_dir, "All_theta_mode.rds"))
# only what predict_holdout_weekly.R needs (the full fit object of 17M rows is not kept)
saveRDS(list(summary.fixed = res$summary.fixed, summary.hyperpar = res$summary.hyperpar,
             summary.random = res$summary.random[c("tmax_grouped", "ptot_grouped", "ONI_grouped", "loc_idx")]),
        paste0(out_dir, "All_fit_summary.rds"))
saveRDS(list(state = "All", train_end = train_end, use_vars = use_vars, dropped = dropped, scale_info = scale_info,
             ids = ids, tmax_grid = tmax_grid, ptot_grid = ptot_grid, ONI_grid = ONI_grid, fixed_vars = fixed_vars,
             climate_vars = climate_vars, lag_vars = lag_vars, case_lags = TRUE, mining = TRUE, weekly = TRUE,
             fixed_rho = fixed_rho, stupid_search = stupid, tolerance = inla_tol),
        paste0(out_dir, "All_prep.rds"))
print(irr[!grepl("^factor\\(year\\)", term)])
cat("Wrote", out_dir, "\n")
