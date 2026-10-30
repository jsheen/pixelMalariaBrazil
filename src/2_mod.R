# =================================================================
# Locality-level INLA models of malaria cases (per state + All)
# Adapted from the municipality script
# =================================================================
set.seed(324)
library(data.table)
library(sf)
library(spdep)
library(INLA)

# -----------------------------------------------------------------
# 1. Data
# -----------------------------------------------------------------
# 15,993 instead of 16,002 because ther were 9 localities that had no ERA5-Land climate data
merged <- fread('~/pixelMalariaBrazil_secrets/merged.csv')
merged[, unique_id := as.character(unique_id)]
setorder(merged, unique_id, year, month)

locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)
locs$unique_id <- as.character(locs$unique_id)

# Drop localities with coordinate errors (from locality_coordinate_check.R)
drop_ids <- fread('~/pixelMalariaBrazil_secrets/dropped_localities_coords.csv')$unique_id
drop_ids <- as.character(drop_ids)
cat("Dropping", sum(unique(merged$unique_id) %in% drop_ids), "localities with coordinate errors (",
    round(100 * merged[unique_id %in% drop_ids, sum(cases)] / merged[, sum(cases)], 2),
    "% of cases )\n")
merged <- merged[!unique_id %in% drop_ids]
locs   <- locs[!locs$unique_id %in% drop_ids, ]

locs_m <- st_transform(locs[locs$unique_id %in% unique(merged$unique_id), ], 5880)

out_dir <- '~/pixelMalariaBrazil/results/locality_models/'
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------
# 2. Derived variables not yet in merged
# -----------------------------------------------------------------
# year-over-year change in forest edge (edge is annual), lagged one month
if (!"edge_change_lag1" %in% names(merged)) {
  merged[, edge_change := edge_prop - shift(edge_prop, 12), by = unique_id]
  merged[, edge_change_lag1 := shift(edge_change, 1), by = unique_id]
}

# Also get rid of UF_IBGE == 23
merged[UF_IBGE == 23, .(localities = uniqueN(unique_id), cases = sum(cases))]
merged <- merged[UF_IBGE != 23]

# state names (UF_IBGE may be numeric codes or abbreviations)
uf_code <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazônas", "14" = "Roraima",
             "15" = "Pará", "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão",
             "51" = "Mato Grosso")
uf_abbr <- c(RO = "Rondônia", AC = "Acre", AM = "Amazônas", RR = "Roraima", PA = "Pará",
             AP = "Amapá", TO = "Tocantins", MA = "Maranhão", MT = "Mato Grosso")
merged[, state_name := fcoalesce(uf_code[as.character(UF_IBGE)], uf_abbr[as.character(UF_IBGE)])]
if (anyNA(merged$state_name)) stop("Unrecognized UF_IBGE values: ",
                                   paste(unique(merged[is.na(state_name), UF_IBGE]), collapse = ", "))

# -----------------------------------------------------------------
# 3. Model inputs
#    Municipality variable              -> locality variable
#    df_perc_area_primary_prev          -> primary_prop_lag1
#    df_perc_area_secondary_prev        -> secondary_prop_lag1
#    deforestation_change_12mo_..._prim -> deforestation_change_12mo_period_primary
#    forested_area_perc                 -> forest_area_prop
#    population                         -> population
#    imp_local                          -> imp_share_lag1
#    cons_area_perc                     -> protected_prop
#    *_cases_perc                       -> *_cases_perc_lag1 (lagged: built from the outcome)
#    Unpaved / Paved                    -> unpaved_km / paved_km
#    edge_change_lag1_perc              -> edge_change_lag1
#    area                               -> dropped (all buffers are 153.9 km²)
# -----------------------------------------------------------------
fixed_vars <- c("primary_prop_lag1", "secondary_prop_lag1",
                "deforestation_change_12mo_period_primary",
                "forest_area_prop", "population", "imp_share_lag1", "protected_prop",
                "garimpo_cases_perc_lag1", "settlement_cases_perc_lag1",
                "rural_cases_perc_lag1", "indigenous_cases_perc_lag1",
                "unpaved_km", "paved_km", "edge_change_lag1")
climate_vars <- c("temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1", "ONI_lag1")

missing_cols <- setdiff(c(fixed_vars, climate_vars), names(merged))
if (length(missing_cols)) stop("Missing columns in merged: ", paste(missing_cols, collapse = ", "))

# Try to make neighbor graph sparse
k_nn   <- 6    # neighbours per locality in the spatial graph
n_bins <- 26   # temperature / precipitation bins
n_bins_ONI <- 51

# seasonal control (same state-specific curves as the municipality model)
cosine_formula <- function(t, input_state) {
  if (input_state == "Acre") {
    -28.94 * sin(2*pi*(t+207.86)/213.79) + 29.78
  } else if (input_state == "Amapá") {
    -0.53 * sin(2*pi*(t+7.23)/11.68) + 0.99
  } else if (input_state == "Amazônas") {
    -0.25 * sin(2*pi*(t+7.42)/9.82) + 1.03
  } else if (input_state == "Maranhão") {
    -0.48 * sin(2*pi*(t+8.14)/10.58) + 1.03
  } else if (input_state == "Mato Grosso") {
    -0.27 * sin(2*pi*(t+10.34)/12.96) + 0.98
  } else if (input_state == "Pará") {
    -0.21 * sin(2*pi*(t+6.08)/9.91) + 1
  } else if (input_state == "Rondônia") {
    -0.22 * sin(2*pi*(t+9.61)/12.26) + 0.99
  } else if (input_state == "Roraima") {
    0.85 * sin(2*pi*(t+54.77)/41.24) + 1.73
  } else if (input_state == "Tocantins") {
    0.46 * sin(2*pi*(t+18.58)/23.24) + 0.7
  } else {
    amplitude <- (1.193519 - 0.8383214) / 2
    amplitude * cos(pi / 5 * (t - 8.033213)) + 1.02
  }
}

# priors
pc_prec_prior <- list(prec = list(prior = "pc.prec", param = c(2, 0.01)))
pc_ar1_prior  <- list(prec = list(prior = "pc.prec", param = c(2, 0.01)),
                      rho  = list(prior = "pc.cor0", param = c(0.5, 0.5)))
bym2_prior    <- list(prec = list(prior = "pc.prec", param = c(2, 0.01)),
                      phi  = list(prior = "pc",      param = c(0.5, 2/3)))

equal_bins <- function(x, n) {
  grid <- seq(min(x), max(x), length.out = n)
  list(grid = grid, grouped = grid[findInterval(x, grid, all.inside = TRUE)])
}

# -----------------------------------------------------------------
# Starting values for the All model from the Rondônia fit
# -----------------------------------------------------------------
to_internal <- function(term, x) {
  if (grepl("^size", term))             return(log(x))                     # NB size
  if (grepl("zero-probability", term))  return(qlogis(x))                  # zero-inflation prob
  if (grepl("^Precision", term))        return(log(x))                     # precisions
  if (grepl("^Rho", term))              return(log((1 + x) / (1 - x)))     # AR1 correlation
  if (grepl("^Phi", term))              return(qlogis(x))                  # BYM2 mixing
  stop("Don't know how to convert hyperparameter: ", term)
}

hp_file <- paste0(out_dir, "RO_locality_hyperpar.csv")
hp <- fread(hp_file)
val_col <- if ("mode" %in% names(hp)) "mode" else "0.5quant"   # posterior mode if saved
theta_start <- mapply(to_internal, hp$term, hp[[val_col]])
names(theta_start) <- hp$term
print(round(theta_start, 3))

# -----------------------------------------------------------------
# 4. Fit per state and for All
# -----------------------------------------------------------------
# See how many localities per state
merged[, .(localities = uniqueN(unique_id)), by = .(UF_IBGE, state_name)][order(-localities)]

# Get number of observations per state
uf_names <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazonas", "14" = "Roraima",
              "15" = "Pará", "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão",
              "51" = "Mato Grosso")

obs <- merged[, .(observations = .N, localities = uniqueN(unique_id), cases = sum(cases)),
              by = UF_IBGE]
obs[, state := uf_names[as.character(UF_IBGE)]]
obs[, pct_obs := round(100 * observations / sum(observations), 1)]
setorder(obs, -observations)
obs[, .(state, UF_IBGE, observations, pct_obs, localities, cases)]

# amazon_states <- c("Rondônia", "Amazônas", "Acre", "Amapá", "Maranhão",
#                    "Mato Grosso", "Pará", "Roraima", "Tocantins", "All")
#amazon_states <- c("Mato Grosso")
#amazon_states <- c("Acre", "Amapá")
amazon_states <- c("Maranhão")


for (input_state in amazon_states) {
  state_abrev <- switch(input_state, "Acre" = "AC", "Amapá" = "AP", "Amazônas" = "AM",
                        "Maranhão" = "MA", "Mato Grosso" = "MT", "Pará" = "PA",
                        "Rondônia" = "RO", "Roraima" = "RR", "Tocantins" = "TO", "All" = "All")
  is_all <- state_abrev == "All"
  cat("\n==========", input_state, "==========\n")
  
  keep <- c("unique_id", "year", "month", "cases", fixed_vars, climate_vars)
  d <- if (is_all) merged[, ..keep] else merged[state_name == input_state, ..keep]
  gc()
  
  # rows with all covariates available (drops the first lagged months)
  need <- c(fixed_vars, climate_vars)
  d <- d[complete.cases(d[, ..need])]
  
  # covariates with variation in this subset (e.g. no garimpo cases in some states)
  use_vars <- fixed_vars[vapply(fixed_vars, function(v) sd(d[[v]]) > 0, logical(1))]
  dropped  <- setdiff(fixed_vars, use_vars)
  if (length(dropped)) cat("Dropped (no variation):", paste(dropped, collapse = ", "), "\n")
  d[, (paste0("z_", use_vars)) := lapply(.SD, function(x) as.numeric(scale(x))), .SDcols = use_vars]
  
  # Drop fixed since scaled versions used
  d[, (use_vars) := NULL]
  
  # spatial graph: symmetric k-nearest neighbours among this subset's localities
  ids <- sort(unique(d$unique_id))
  pts <- locs_m[match(ids, locs_m$unique_id), ]
  nb  <- make.sym.nb(knn2nb(knearneigh(st_coordinates(pts), k = k_nn)))
  graph_file <- file.path(tempdir(), paste0("loc_", state_abrev, ".graph"))
  nb2INLA(graph_file, nb)
  
  d[, loc_idx      := match(unique_id, ids)]
  d[, loc_year_idx := .GRP, by = .(loc_idx, year)]
  d[, month_control_cosine := cosine_formula(month, input_state)]
  
  # binned climate effects
  tb <- equal_bins(d$temp_c_monthly_max_lag1,      n_bins);     d[, tmax_grouped := tb$grouped]; tmax_grid <- tb$grid
  pb <- equal_bins(d$precip_mm_monthly_total_lag1, n_bins);     d[, ptot_grouped := pb$grouped]; ptot_grid <- pb$grid
  ob <- equal_bins(d$ONI_lag1,                     n_bins_ONI); d[, ONI_grouped  := ob$grouped]; ONI_grid  <- ob$grid
  
  # formula
  fixed_terms <- paste0("z_", use_vars)
  if (all(c("primary_prop_lag1", "forest_area_prop") %in% use_vars))
    fixed_terms <- c(fixed_terms, "z_primary_prop_lag1:z_forest_area_prop")
  
  random_terms <- c(
    'f(tmax_grouped, model = "ar1", values = tmax_grid, hyper = pc_ar1_prior)',
    'f(ptot_grouped, model = "ar1", values = ptot_grid, hyper = pc_ar1_prior)',
    'f(ONI_grouped,  model = "ar1", values = ONI_grid,  hyper = pc_ar1_prior)',
    paste0('f(loc_idx, model = "bym2", graph = "', graph_file,
           '", scale.model = TRUE, adjust.for.con.comp = TRUE, hyper = bym2_prior)'),
    'f(loc_year_idx, model = "iid", hyper = pc_prec_prior)'
  )
  
  form <- as.formula(paste("cases ~ 1 +",
                           paste(c(fixed_terms, "month_control_cosine", "factor(year)", random_terms),
                                 collapse = " + ")))
  
  # fit (lean settings for large data; WAIC/DIC only for the per-state models)
  res <- inla(form, family = "zeroinflatednbinomial0", data = d,
              inla.mode = "compact",
              control.mode = if (is_all) list(theta = unname(theta_start), restart = TRUE) else list(),
              control.compute = list(dic = !is_all, waic = !is_all, cpo = FALSE,
                                     config = FALSE, return.marginals.predictor = FALSE),
              control.predictor = list(compute = FALSE),
              control.inla = list(strategy = if (is_all) "gaussian" else "simplified.laplace",
                                  int.strategy = "eb", tolerance = 1e-3),
              num.threads = "1:6", verbose = TRUE, safe = TRUE)
  
  # results: incidence rate ratios for fixed effects
  sf_ <- res$summary.fixed
  irr <- data.table(term = rownames(sf_),
                    IRR = exp(sf_$mean), IRR_lower = exp(sf_$`0.025quant`),
                    IRR_median = exp(sf_$`0.5quant`), IRR_upper = exp(sf_$`0.975quant`),
                    log_mean = sf_$mean, log_sd = sf_$sd)
  fwrite(irr, file = paste0(out_dir, state_abrev, "_locality.csv"))
  fwrite(data.table(term = rownames(res$summary.hyperpar), res$summary.hyperpar),
         file = paste0(out_dir, state_abrev, "_locality_hyperpar.csv"))
  if (is_all) save(res, file = paste0(out_dir, "All_locality.RData"))
  
  cat("Rows:", nrow(d), " Localities:", length(ids), "\n")
  print(irr[!grepl("^factor\\(year\\)", term)])
}

