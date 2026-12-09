# NEIGHBOUR VARIANT (copy of cluster/zinb2/locality_models_zinb2.R): adds nb10_log_lag1 and nb10_change, cases in the localities within 10 km
# last period and their change (DATA_DIR/neighbour_features_10km.csv.gz, pipeline/neighbours/neighbour_features.py),
# as standardized fixed effects next to the mining terms. Otherwise unchanged.
# ZINB2 VARIANT (copy of cluster/locality_models.R): family zeroinflatednbinomial2, whose chance of a structural zero falls as the
# expected count rises, p0 = 1 - (mu / (1 + mu))^alpha, instead of one p0 for every locality (zeroinflatednbinomial0).
# Y is then 0 with probability p0, else NB(mu, size) (zeros possible), so E[Y] = mu * (mu / (1 + mu))^alpha.
# =================================================================
# Locality-level INLA models of malaria cases (per state + All)
# Adapted from the municipality script
# =================================================================
set.seed(324)
library(data.table)
library(sf)
library(spdep)
library(INLA)

# States to run (names must match state_name below, e.g. "Amazônas" with accent)
# amazon_states <- c("Rondônia", "Acre", "Amapá", "Mato Grosso", "Maranhão"
#                    "Roraima",
#                    "Amazônas", "Pará", 
#                    "All")
# Don't put "Tocantins" because there are only two localities so there is not enough information.
# amazon_states <- c("Rondônia", "Acre", "Amapá", "Mato Grosso")
amazon_states <- c("Roraima", "Amazônas", "Pará", "All")

# On the cluster: Rscript locality_models.R PA   (abbreviation avoids accent issues in the shell)
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) {
  abbrev_to_state <- c(AC = "Acre", AP = "Amapá", AM = "Amazônas", MA = "Maranhão",
                       MT = "Mato Grosso", PA = "Pará", RO = "Rondônia", RR = "Roraima",
                       TO = "Tocantins", All = "All")
  if (!all(args %in% names(abbrev_to_state))) stop("Unknown state abbreviation: ", paste(args, collapse = ", "))
  amazon_states <- unname(abbrev_to_state[args])
}
cat("Running:", paste(amazon_states, collapse = ", "), "\n")

# -----------------------------------------------------------------
# 1. Data
# -----------------------------------------------------------------
# 15,993 instead of 16,002 localities: 9 had no ERA5-Land climate data
# Data and output folders can be set at submission (defaults = original 7 km run):
#   DATA_DIR=$HOME/pixelMalariaBrazil_secrets/twokm  OUT_DIR=$HOME/pixelMalariaBrazil/results/locality_models_2km
data_dir <- Sys.getenv("DATA_DIR", "~/pixelMalariaBrazil_secrets/twokm")
cat("Data:", file.path(data_dir, "merged.csv"), "\n")
merged <- fread(file.path(data_dir, "merged.csv"))
merged[, unique_id := as.character(unique_id)]
setorder(merged, unique_id, year, month)

# Check the distribution
# cols <- c("settlement_cases_perc_lag1", "indigenous_cases_perc_lag1", "garimpo_cases_perc_lag1",
#           "rural_cases_perc_lag1", "urban_cases_perc_lag1")
# merged[, n_nonzero := rowSums(.SD > 0, na.rm = TRUE), .SDcols = cols]
# merged[, any_na := rowSums(is.na(.SD)) > 0, .SDcols = cols]
# merged[any_na == FALSE, .N, by = n_nonzero][order(n_nonzero)][, pct := round(100 * N / sum(N), 2)][]
# merged[, sum(any_na)]   # rows with missing values (e.g. first month of each locality)
# # Good check that each locality has only one type of case

locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)
locs$unique_id <- as.character(locs$unique_id)

# Drop localities with coordinate errors (from locality_coordinate_check.R)
drop_ids <- as.character(fread('~/pixelMalariaBrazil_secrets/dropped_localities_coords.csv')$unique_id)
cat("Dropping", sum(unique(merged$unique_id) %in% drop_ids), "localities with coordinate errors (",
    round(100 * merged[unique_id %in% drop_ids, sum(cases)] / merged[, sum(cases)], 2),
    "% of cases )\n")
merged <- merged[!unique_id %in% drop_ids]
locs   <- locs[!locs$unique_id %in% drop_ids, ]

locs_m <- st_transform(locs[locs$unique_id %in% unique(merged$unique_id), ], 5880)

base_out_dir <- '~/pixelMalariaBrazil/results/locality_models/'     # original (7 km) results
out_dir <- paste0(sub("/+$", "", Sys.getenv("OUT_DIR", base_out_dir)), "/")

# Forecasting versions (set at submission; default off = the explanatory model, as before):
#   CASE_LAGS=1  adds log(1 + cases last month), log(1 + mean cases over the previous
#                12 months) and a "no cases last month" indicator to the model
#   LAGS_ONLY=1  (with CASE_LAGS=1) keeps only the case lags, seasonality, year and the
#                locality effect: no deforestation, landscape, access or climate terms.
#                Used to measure what the environmental covariates add beyond case history.
# Results go to a subfolder of OUT_DIR so the explanatory fits are not overwritten.
case_lags <- Sys.getenv("CASE_LAGS") == "1"
lags_only <- Sys.getenv("LAGS_ONLY") == "1"
if (lags_only && !case_lags) stop("LAGS_ONLY=1 needs CASE_LAGS=1")
if (case_lags) out_dir <- paste0(out_dir, if (lags_only) "caselags_only/" else "caselags/")
cat("Case lags:", case_lags, " Lags only:", lags_only, "\n")
#   MINING=1     adds two mining terms (DATA_DIR/mining_features.csv.gz, from pipeline/mining_features.py): garimpo
#                in last year's MapBiomas mining map and illegal-mining clearings (MapBiomas Alerta) detected in the
#                past 12 months, each log(1 + ha) weighted by distance from the locality (half weight at 10 km,
#                nothing beyond 50 km). Results go to a mining/ subfolder.
mining <- Sys.getenv("MINING") == "1"
if (mining) {
  out_dir <- paste0(out_dir, "mining/")
  mf <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "mining_features.csv.gz")))), select = c("unique_id", "year", "month", "mine_map_w10", "mine_alerta_w10"))
  mf[, unique_id := as.character(unique_id)]
  merged <- merge(merged, mf, by = c("unique_id", "year", "month"), all.x = TRUE)
  merged[is.na(mine_map_w10), mine_map_w10 := 0][is.na(mine_alerta_w10), mine_alerta_w10 := 0]
  nf <- fread(cmd = paste("gzip -dc", shQuote(path.expand(file.path(data_dir, "neighbour_features_10km.csv.gz")))),
              select = c("unique_id", "year", "month", "nb10_log_lag1", "nb10_change"))
  nf[, unique_id := as.character(unique_id)]
  merged[, unique_id := as.character(unique_id)]
  merged <- merge(merged, nf, by = c("unique_id", "year", "month"), all.x = TRUE); rm(nf)
  cat("Neighbour terms: nb10_log_lag1, nb10_change\n")
  setorder(merged, unique_id, year, month)
}
cat("Mining:", mining, "\n")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
cat("Results will be written to:", out_dir, "\n")
# find a results file in this run's folder, else in the original 7 km folder
find_result <- function(fname) {
  for (dd in unique(c(out_dir, base_out_dir))) if (file.exists(paste0(dd, fname))) return(paste0(dd, fname))
  NULL
}

# -----------------------------------------------------------------
# 2. Derived variables and exclusions
# -----------------------------------------------------------------
# year-over-year change in forest edge (edge is annual), lagged one month
if (!"edge_change_lag1" %in% names(merged)) {
  merged[, edge_change := edge_prop - shift(edge_prop, 12), by = unique_id]
  merged[, edge_change_lag1 := shift(edge_change, 1), by = unique_id]
}

# Ceará is not part of the Legal Amazon
merged <- merged[UF_IBGE != 23]

uf_code <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazônas", "14" = "Roraima",
             "15" = "Pará", "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão",
             "51" = "Mato Grosso")
merged[, state_name := uf_code[as.character(UF_IBGE)]]
if (anyNA(merged$state_name)) stop("Unrecognized UF_IBGE values: ",
                                   paste(unique(merged[is.na(state_name), UF_IBGE]), collapse = ", "))

# lagged case terms (forecasting versions only), built on the full data before any
# state subset or hold-out split, so each row uses the observed cases of earlier months.
# A lag is NA where the previous month(s) are missing, so shift() never reaches across a gap.
lag_vars <- c("log_cases_lag1", "log_cases_m12", "zero_lag1")
if (case_lags) {
  merged[, t_idx := year * 12L + month]
  setorder(merged, unique_id, t_idx)
  if (anyDuplicated(merged[, .(unique_id, t_idx)])) stop("Duplicate locality-months in merged")
  merged[, `:=`(ok1  = (t_idx - shift(t_idx, 1L))  == 1L,                     # previous row = previous month
                ok12 = (t_idx - shift(t_idx, 12L)) == 12L,                    # previous 12 rows = previous 12 months
                lag1 = shift(cases, 1L),
                m12  = frollmean(shift(cases, 1L), n = 12L, align = "right")),  # mean of t-1 ... t-12
         by = unique_id]
  merged[, `:=`(log_cases_lag1 = fifelse(ok1  %in% TRUE, log1p(lag1), NA_real_),
                log_cases_m12  = fifelse(ok12 %in% TRUE, log1p(m12),  NA_real_),
                zero_lag1      = fifelse(ok1  %in% TRUE, as.numeric(lag1 == 0), NA_real_))]
  merged[, c("ok1", "ok12", "lag1", "m12", "t_idx") := NULL]
  print(merged[!is.na(log_cases_m12), .(rows_with_lags = .N,
                                        share_zero_last_month = round(mean(zero_lag1), 3),
                                        cor_lag1_m12 = round(cor(log_cases_lag1, log_cases_m12), 3))])
}

# observations per state
print(merged[, .(observations = .N, localities = uniqueN(unique_id), cases = sum(cases)),
             by = state_name][order(-observations)])

# -----------------------------------------------------------------
# 3. Model inputs
# -----------------------------------------------------------------
fixed_vars <- c("primary_prop_lag1", "secondary_prop_lag1",
                "deforestation_change_12mo_period_primary",
                "forest_area_prop", "population", "imp_share_lag1", "protected_prop",
                "garimpo_cases_perc_lag1", "settlement_cases_perc_lag1",
                "rural_cases_perc_lag1", "indigenous_cases_perc_lag1",
                "unpaved_km", "paved_km", "edge_change_lag1")
# variables to leave out (empty = full model)
if (mining) fixed_vars <- c(fixed_vars, "mine_map_w10", "mine_alerta_w10", "nb10_log_lag1", "nb10_change")
exclude_vars <- c("imp_share_lag1", "garimpo_cases_perc_lag1", "settlement_cases_perc_lag1",
                  "rural_cases_perc_lag1", "indigenous_cases_perc_lag1")
run_label <- "nocasemix"    # added to output file names; use "" for the full model
climate_vars <- c("temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1", "ONI_lag1")

missing_cols <- setdiff(c(fixed_vars, climate_vars), names(merged))
if (length(missing_cols)) stop("Missing columns in merged: ", paste(missing_cols, collapse = ", "))

# INLA threads "outer:inner" from the cores SLURM gives the job (6 when run locally)
n_cpu   <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "6"))
n_inner <- 2
inla_threads <- paste0(max(1, n_cpu %/% n_inner), ":", n_inner)
cat("INLA threads:", inla_threads, "\n")

k_nn       <- 6    # neighbours per locality in the spatial graph
n_bins     <- 26   # temperature / precipitation bins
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
# 4. Starting values for the All model (from the Rondônia fit)
# -----------------------------------------------------------------
to_internal <- function(term, x) {
  if (grepl("^size", term))            return(log(x))                                    # NB size
  if (grepl("zero-probability", term)) return(qlogis(x))                                 # zero-inflation prob
  if (grepl("^Precision", term))       return(log(x))                                    # precisions
  if (grepl("^Rho", term)) { x <- pmin(pmax(x, -0.999), 0.999); return(log((1 + x) / (1 - x))) }  # AR1
  if (grepl("^Phi", term)) { x <- pmin(pmax(x,  0.001), 0.999); return(qlogis(x)) }               # BYM2
  stop("Don't know how to convert hyperparameter: ", term)
}

theta_start <- NULL
if ("All" %in% amazon_states && !nzchar(Sys.getenv("START_FROM")) && !nzchar(Sys.getenv("START_THETA"))) {   # zinb2 copy: given starts suffice
  ro_file <- find_result("RO_locality_hyperpar.csv")
  if (is.null(ro_file)) stop("RO_locality_hyperpar.csv not found; use START_FROM instead")
  hp <- fread(ro_file)
  hp <- hp[term != "Precision for loc_year_idx"]          # term no longer in the model
  if (lags_only) hp <- hp[!grepl("_grouped", term)]       # no climate terms in the lags-only model
  val_col <- if ("mode" %in% names(hp)) "mode" else "0.5quant"
  theta_start <- mapply(to_internal, hp$term, hp[[val_col]])
  names(theta_start) <- hp$term
  print(round(theta_start, 3))                            # 10 hyperparameters (4 if LAGS_ONLY=1)
}

# Optional starting values for any run (internal scale, 10 hyperparameters):
#   START_FROM=AM   -> use results/locality_models/AM_theta_mode.rds
#   START_THETA="-4.23,1.73,..."  -> use these values (e.g. copied from a log)
# FIX_RHO_INTERN="a,b,c": fix the AR1 correlations of the tmax, ptot and ONI curves at these values (INLA's internal
# scale, log((1 + rho) / (1 - rho))), as the weekly fit does; the fit then has 7 hyperparameters, so START_THETA (or
# START_FROM's file) must have 7 values. Used because the zinb2 fit crawled along a flat ridge in these correlations.
fix_rho <- if (nzchar(Sys.getenv("FIX_RHO_INTERN"))) as.numeric(strsplit(Sys.getenv("FIX_RHO_INTERN"), ",")[[1]]) else NULL
ar1_hyper <- function(i) if (is.null(fix_rho)) pc_ar1_prior else
  list(prec = pc_ar1_prior$prec, rho = list(initial = fix_rho[i], fixed = TRUE))
if (!is.null(fix_rho)) cat("Fixed AR1 correlations (internal): tmax", fix_rho[1], " ptot", fix_rho[2], " ONI", fix_rho[3], "\n")
theta_override <- NULL
if (nzchar(Sys.getenv("START_FROM"))) {
  start_file <- find_result(paste0(Sys.getenv("START_FROM"), "_theta_mode.rds"))
  if (is.null(start_file)) stop("No ", Sys.getenv("START_FROM"), "_theta_mode.rds in ", out_dir, " or ", base_out_dir)
  cat("Starting values from:", start_file, "\n")
  theta_override <- readRDS(start_file)
}
if (nzchar(Sys.getenv("START_THETA")))
  theta_override <- as.numeric(strsplit(Sys.getenv("START_THETA"), ",")[[1]])
# the lags-only model has no climate terms: drop their starting values (needs a named vector,
# as saved in *_theta_mode.rds; START_THETA must then be given with the 4 values directly)
if (lags_only && !is.null(theta_override) && length(theta_override) > 4) {
  if (is.null(names(theta_override)))
    stop("LAGS_ONLY=1: starting values have no names; give START_THETA with 4 values instead")
  theta_override <- theta_override[!grepl("_grouped", names(theta_override))]
  if (length(theta_override) != 4) stop("LAGS_ONLY=1: expected 4 starting values, got ", length(theta_override))
}
# zinb2: the old fit's zero-probability start becomes log(alpha) = ALPHA_START (default 0, alpha = 1)
if (!is.null(theta_override)) {
  zp <- if (!is.null(names(theta_override))) grep("zero-probability", names(theta_override)) else 2L
  if (length(zp) == 1) theta_override[zp] <- as.numeric(Sys.getenv("ALPHA_START", "0"))
}
if (!is.null(theta_override)) cat("Starting values:", round(theta_override, 3), "\n")

# CONFIG=1 at submission saves the internal configuration needed for
# inla.posterior.sample() (used by predict_All_samples.R). Default off, as before.
inla_config <- Sys.getenv("CONFIG") == "1"
cat("Save configuration for posterior sampling:", inla_config, "\n")

# Optimiser tolerance: TOLERANCE=0.005 (INLA default) at submission; otherwise 1e-3
inla_tol <- as.numeric(Sys.getenv("TOLERANCE", "1e-3"))
cat("INLA tolerance:", inla_tol, "\n")

# -----------------------------------------------------------------
# 5. Fit per state and for All
# -----------------------------------------------------------------
for (input_state in amazon_states) {
  state_abrev <- switch(input_state, "Acre" = "AC", "Amapá" = "AP", "Amazônas" = "AM",
                        "Maranhão" = "MA", "Mato Grosso" = "MT", "Pará" = "PA",
                        "Rondônia" = "RO", "Roraima" = "RR", "Tocantins" = "TO", "All" = "All")
  is_all <- state_abrev == "All"
  cat("\n==========", input_state, "==========\n")
  
  # --- data for this state (only the columns the model needs) ---
  keep <- c("unique_id", "year", "month", "cases", fixed_vars, climate_vars, if (case_lags) lag_vars)
  d <- if (is_all) merged[, ..keep] else merged[state_name == input_state, ..keep]
  # drops first lagged months (and, with CASE_LAGS=1, each locality's first 12 months).
  # The lags-only model uses the same rows as the full lag model, so the two are comparable.
  d <- d[complete.cases(d[, c(fixed_vars, climate_vars, if (case_lags) lag_vars), with = FALSE])]
  # optional hold-out: fit only on years up to TRAIN_END_YEAR (e.g. 2023), leaving later years for testing
  train_end <- suppressWarnings(as.integer(Sys.getenv("TRAIN_END_YEAR", NA)))
  if (!is.na(train_end)) {
    d <- d[year <= train_end]
    cat("Hold-out fit: training on years up to", train_end, "(", nrow(d), "rows )\n")
  }
  gc()
  
  # --- standardize fixed covariates (z_ = per 1 SD within this state) ---
  use_vars <- fixed_vars[vapply(fixed_vars, function(v) sd(d[[v]]) > 0, logical(1))]
  dropped  <- setdiff(fixed_vars, use_vars)
  use_vars <- setdiff(use_vars, exclude_vars)
  dropped  <- union(dropped, exclude_vars)
  if (length(dropped)) cat("Dropped (no variation):", paste(dropped, collapse = ", "), "\n")
  scale_info <- data.table(var  = use_vars,
                           mean = vapply(use_vars, function(v) mean(d[[v]]), numeric(1)),
                           sd   = vapply(use_vars, function(v) sd(d[[v]]),   numeric(1)))
  d[, (paste0("z_", use_vars)) := lapply(.SD, function(x) as.numeric(scale(x))), .SDcols = use_vars]
  d[, (use_vars) := NULL]
  
  # --- spatial graph: symmetric k-nearest neighbours ---
  ids <- sort(unique(d$unique_id))
  pts <- locs_m[match(ids, locs_m$unique_id), ]
  k_use <- min(k_nn, length(ids) - 1)
  nb  <- make.sym.nb(knn2nb(knearneigh(st_coordinates(pts), k = k_use)))
  graph_file <- file.path(tempdir(), paste0("loc_", state_abrev, ".graph"))
  nb2INLA(graph_file, nb)
  
  # --- indices and seasonal control ---
  d[, loc_idx := match(unique_id, ids)]
  d[, month_control_cosine := cosine_formula(month, input_state)]
  
  # --- binned climate effects ---
  tb <- equal_bins(d$temp_c_monthly_max_lag1,      n_bins);     d[, tmax_grouped := tb$grouped]; tmax_grid <- tb$grid
  pb <- equal_bins(d$precip_mm_monthly_total_lag1, n_bins);     d[, ptot_grouped := pb$grouped]; ptot_grid <- pb$grid
  ob <- equal_bins(d$ONI_lag1,                     n_bins_ONI); d[, ONI_grouped  := ob$grouped]; ONI_grid  <- ob$grid
  
  # -----------------------------------------------------------------
  # Model equation
  # -----------------------------------------------------------------
  form_full <- cases ~ 1 +
    # deforestation and landscape
    z_primary_prop_lag1 +
    z_secondary_prop_lag1 +
    z_deforestation_change_12mo_period_primary +
    z_forest_area_prop +
    z_primary_prop_lag1:z_forest_area_prop +
    z_edge_change_lag1 +
    z_protected_prop +
    # population and access
    z_population +
    z_unpaved_km +
    z_paved_km +
    # case mix (previous month)
    #z_imp_share_lag1 +
    #z_garimpo_cases_perc_lag1 +
    #z_settlement_cases_perc_lag1 +
    #z_rural_cases_perc_lag1 +
    #z_indigenous_cases_perc_lag1 +
    # seasonality and year
    month_control_cosine +
    factor(year) +
    # climate (previous month), nonlinear via binned AR1
    f(tmax_grouped, model = "ar1", values = tmax_grid, hyper = ar1_hyper(1)) +
    f(ptot_grouped, model = "ar1", values = ptot_grid, hyper = ar1_hyper(2)) +
    f(ONI_grouped,  model = "ar1", values = ONI_grid,  hyper = ar1_hyper(3)) +
    # spatial random effect (structured + unstructured)
    f(loc_idx, model = "bym2", graph = graph_file, scale.model = TRUE,
      adjust.for.con.comp = TRUE, hyper = bym2_prior)
  
  if (mining) form_full <- update(form_full, . ~ . + z_mine_map_w10 + z_mine_alerta_w10 + z_nb10_log_lag1 + z_nb10_change)
  # remove covariates with no variation in this state (and the interaction if needed)
  drop_terms <- paste0("z_", dropped)
  if (any(c("primary_prop_lag1", "forest_area_prop") %in% dropped))
    drop_terms <- c(drop_terms, "z_primary_prop_lag1:z_forest_area_prop")
  form <- if (length(drop_terms)) {
    update(form_full, as.formula(paste(". ~ . -", paste(drop_terms, collapse = " - "))))
  } else form_full

  # forecasting versions: add the case lags (unstandardised: IRR per one-unit change in
  # log(1 + cases), roughly a 2.7-fold change in recent cases). With the hurdle family they
  # enter the count part only, like every other covariate.
  if (case_lags) form <- update(form, . ~ . + log_cases_lag1 + log_cases_m12 + zero_lag1)
  if (lags_only) {
    form <- cases ~ 1 +
      log_cases_lag1 + log_cases_m12 + zero_lag1 +
      month_control_cosine +
      factor(year) +
      f(loc_idx, model = "bym2", graph = graph_file, scale.model = TRUE,
        adjust.for.con.comp = TRUE, hyper = bym2_prior)
  }
  print(form)
  
  # -----------------------------------------------------------------
  # Fit
  # -----------------------------------------------------------------
  res <- inla(form, family = "zeroinflatednbinomial2", data = d,
              inla.mode = "compact",
              control.mode = if (!is.null(theta_override))
                list(theta = unname(theta_override), restart = TRUE)
                else if (is_all && !is.null(theta_start))
                list(theta = unname(theta_start), restart = TRUE) else list(),
              control.compute = list(dic = !is_all, waic = !is_all, cpo = FALSE,
                                     config = inla_config, return.marginals.predictor = FALSE),
              control.predictor = list(compute = FALSE),
              control.inla = list(strategy = if (is_all) "gaussian" else "simplified.laplace",
                                  int.strategy = "eb", tolerance = inla_tol),
              num.threads = inla_threads, verbose = TRUE, safe = TRUE)
  
  # -----------------------------------------------------------------
  # Results: incidence rate ratios for fixed effects
  # -----------------------------------------------------------------
  sf_ <- res$summary.fixed
  irr <- data.table(term = rownames(sf_),
                    IRR = exp(sf_$mean), IRR_lower = exp(sf_$`0.025quant`),
                    IRR_median = exp(sf_$`0.5quant`), IRR_upper = exp(sf_$`0.975quant`),
                    log_mean = sf_$mean, log_sd = sf_$sd)
  fwrite(irr, file = paste0(out_dir, state_abrev, "_locality.csv"))
  fwrite(data.table(term = rownames(res$summary.hyperpar), res$summary.hyperpar),
         file = paste0(out_dir, state_abrev, "_locality_hyperpar.csv"))
  saveRDS(res$mode$theta, paste0(out_dir, state_abrev, "_theta_mode.rds"))
  # record of the starting values used (only when START_THETA / START_FROM was given)
  if (!is.null(theta_override)) {
    th_names <- names(res$mode$theta)
    if (is.null(th_names)) th_names <- paste0("theta[", seq_along(theta_override) - 1, "]")
    fwrite(data.table(term = th_names,
                      start_internal = theta_override,
                      final_mode_internal = as.numeric(res$mode$theta),
                      source = if (nzchar(Sys.getenv("START_FROM")))
                        paste0("START_FROM=", start_file) else "START_THETA",
                      tolerance = inla_tol,
                      data = file.path(data_dir, "merged.csv"),
                      slurm_job = Sys.getenv("SLURM_JOB_ID", NA),
                      date = format(Sys.time(), "%Y-%m-%d %H:%M")),
           file = paste0(out_dir, state_abrev, "_start_values.csv"))
  }
  if (is_all) save(res, file = paste0(out_dir, "All_locality.RData"))
  # everything needed to rebuild the covariates for new data (e.g. a held-out year)
  saveRDS(list(state = input_state, train_end = train_end, use_vars = use_vars, dropped = dropped,
               scale_info = scale_info, ids = ids, tmax_grid = tmax_grid, ptot_grid = ptot_grid,
               ONI_grid = ONI_grid, fixed_vars = fixed_vars, climate_vars = climate_vars,
               exclude_vars = exclude_vars, case_lags = case_lags, mining = mining, lags_only = lags_only,
               lag_vars = if (case_lags) lag_vars),
          paste0(out_dir, state_abrev, "_prep.rds"))
  
  cat("Rows:", nrow(d), " Localities:", length(ids), "\n")
  print(irr[!grepl("^factor\\(year\\)", term)])
}