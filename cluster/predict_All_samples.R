# =================================================================
# Posterior samples of monthly cases from the All-states locality model,
# for uncertainty bands on the observed-vs-predicted time series.
#
# Needs an All fit made with CONFIG=1 (locality_models.R), so that
# inla.posterior.sample() works. Rebuilds the model data exactly as
# predict_All.R does. For each of N_SAMPLES joint posterior draws:
#   eta  = fixed effects x covariates + climate bin effects + BYM2 locality effect
#   expected  = (1 - p) * mu / (1 - P_NB(0 | mu, size))          (credible band)
#   simulated = a count drawn from the hurdle negative binomial    (predictive band)
# and sums both by state and month.
#
# Settings (environment variables):
#   DATA_DIR, OUT_DIR  as for predict_All.R (OUT_DIR = folder with the CONFIG=1 fit)
#   N_SAMPLES          number of posterior draws (default 200)
#   TOP_LOCALITIES     keep locality-level samples for this many localities with
#                      the most cases (default 20)
#   LOCALITIES         extra localities to keep, comma-separated unique_ids
#   N_WORKERS          parallel workers (default = cores given to the job)
#   ALL_LOCALITY_BANDS=1  also save 95% bands for EVERY locality-month (no samples kept):
#                      All_pred_bands_localities.csv.gz with unique_id, state_name, year, month,
#                      cases, exp_mean, exp_lo, exp_median, exp_hi (expected cases) and
#                      sim_lo, sim_median, sim_hi (predicted counts)
# Output (in OUT_DIR):
#   All_pred_samples.csv.gz  one row per sample x state x month:
#                            sample, state_name, year, month, expected, simulated
#   All_pred_samples_localities.csv.gz  one row per selected locality x sample x month:
#                            unique_id, state_name, year, month, cases (observed),
#                            sample, expected, simulated
# Note: the fits use int.strategy = "eb", so the hyperparameters are fixed at
# their posterior mode; the bands reflect uncertainty in the fixed and random
# effects (and, for 'simulated', the count noise), not in the hyperparameters.
# =================================================================
library(data.table)
library(INLA)

data_dir  <- Sys.getenv("DATA_DIR", "~/pixelMalariaBrazil_secrets/twokm")
out_dir   <- paste0(sub("/+$", "", Sys.getenv("OUT_DIR", "~/pixelMalariaBrazil/results/locality_models")), "/")
n_samples <- as.integer(Sys.getenv("N_SAMPLES", "200"))
n_cpu     <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "4"))
# parallel workers for the per-sample loop and the locality bands (forked; default = all cores)
n_workers <- as.integer(Sys.getenv("N_WORKERS", n_cpu))
library(parallel)
RNGkind("L'Ecuyer-CMRG")                                  # independent random streams per worker
cat("Data:", file.path(data_dir, "merged.csv"), "\nFit and outputs:", out_dir,
    "\nSamples:", n_samples, "\n")
load(paste0(out_dir, "All_locality.RData"))          # -> res
if (is.null(res$misc$configs)) stop("This fit was made without config = TRUE: refit with CONFIG=1")
cat("Loaded All fit\n")

# -----------------------------------------------------------------
# 1. Rebuild the All data (same steps as predict_All.R)
# -----------------------------------------------------------------
merged <- fread(file.path(data_dir, "merged.csv"))
merged[, unique_id := as.character(unique_id)]
setorder(merged, unique_id, year, month)
drop_ids <- as.character(fread('~/pixelMalariaBrazil_secrets/dropped_localities_coords.csv')$unique_id)
merged <- merged[!unique_id %in% drop_ids]
if (!"edge_change_lag1" %in% names(merged)) {
  merged[, edge_change := edge_prop - shift(edge_prop, 12), by = unique_id]
  merged[, edge_change_lag1 := shift(edge_change, 1), by = unique_id]
}
merged <- merged[UF_IBGE != 23]
uf_code <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazônas", "14" = "Roraima",
             "15" = "Pará", "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão",
             "51" = "Mato Grosso")
merged[, state_name := uf_code[as.character(UF_IBGE)]]

fixed_vars <- c("primary_prop_lag1", "secondary_prop_lag1",
                "deforestation_change_12mo_period_primary",
                "forest_area_prop", "population", "imp_share_lag1", "protected_prop",
                "garimpo_cases_perc_lag1", "settlement_cases_perc_lag1",
                "rural_cases_perc_lag1", "indigenous_cases_perc_lag1",
                "unpaved_km", "paved_km", "edge_change_lag1")
exclude_vars <- c("imp_share_lag1", "garimpo_cases_perc_lag1", "settlement_cases_perc_lag1",
                  "rural_cases_perc_lag1", "indigenous_cases_perc_lag1")
climate_vars <- c("temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1", "ONI_lag1")

keep <- c("unique_id", "year", "month", "cases", "state_name", fixed_vars, climate_vars)
d <- merged[, ..keep]
rm(merged); gc()
d <- d[complete.cases(d[, c(fixed_vars, climate_vars), with = FALSE])]

use_vars <- fixed_vars[vapply(fixed_vars, function(v) sd(d[[v]]) > 0, logical(1))]
use_vars <- setdiff(use_vars, exclude_vars)
d[, (paste0("z_", use_vars)) := lapply(.SD, function(x) as.numeric(scale(x))), .SDcols = use_vars]

ids <- sort(unique(d$unique_id))
d[, loc_idx := match(unique_id, ids)]
amplitude <- (1.193519 - 0.8383214) / 2                  # "All" seasonal curve
d[, month_control_cosine := amplitude * cos(pi / 5 * (month - 8.033213)) + 1.02]

equal_bins <- function(x, n) {
  grid <- seq(min(x), max(x), length.out = n)
  grid[findInterval(x, grid, all.inside = TRUE)]
}
d[, tmax_grouped := equal_bins(temp_c_monthly_max_lag1,      26)]
d[, ptot_grouped := equal_bins(precip_mm_monthly_total_lag1, 26)]
d[, ONI_grouped  := equal_bins(ONI_lag1,                     51)]
n <- nrow(d)
cat("Rows:", n, " Localities:", length(ids), "\n")

# -----------------------------------------------------------------
# 2. Precompute everything that does not change between samples
# -----------------------------------------------------------------
fixed_names <- rownames(res$summary.fixed)
year_terms  <- fixed_names[startsWith(fixed_names, "factor(year)")]
year_vals   <- as.integer(sub("factor(year)", "", year_terms, fixed = TRUE))
year_pos    <- match(d$year, year_vals)                  # NA = baseline year (effect 0)
cov_terms   <- setdiff(fixed_names, c("(Intercept)", year_terms))
X <- lapply(setNames(cov_terms, cov_terms), function(nm) {
  if (grepl(":", nm)) { pr <- strsplit(nm, ":", fixed = TRUE)[[1]]; d[[pr[1]]] * d[[pr[2]]] }
  else { if (is.null(d[[nm]])) stop("Fixed-effect term not found in data: ", nm); d[[nm]] }
})

# position of each observation's climate bin within the random effect (latent order)
bin_pos <- function(name, key) {
  id <- res$summary.random[[name]]$ID; o <- order(id); s <- id[o]
  o[findInterval(key, (head(s, -1) + tail(s, -1)) / 2) + 1]
}
pos_tmax <- bin_pos("tmax_grouped", d$tmax_grouped)
pos_ptot <- bin_pos("ptot_grouped", d$ptot_grouped)
pos_oni  <- bin_pos("ONI_grouped",  d$ONI_grouped)
if (nrow(res$summary.random$loc_idx) != 2 * length(ids)) stop("Unexpected size of loc_idx random effect")
loc_pos <- d$loc_idx                                      # BYM2: first n entries = total locality effect

# groups for the monthly sums by state
d[, g := .GRP, by = .(state_name, year, month)]
keys <- unique(d[, .(g, state_name, year, month)])[order(g)]
cases <- d$cases

# localities whose own monthly samples are kept: the TOP_LOCALITIES with the most
# cases, plus any listed in LOCALITIES (comma-separated unique_ids)
top_n    <- as.integer(Sys.getenv("TOP_LOCALITIES", "20"))
extra_id <- trimws(strsplit(Sys.getenv("LOCALITIES", ""), ",")[[1]])
top_ids  <- d[, .(c = sum(cases)), by = unique_id][order(-c)][seq_len(min(top_n, .N)), unique_id]
sel_ids  <- unique(c(top_ids, extra_id[extra_id %in% d$unique_id]))
if (length(setdiff(extra_id, d$unique_id))) message("Not in the data (skipped): ", paste(setdiff(extra_id, d$unique_id), collapse = ", "))
sel_rows <- which(d$unique_id %in% sel_ids)
sel_keys <- d[sel_rows, .(unique_id, state_name, year, month, cases)]
cat("Keeping locality-level samples for", length(sel_ids), "localities\n")

all_bands <- Sys.getenv("ALL_LOCALITY_BANDS") == "1"
if (all_bands) row_keys <- d[, .(unique_id, state_name, year, month, cases)]
d <- d[, .(g)]; gc()                                      # keep memory low from here on

# -----------------------------------------------------------------
# 3. Draw joint posterior samples and aggregate one at a time
# -----------------------------------------------------------------
cs <- res$misc$configs$contents
get_part <- function(lat, tag) {
  i <- match(tag, cs$tag)
  if (is.na(i)) stop("Component not found in the posterior sample: ", tag)
  lat[cs$start[i] - 1 + seq_len(cs$length[i])]
}

cat("Drawing", n_samples, "posterior samples...\n")
set.seed(324)
smp <- inla.posterior.sample(n_samples, res, num.threads = n_cpu, add.names = FALSE)
cat("Done. Aggregating\n")

# check: the samples should reproduce the fit's posterior means and SDs
# (differences of a few % of an SD are normal with a few hundred samples)
chk <- rbindlist(lapply(rownames(res$summary.fixed), function(nm) {
  v <- vapply(smp, function(z) get_part(z$latent[, 1], nm), numeric(1))
  data.table(term = nm, fit_mean = res$summary.fixed[nm, "mean"], sample_mean = mean(v),
             fit_sd = res$summary.fixed[nm, "sd"], sample_sd = sd(v))
}))
loc_s <- sapply(smp, function(z) get_part(z$latent[, 1], "loc_idx")[seq_along(ids)])
chk <- rbind(chk, data.table(term = "loc_idx (all localities)",
                             fit_mean = mean(res$summary.random$loc_idx$mean[seq_along(ids)]), sample_mean = mean(loc_s),
                             fit_sd = NA_real_, sample_sd = NA_real_))
chk[, z_diff := round((sample_mean - fit_mean) / fit_sd, 3)]
loc_cor <- cor(rowMeans(loc_s), res$summary.random$loc_idx$mean[seq_along(ids)]); rm(loc_s)
cat("\nCheck: posterior samples vs fit summary (z_diff = difference in fit SDs)\n")
print(chk[, .(term, fit_mean = signif(fit_mean, 4), sample_mean = signif(sample_mean, 4),
              fit_sd = signif(fit_sd, 3), sample_sd = signif(sample_sd, 3), z_diff)])
cat("Correlation of sampled vs fitted locality effects:", round(loc_cor, 4), "(should be close to 1)\n")
if (any(abs(chk$z_diff) > 0.5, na.rm = TRUE) || loc_cor < 0.95)
  warning("Samples do not match the fit summary: check before using the bands")
fwrite(chk, paste0(out_dir, "All_pred_samples_check.csv"))

# hyperparameter fallbacks (if a sample lacks them), then free the large fit before forking workers
hpar <- res$summary.hyperpar
size_fb <- hpar[grep("^size", rownames(hpar)), "mode"]
p0_fb   <- hpar[grep("zero-probability", rownames(hpar)), "mode"]
rm(res); gc()

one_sample <- function(s) {
  setDTthreads(1)
  lat <- smp[[s]]$latent[, 1]
  hp  <- smp[[s]]$hyperpar
  size <- unname(hp[grep("^size", names(hp))])
  p0   <- unname(hp[grep("zero-probability", names(hp))])
  if (!length(size)) size <- size_fb
  if (!length(p0))   p0   <- p0_fb

  eta <- rep(get_part(lat, "(Intercept)"), n)
  for (nm in cov_terms) eta <- eta + get_part(lat, nm) * X[[nm]]
  b_year <- vapply(year_terms, function(nm) get_part(lat, nm), numeric(1))
  eta <- eta + fifelse(is.na(year_pos), 0, b_year[pmax(year_pos, 1L)])
  eta <- eta + get_part(lat, "tmax_grouped")[pos_tmax] +
               get_part(lat, "ptot_grouped")[pos_ptot] +
               get_part(lat, "ONI_grouped")[pos_oni] +
               get_part(lat, "loc_idx")[loc_pos]

  mu <- exp(eta)
  P0 <- exp(-size * log1p(mu / size))                     # P_NB(0 | mu, size)
  expected <- (1 - p0) * mu / (1 - P0)

  # hurdle draw: positive with prob 1 - p0, then a zero-truncated NB count
  pos <- runif(n) > p0
  y <- numeric(n)
  if (any(pos)) {
    u <- runif(sum(pos), P0[pos], 1)
    y[pos] <- pmax(1, qnbinom(u, size = size, mu = mu[pos]))
  }

  agg <- rowsum(cbind(expected, y), d$g, reorder = TRUE)
  list(agg = data.table(sample = s, g = as.integer(rownames(agg)),
                        expected = agg[, 1], simulated = agg[, 2]),
       loc = data.table(sample = s, row = seq_along(sel_rows),
                        expected = expected[sel_rows], simulated = y[sel_rows]))
}
cat("Aggregating", n_samples, "samples on", n_workers, "workers...\n")
set.seed(324)
t0 <- Sys.time()
res_list <- mclapply(seq_len(n_samples), one_sample, mc.cores = n_workers, mc.preschedule = TRUE)
bad <- vapply(res_list, function(z) inherits(z, "try-error") || is.null(z), logical(1))
if (any(bad)) stop("Sample(s) failed: ", paste(which(bad), collapse = ", "), "\n", as.character(res_list[[which(bad)[1]]]))
out     <- lapply(res_list, `[[`, "agg")
out_loc <- lapply(res_list, `[[`, "loc")
rm(res_list); gc()
cat("  done in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")

# -----------------------------------------------------------------
# 4. Optional: 95% bands for EVERY locality-month (ALL_LOCALITY_BANDS=1)
#    Works through the rows in chunks; all samples of a chunk are computed
#    at once with matrix algebra, summarised, and discarded.
# -----------------------------------------------------------------
if (all_bands) {
  cat("\nComputing bands for every locality-month...\n")
  lat_list <- lapply(smp, function(z) z$latent[, 1])
  part_mat <- function(tag) sapply(lat_list, get_part, tag = tag)          # length(tag) x samples
  hp_val <- function(pat, fallback) vapply(smp, function(z) {
    v <- z$hyperpar[grep(pat, names(z$hyperpar))]; if (length(v)) unname(v[1]) else fallback }, numeric(1))
  size_v <- hp_val("^size",           size_fb)
  p0_v   <- hp_val("zero-probability", p0_fb)
  b_int  <- part_mat("(Intercept)")
  B_cov  <- if (length(cov_terms)) t(sapply(cov_terms, function(nm) part_mat(nm))) else NULL     # terms x samples
  if (!is.null(B_cov) && length(cov_terms) == 1) B_cov <- matrix(B_cov, nrow = 1)
  B_year <- if (length(year_terms)) matrix(t(sapply(year_terms, function(nm) part_mat(nm))), nrow = length(year_terms)) else NULL
  B_tmax <- part_mat("tmax_grouped"); B_ptot <- part_mat("ptot_grouped"); B_oni <- part_mat("ONI_grouped")
  B_loc  <- part_mat("loc_idx")[seq_len(length(ids)), , drop = FALSE]
  S <- n_samples
  rq <- if (requireNamespace("matrixStats", quietly = TRUE)) {
    function(m, p) matrixStats::rowQuantiles(m, probs = p, drop = FALSE)
  } else function(m, p) t(apply(m, 1, quantile, probs = p, names = FALSE))

  chunk  <- 50000L
  starts <- seq(1L, n, by = chunk)
  one_chunk <- function(ci) {
    setDTthreads(1)
    idx <- starts[ci]:min(n, starts[ci] + chunk - 1L); m <- length(idx)
    eta <- matrix(b_int, m, S, byrow = TRUE)
    if (!is.null(B_cov)) eta <- eta + do.call(cbind, lapply(X, `[`, idx)) %*% B_cov
    yp <- year_pos[idx]; ok <- !is.na(yp)
    if (!is.null(B_year) && any(ok)) eta[ok, ] <- eta[ok, ] + B_year[yp[ok], , drop = FALSE]
    eta <- eta + B_tmax[pos_tmax[idx], , drop = FALSE] + B_ptot[pos_ptot[idx], , drop = FALSE] +
                 B_oni[pos_oni[idx], , drop = FALSE] + B_loc[loc_pos[idx], , drop = FALSE]
    mu   <- exp(eta); rm(eta)
    Smat <- matrix(size_v, m, S, byrow = TRUE)
    P0   <- exp(-Smat * log1p(mu / Smat))
    E    <- matrix(1 - p0_v, m, S, byrow = TRUE) * mu / (1 - P0)
    pos  <- matrix(runif(m * S), m, S) > matrix(p0_v, m, S, byrow = TRUE)
    Y    <- matrix(0, m, S)
    if (any(pos)) Y[pos] <- pmax(1, qnbinom(runif(sum(pos), P0[pos], 1), size = Smat[pos], mu = mu[pos]))
    qE <- rq(E, c(0.025, 0.5, 0.975)); qY <- rq(Y, c(0.025, 0.5, 0.975))
    out_ci <- data.table(exp_mean = rowMeans(E), exp_lo = qE[, 1], exp_median = qE[, 2], exp_hi = qE[, 3],
                         sim_lo = qY[, 1], sim_median = qY[, 2], sim_hi = qY[, 3])
    rm(mu, Smat, P0, E, pos, Y); gc()
    out_ci
  }
  # each worker holds a few matrices of chunk x samples; fewer workers if samples are many
  bw <- max(1L, min(n_workers, floor(48e9 / (10 * chunk * S * 8))))
  cat("  ", length(starts), "chunks on", bw, "workers\n")
  set.seed(325)
  t0 <- Sys.time()
  bands <- mclapply(seq_along(starts), one_chunk, mc.cores = bw, mc.preschedule = FALSE)
  bad <- vapply(bands, function(z) inherits(z, "try-error") || is.null(z), logical(1))
  if (any(bad)) stop("Chunk(s) failed: ", paste(which(bad), collapse = ", "), "\n", as.character(bands[[which(bad)[1]]]))
  cat("  done in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
  bands <- cbind(row_keys, rbindlist(bands))
  fwrite(bands, paste0(out_dir, "All_pred_bands_localities.csv.gz"))
  cat("Saved bands for", uniqueN(bands$unique_id), "localities\n")
  rm(bands, lat_list); gc()
}
rm(smp); gc()

res_dt <- merge(rbindlist(out), keys, by = "g")[, g := NULL]
setcolorder(res_dt, c("sample", "state_name", "year", "month", "expected", "simulated"))
setorder(res_dt, sample, state_name, year, month)
fwrite(res_dt, paste0(out_dir, "All_pred_samples.csv.gz"))

loc_dt <- rbindlist(out_loc)
loc_dt <- cbind(sel_keys[loc_dt$row], loc_dt[, .(sample, expected, simulated)])
setorder(loc_dt, unique_id, sample, year, month)
fwrite(loc_dt, paste0(out_dir, "All_pred_samples_localities.csv.gz"))

tot <- res_dt[, .(expected = sum(expected), simulated = sum(simulated)), by = sample]
cat("\nObserved total cases:", sum(cases),
    "\nExpected total, median [95% CI]:", round(median(tot$expected)),
    paste0("[", round(quantile(tot$expected, 0.025)), ", ", round(quantile(tot$expected, 0.975)), "]"),
    "\nSimulated total, median [95% PI]:", round(median(tot$simulated)),
    paste0("[", round(quantile(tot$simulated, 0.025)), ", ", round(quantile(tot$simulated, 0.975)), "]"), "\n")
cat("Done\n")
