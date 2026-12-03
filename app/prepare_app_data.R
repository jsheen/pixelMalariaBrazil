# =================================================================
# Builds app/data/app_data.js for the targeting app (app/index.html)
# from one or more hold-out prediction folders made by predict_holdout.R.
#
#   Rscript app/prepare_app_data.R "Label A=path/to/holdout_2024" ["Label B=..."]
#
# Each folder needs All_predictions.csv.gz (eta, expected) and/or
# All_visited.csv.gz (expected, cases_lag1). The NB size and zero-probability
# come from All_locality_hyperpar.csv in the fit folder (the folder's parent),
# or from HYPERPAR=path/to/All_locality_hyperpar.csv if given.
# Runs with the same label are grouped as years of one model.
#
# The output holds observed case counts: it stays local (app/data is git-ignored).
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(sf); library(jsonlite) })

args <- commandArgs(trailingOnly = TRUE)
if (!length(args)) stop('Usage: Rscript app/prepare_app_data.R "Label=holdout_dir" ...')
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))), ".."))

read_hyper <- function(dir) {
  f <- file.path(dirname(normalizePath(dir)), "All_locality_hyperpar.csv")      # the fit's own
  if (!file.exists(f)) f <- Sys.getenv("HYPERPAR")
  if (!nzchar(f)) {
    f <- file.path(root, "results/locality_models_2km/All_locality_hyperpar.csv")
    message("Note: no hyperparameters next to ", dir, "; using the full 2 km fit's (", f, ")")
  }
  if (!file.exists(f)) stop("No hyperparameter file at ", f, " (set HYPERPAR=...)")
  hp <- fread(f)
  list(size = hp[grepl("^size", term), `0.5quant`],
       p0   = hp[grepl("zero-probability", term), `0.5quant`], file = f)
}

# expected count of the hurdle NB (INLA zeroinflatednbinomial0)
hurdle_mean <- function(mu, s, p0) (1 - p0) * mu / -expm1(-s * log1p(mu / s))
# invert it (vectorised bisection on log mu) when only `expected` is available
invert_mu <- function(e, s, p0) {
  lo <- rep(-20, length(e)); hi <- rep(12, length(e))
  for (i in 1:80) { mid <- (lo + hi) / 2; up <- hurdle_mean(exp(mid), s, p0) < e
                    lo[up] <- mid[up]; hi[!up] <- mid[!up] }
  exp((lo + hi) / 2)
}

runs <- list()
for (a in args) {
  label <- sub("=.*$", "", a); dir <- sub("^[^=]*=", "", a)
  hp <- read_hyper(dir)
  fp <- file.path(dir, "All_predictions.csv.gz"); fv <- file.path(dir, "All_visited.csv.gz")
  if (file.exists(fp)) {
    d <- fread(fp, select = c("unique_id", "year", "month", "cases", "expected", "eta"))
    d[, mu := exp(eta)]
    if (file.exists(fv)) {
      v <- fread(fv, select = c("unique_id", "year", "month", "cases_lag1", "budget"))
      v <- v[budget == min(budget)][, budget := NULL]
      d <- merge(d, v, by = c("unique_id", "year", "month"), all.x = TRUE)
    } else d[, cases_lag1 := NA_integer_]
  } else if (file.exists(fv)) {
    d <- fread(fv, select = c("unique_id", "year", "month", "cases", "cases_lag1", "expected", "budget"))
    d <- d[budget == min(budget)][, budget := NULL]
    d[, mu := invert_mu(expected, hp$size, hp$p0)]
  } else stop("Neither All_predictions.csv.gz nor All_visited.csv.gz in ", dir)
  d[, unique_id := as.character(unique_id)]
  err <- d[, max(abs(hurdle_mean(mu, hp$size, hp$p0) - expected) / pmax(expected, 1e-3))]
  cat(sprintf("%s: %s  rows=%d  years=%s  size=%.3f p0=%.3f  (max rel. check error %.1e)\n",
              label, dir, nrow(d), paste(unique(d$year), collapse = ","), hp$size, hp$p0, err))
  runs[[length(runs) + 1]] <- list(label = label, dir = dir, hp = hp, d = d)
}

# localities: every id in any run, with name and coordinates
ids <- sort(unique(unlist(lapply(runs, function(r) r$d$unique_id))))
locs <- st_read(file.path(root, "shapefile/locs_sf"), quiet = TRUE)
locs$unique_id <- as.character(locs$unique_id)
locs <- locs[match(ids, locs$unique_id), ]
if (anyNA(locs$unique_id)) stop(sum(is.na(locs$unique_id)), " ids not in shapefile/locs_sf")
xy <- st_coordinates(locs)
uf <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazonas", "14" = "Roraima", "15" = "Pará",
        "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão", "51" = "Mato Grosso")
state <- unname(uf[as.character(as.integer(locs$UF_IBGE))])

# per model, per year: loc-major arrays of 12 months (null = not predicted)
fill <- function(d, col) {
  out <- rep(NA_real_, length(ids) * 12)
  out[(match(d$unique_id, ids) - 1) * 12 + d$month] <- d[[col]]
  out
}
models <- list()
for (r in runs) {
  if (is.null(models[[r$label]]))
    models[[r$label]] <- list(label = r$label, size = r$hp$size, p0 = r$hp$p0, years = list(), insample = list(), sources = character())
  m <- models[[r$label]]
  for (y in sort(unique(r$d$year))) {
    dy <- r$d[year == y]
    m$insample[[as.character(y)]] <- grepl("insample_", r$dir)
    m$years[[as.character(y)]] <- list(mu = signif(fill(dy, "mu"), 4),
                                       cases = fill(dy, "cases"), lag1 = fill(dy, "cases_lag1"))
  }
  m$sources <- I(c(m$sources, r$dir))
  # effect estimates (IRRs) of the fit these predictions come from, for the Effects tab
  fi <- file.path(dirname(normalizePath(r$dir)), "All_locality.csv")
  if (is.null(m$irr) && file.exists(fi)) {
    irr <- fread(fi)[!grepl("^factor\\(year\\)|^\\(Intercept\\)$", term)]
    m$irr <- list(term = irr$term, est = signif(irr$IRR_median, 5),
                  lo = signif(irr$IRR_lower, 5), hi = signif(irr$IRR_upper, 5))
    m$irr_source <- fi
    m$train_end <- tryCatch(readRDS(file.path(dirname(fi), "All_prep.rds"))$train_end, error = function(e) NA)
  }
  # per-term contributions to log(mu), for the "why this locality" panel. The full table goes to
  # small per-municipality files (app/data/contrib/m<k>_<municipality>.js) loaded on click;
  # app_data.js only gets each term's coefficient and its mean over localities per month.
  fc <- file.path(r$dir, "All_contributions.csv.gz")
  if (file.exists(fc) && is.null(m$contrib)) {
    k <- match(r$label, names(models)) - 1               # 0-based model index, as in the page
    cdt <- fread(fc)[, unique_id := as.character(unique_id)]
    cterms <- grep("^c_", names(cdt), value = TRUE)
    coef <- vapply(cterms, function(cn) {                # coefficient = c / x where x is not 0
      xn <- sub("^c_", "x_", cn); if (!xn %in% names(cdt)) return(NA_real_)
      ok <- abs(cdt[[xn]]) > 1e-9; if (!any(ok)) NA_real_ else median(cdt[[cn]][ok] / cdt[[xn]][ok])
    }, numeric(1))
    mean_m <- cdt[, lapply(.SD, mean), by = month, .SDcols = cterms][order(month)]
    raw <- c("temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1", "ONI_lag1")
    cdt[, li := match(unique_id, ids)][, mun := as.integer(locs$MUN_IBGE)[li]]
    cdir <- file.path(root, "app/data/contrib"); dir.create(cdir, showWarnings = FALSE)
    unlink(Sys.glob(file.path(cdir, paste0("m", k, "_*.js"))))
    for (mu_ in unique(cdt$mun)) {
      sub_ <- cdt[mun == mu_][order(li, month)]
      vals <- lapply(c(cterms, raw), function(cn) round(sub_[[cn]], 4))
      names(vals) <- c(cterms, raw)
      writeLines(paste0("window.CONTRIB_IN(", toJSON(list(key = unbox(paste0("m", k, "_", mu_)), li = sub_$li - 1L,
                        month = sub_$month, v = vals), digits = NA), ");"),
                 file.path(cdir, paste0("m", k, "_", mu_, ".js")))
    }
    m$contrib <- list(dir = "data/contrib", key = paste0("m", k), terms = cterms, coef = unname(signif(coef, 6)),
                      mean = lapply(cterms, function(cn) signif(mean_m[[cn]], 5)))
    cat(sprintf("  contributions: %d terms, %d municipality files\n", length(cterms), uniqueN(cdt$mun)))
    rm(cdt)
  }
  models[[r$label]] <- m
}

out <- list(created = format(Sys.time(), "%Y-%m-%d %H:%M"), buffer_km = 2,
            locs = list(id = ids, name = locs$NM_LOCAL, mun = as.integer(locs$MUN_IBGE), state = state,
                        lat = round(xy[, 2], 5), lon = round(xy[, 1], 5)),
            models = unname(models))
dir.create(file.path(root, "app/data"), showWarnings = FALSE)
f <- file.path(root, "app/data/app_data.js")
writeLines(paste0("window.APP_DATA = ", toJSON(out, auto_unbox = TRUE, na = "null", digits = NA), ";"), f)
cat("Wrote", f, sprintf("(%.1f MB, %d localities)\n", file.size(f) / 1e6, length(ids)))

# state boundaries for the map (simplified to ~1 km)
st <- readRDS(file.path(root, "shapefile/legal_amazon_states.rds"))
st <- st_simplify(st_transform(st[, c("name_state", "abbrev_state")], 5880), dTolerance = 1000)
st <- st_transform(st, 4326)
gj <- tempfile(fileext = ".geojson")
st_write(st, gj, quiet = TRUE, layer_options = "COORDINATE_PRECISION=4")
fs <- file.path(root, "app/data/states.js")
writeLines(paste0("window.STATES = ", paste(readLines(gj, warn = FALSE), collapse = ""), ";"), fs)
cat("Wrote", fs, sprintf("(%.0f KB)\n", file.size(fs) / 1e3))

# municipality boundaries (IBGE 2020 via geobr, saved in shapefile/), drawn faintly under the points
fm <- file.path(root, "shapefile/legal_amazon_municipalities.rds")
if (file.exists(fm)) {
  mu <- st_transform(readRDS(fm), 5880)
  mu <- mu[lengths(st_intersects(mu, st_transform(st, 5880))) > 0, ]
  mu <- st_transform(st_simplify(mu, preserveTopology = TRUE, dTolerance = 800), 4326)
  mu <- mu[!st_is_empty(mu), c("code_muni", "name_muni")]
  mu <- st_collection_extract(mu, "POLYGON")             # tiny islands can collapse to points when simplified
  gm <- tempfile(fileext = ".geojson")
  st_write(mu, gm, quiet = TRUE, layer_options = "COORDINATE_PRECISION=3")
  fmu <- file.path(root, "app/data/munis.js")
  writeLines(paste0("window.MUNIS = ", paste(readLines(gm, warn = FALSE), collapse = ""), ";"), fmu)
  cat("Wrote", fmu, sprintf("(%d municipalities, %.0f KB)\n", nrow(mu), file.size(fmu) / 1e3))
}
