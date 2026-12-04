# =================================================================
# Builds app/data/app_data.js for the targeting app (app/index.html)
# from one or more hold-out prediction folders made by predict_holdout.R.
#
#   Rscript app/prepare_app_data.R "Label A=path/to/holdout_2024" ["Label B=..."]
#
# Each folder needs All_predictions.csv.gz (eta, expected) and/or
# All_visited.csv.gz (expected, cases_lag1). The NB size and zero-probability
# come from All_locality_hyperpar.csv in the fit folder (the folder's parent),
# except that a p0 column in All_predictions.csv.gz (dl/train.py) gives a zero-probability per row;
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
    have <- names(fread(fp, nrows = 0))               # transformer runs add p0 (per row) and cases_lag1
    d <- fread(fp, select = intersect(c("unique_id", "year", "month", "cases", "expected", "eta", "p0", "cases_lag1"), have))
    d[, mu := exp(eta)]
    if (!"cases_lag1" %in% have) {
      if (file.exists(fv)) {
        v <- fread(fv, select = c("unique_id", "year", "month", "cases_lag1", "budget"))
        v <- v[budget == min(budget)][, budget := NULL]
        d <- merge(d, v, by = c("unique_id", "year", "month"), all.x = TRUE)
      } else d[, cases_lag1 := NA_integer_]
    }
  } else if (file.exists(fv)) {
    d <- fread(fv, select = c("unique_id", "year", "month", "cases", "cases_lag1", "expected", "budget"))
    d <- d[budget == min(budget)][, budget := NULL]
    d[, mu := invert_mu(expected, hp$size, hp$p0)]
  } else stop("Neither All_predictions.csv.gz nor All_visited.csv.gz in ", dir)
  d[, unique_id := as.character(unique_id)]
  err <- d[, max(abs(hurdle_mean(mu, hp$size, if ("p0" %in% names(d)) p0 else hp$p0) - expected) / pmax(expected, 1e-3))]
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
# The public page's map (app/build_public.py) shows each locality displaced at random, by adaptive donut geomasking: each point moves in a random
# direction by a distance between R/4 and R (uniform over that ring's area), where R is the distance to the locality's
# JITTER_K-th nearest locality (default 20), bounded by JITTER_KM_MIN and JITTER_KM_MAX (default 1-25 km). So an
# isolated village moves further than one in a cluster, and about k localities lie as close to the map point as the real
# one. Each point stays inside its own municipality (redrawn, then the ring shrunk, if it lands outside). The random
# numbers come from a seed kept with the data (JITTER_SEED_FILE, created once), not in the code: with a seed in a public
# repository anyone could recompute the displacements and undo them. The same seed gives the same map on every build, so
# rebuilt pages can't be averaged to recover the true points.
jit_k <- as.integer(Sys.getenv("JITTER_K", "20"))
jit_min <- as.numeric(Sys.getenv("JITTER_KM_MIN", "1")); jit_max <- as.numeric(Sys.getenv("JITTER_KM_MAX", "25"))
seed_file <- Sys.getenv("JITTER_SEED_FILE", path.expand("~/pixelMalariaBrazil_secrets/jitter_seed.txt"))
if (!file.exists(seed_file)) writeLines(as.character(sample.int(.Machine$integer.max, 1)), seed_file)
set.seed(as.integer(readLines(seed_file, n = 1)))
c0 <- st_coordinates(st_transform(locs, 5880))                         # SIRGAS 2000 / Brazil Polyconic, metres
R <- pmin(pmax(dbscan::kNN(c0, k = jit_k)$dist[, jit_k], 1000 * jit_min), 1000 * jit_max)
mun_poly <- st_transform(readRDS(file.path(root, "shapefile/legal_amazon_municipalities.rds")), 5880)
mun_poly <- st_make_valid(mun_poly)
mun_of <- match(as.integer(locs$MUN_IBGE), as.integer(floor(as.numeric(mun_poly$code_muni) / 10)))
xy_m <- matrix(NA_real_, nrow(locs), 2); todo <- seq_len(nrow(locs)); scale <- 1
for (attempt in 1:60) {
  if (!length(todo)) break
  if (attempt %% 15 == 0) scale <- scale * 0.7                         # shrink the ring if points keep landing outside
  Rt <- pmax(R[todo] * scale, 1000 * jit_min)
  ang <- runif(length(todo), 0, 2 * pi); rr <- sqrt(runif(length(todo), (Rt / 4)^2, Rt^2))
  cand <- cbind(c0[todo, 1] + rr * cos(ang), c0[todo, 2] + rr * sin(ang))
  ok <- is.na(mun_of[todo])
  has <- which(!ok)
  if (length(has)) {
    pts <- st_as_sf(data.frame(x = cand[has, 1], y = cand[has, 2]), coords = c("x", "y"), crs = 5880)
    hit <- st_intersects(pts, mun_poly)                                 # municipalities each candidate falls in
    ok[has] <- mapply(function(h, m) m %in% h, hit, mun_of[todo[has]])
  }
  xy_m[todo[ok], ] <- cand[ok, ]; todo <- todo[!ok]
}
n_free <- length(todo)                                                 # e.g. a locality whose own point lies outside
if (n_free) {                                                          # its municipality's polygon: jitter unconstrained
  ang <- runif(n_free, 0, 2 * pi); rr <- sqrt(runif(n_free, (R[todo] / 4)^2, R[todo]^2))
  xy_m[todo, ] <- cbind(c0[todo, 1] + rr * cos(ang), c0[todo, 2] + rr * sin(ang))
}
moved <- st_as_sf(data.frame(x = xy_m[, 1], y = xy_m[, 2]), coords = c("x", "y"), crs = 5880)
xy_jit <- st_coordinates(st_transform(moved, 4326))
xy <- st_coordinates(st_transform(locs, 4326))                          # this (local) page: true locations
dmv <- sqrt(rowSums((xy_m - c0)^2)) / 1000
cat(sprintf("Map points jittered (adaptive, k = %d): median %.1f km, 90%% %.1f km, max %.1f km; %d not kept inside their municipality\n",
            jit_k, median(dmv), quantile(dmv, .9), max(dmv), n_free))
# For the public page (app/build_public.py) only: localities the jitter still leaves weakly protected, i.e. at most
# PUBLIC_K (default 2) localities as close to the map point as the real one (mostly isolated villages on rivers), are
# placed at a random point anywhere in their municipality, so their dot says no more than the municipality label does.
# Kept here as lat_pub / lon_pub, the only coordinates the public page gets; this local page shows the true points.
pub_k <- as.integer(Sys.getenv("PUBLIC_K", "2"))
dtr <- sqrt(rowSums((xy_m - c0)^2))
nnq <- dbscan::frNN(c0, eps = max(dtr) + 1, query = xy_m, sort = FALSE)
k_after <- mapply(function(ds, r) sum(ds <= r), nnq$dist, dtr)
weak <- which(k_after <= pub_k & !is.na(mun_of))
xy_pub_m <- xy_m
if (length(weak)) {
  set.seed(as.integer(readLines(seed_file, n = 1)) + 2L)
  smp <- st_sample(mun_poly[mun_of[weak], ], size = rep(1L, length(weak)), type = "random", exact = TRUE, by_polygon = FALSE)
  xy_pub_m[weak, ] <- st_coordinates(smp)[, 1:2]
}
xy_pub <- st_coordinates(st_transform(st_as_sf(data.frame(x = xy_pub_m[, 1], y = xy_pub_m[, 2]), coords = c("x", "y"), crs = 5880), 4326))
cat(sprintf("Public page: %d weakly protected localities (<= %d as close) placed anywhere in their municipality\n", length(weak), pub_k))
# Localities appear on the page as random codes (L + 5 digits), not names or SIVEP ids (SIVEP is public, so its ids
# lead back to the village). The mapping stays with the data (LOCALITY_CODES); the other app/dl scripts read it to
# line their outputs up with the page. Codes come from the same secret seed, so they are stable across builds.
set.seed(as.integer(readLines(seed_file, n = 1)) + 1L)
codes <- sprintf("L%05d", sample(10000:99999, length(ids)))
map_file <- Sys.getenv("LOCALITY_CODES", path.expand("~/pixelMalariaBrazil_secrets/app_locality_codes.csv"))
fwrite(data.table(index = seq_along(ids) - 1L, code = codes, unique_id = ids, name = locs$NM_LOCAL,
                  municipality = as.integer(locs$MUN_IBGE)), map_file)
cat("Locality codes:", map_file, "\n")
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
    m$years[[as.character(y)]] <- c(list(mu = signif(fill(dy, "mu"), 4),
                                         cases = fill(dy, "cases"), lag1 = fill(dy, "cases_lag1")),
                                    if ("p0" %in% names(dy)) list(p0 = signif(fill(dy, "p0"), 4)))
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
            locs = list(id = codes, mun = as.integer(locs$MUN_IBGE), state = state,
                        lat = round(xy[, 2], 5), lon = round(xy[, 1], 5),
                        lat_pub = round(xy_pub[, 2], 4), lon_pub = round(xy_pub[, 1], 4)),
            jitter_km = c(jit_min, jit_max), jitter_k = jit_k,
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
