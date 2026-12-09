# Copy of app/prepare_realtime_data.R for the INLA zinb2 + neighbours fit (FIT_DIR=results/page/inla_zinb2_nb10_monthly):
# the neighbour terms are also replaced by their values as known on the plan day (as entered / with the nowcast, like
# the locality's own cases; NB_REALTIME from app/neighbours/nb_target_rows.py), and the page file gets the per-row
# zero-probability in real time (p0nc, p0raw: zinb2's depends on mu). Writes inla_realtime_<yr>_zinb2_nb.csv.gz and
# app/data/realtime_mining.js. Otherwise unchanged.
# =================================================================
# Builds app/data/realtime.js: the model's predictions for each month of the app year redone with only the
# information available on the planning date (the 10th of that month), for the Targeting tab.
#
#   Rscript app/prepare_realtime_data.R
#
# The fitted model is kept (the page's first model run; FIT_DIR). Its inputs are replaced by what was known
# on the 10th of month t, for the prediction of month t:
#   - cases (last month, 12-month mean): each of the last 12 months as entered in SIVEP by then (DT_DIGIT),
#     i.e. the model's counts minus the cases entered later; plus a nowcast of the missing ones (completeness by
#     state learnt from the PREVIOUS year; missing ~ (reported + 0.5)(1 - F)/F, shared out within the state in
#     proportion to reported + 0.5 x 12-month mean)
#   - forest area, population: the previous year's maps (MapBiomas and LandScan come out the year after)
#   - forest edge change: the latest year-over-year change known (previous year minus the one before)
#   - deforestation (last month; 12-month change): MapBiomas Alerta alerts published by then
#     (pipeline/pull_alerta_vintages.py), in place of the yearly MapBiomas totals spread over months
#   - climate: unchanged (ERA5-Land for last month is out by about the 8th)
#   - El Niño: unchanged (same for every locality, so it doesn't move the ranking)
#   - mining (fits with MINING=1 only): the garimpo map is the previous year's, as in the hold-out, so unchanged;
#     the 12-month Alerta illegal-mining input counts only clearings published by then
#     (<out_dir>/mining_realtime_<year>.csv.gz from pipeline/mining_features.py)
# Each replacement is standardised with the fit's own means/SDs and applied with the fit's coefficients as a
# change in log(mu): dnc (with nowcast) and draw (without). The page multiplies mu by exp(d).
# Also written: last month's counts (reported, nowcast) and the cases notified in each 10th-to-9th window.
# Needs: app_data.js, history merged.csv, the fit's All_prep.rds and All_contributions.csv.gz, SIVEP NOTIyy
# files for the previous, app and next year, <out_dir>/alerta_vintages.csv. Output holds case counts: local only.
#
# A fit with mining (FIT_DIR=.../caselags/mining) writes app/data/realtime_mining.js (window.REALTIME_MINING: its own
# changes in log(mu), dnc and draw, for the page run LABEL, default the INLA run with "mining" in its label) and
# <out_dir>/inla_realtime_<year>_mining.csv.gz; the transformer inputs and nowcast draws don't depend on the fit,
# so they are left to the run without mining.
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(jsonlite); library(yaml) })
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "../.."))
cfg <- read_yaml(file.path(root, "pipeline/config.yml"))
sivep_dir <- path.expand("~/pixelMalariaBrazil_secrets/sivep")
# the INLA fit behind the page's first model run (FIT_DIR=...; default the hold-out fit to 2023)
fit_dir <- Sys.getenv("FIT_DIR", file.path(root, "results/holdout_2km/train2023/caselags"))
MINING <- isTRUE(readRDS(file.path(fit_dir, "All_prep.rds"))$mining)
DAY <- 10L; BUF <- pi * 2^2

ad <- readLines(file.path(root, "app/data/app_data.js"), warn = FALSE)
ad <- fromJSON(sub(";\\s*$", "", sub("^window.APP_DATA = ", "", paste(ad, collapse = ""))), simplifyVector = FALSE)
# the page lists localities by code; the mapping (prepare_app_data.R) gives their ids, in the page's order
cmap <- fread(Sys.getenv("LOCALITY_CODES", path.expand("~/pixelMalariaBrazil_secrets/app_locality_codes.csv")),
              colClasses = list(character = "unique_id"))[order(index)]
if (!identical(cmap$code, unlist(ad$locs$id))) stop("Locality codes don't match app_data.js: rerun prepare_app_data.R")
ids <- cmap$unique_id; N <- length(ids)
yr <- as.integer(names(ad$models[[1]]$years)[1])
T0 <- yr * 12L                                    # t = year*12 + month; target months T0+1 .. T0+12
cat("App:", N, "localities, year", yr, "\n")
mstart <- function(t) as.IDate(sprintf("%d-%02d-01", (t - 1L) %/% 12L, (t - 1L) %% 12L + 1L))
plan_date <- function(t) mstart(t) + (DAY - 1L)

# ---- the fit's inputs and coefficients ------------------------------------------------------------
cf <- Sys.glob(file.path(fit_dir, c("holdout_*", "insample_*"), "All_contributions.csv.gz"))
if (!length(cf)) stop("No All_contributions.csv.gz under ", fit_dir)
cat("Fit:", cf[1], "\n")
cb <- fread(cf[1])
cb[, unique_id := as.character(unique_id)]
cb <- cb[unique_id %in% ids][, t := year * 12L + month]
terms <- c("log_cases_lag1", "log_cases_m12", "zero_lag1", "z_forest_area_prop", "z_population", "z_edge_change_lag1",
           "z_primary_prop_lag1", "z_secondary_prop_lag1", "z_deforestation_change_12mo_period_primary",
           "z_primary_prop_lag1:z_forest_area_prop", if (MINING) "z_mine_alerta_w10")
NBT <- c("z_nb10_log_lag1", "z_nb10_change")
if (!all(paste0("x_", NBT) %in% names(cb))) stop("Not a neighbours fit: no x_z_nb10_* in the contributions")
terms <- c(terms, NBT)
coef1 <- function(term) { x <- cb[[paste0("x_", term)]]; ok <- abs(x) > 1e-6; median(cb[[paste0("c_", term)]][ok] / x[ok]) }
B <- setNames(vapply(terms, coef1, 0), terms)
cat("Coefficients:\n"); print(round(B, 4))
sc <- as.data.table(readRDS(file.path(fit_dir, "All_prep.rds"))$scale_info)
z <- function(v, x) (x - sc[var == v, mean]) / sc[var == v, sd]

# ---- history: the model's case counts and yearly layers ---------------------------------------------
mg <- fread(path.expand(cfg$history), select = c("unique_id", "year", "month", "cases", "forest_area_prop", "edge_prop", "population"))
mg[, unique_id := as.character(unique_id)]
mg <- mg[year >= yr - 3L & unique_id %in% ids][, t := year * 12L + month]
yearly <- mg[, .(forest_area_prop = first(forest_area_prop), edge_prop = first(edge_prop), population = first(population)),
             by = .(unique_id, year)]

# ---- SIVEP ------------------------------------------------------------------------------------------
read_sivep <- function(y, digit = TRUE) {
  f <- file.path(sivep_dir, sprintf("NOTI%02d_SIVEP.csv", y %% 100))
  if (!file.exists(f)) f <- paste0(f, ".gz")                    # the files are now stored gzipped
  if (!file.exists(f)) return(NULL)
  cols <- c("DT_NOTIF", if (digit) "DT_DIGIT")
  x <- fread(f, colClasses = "character", select = c(cols, "MUN_INFE", "LOC_INFE", "RES_EXAM", "ID_LVC "))
  setnames(x, trimws(names(x)))
  x <- x[RES_EXAM != "1" & trimws(ID_LVC) != "1" & MUN_INFE != "" & LOC_INFE != ""]
  x[, `:=`(unique_id = paste0(MUN_INFE, "_", as.integer(LOC_INFE)), uf = substr(MUN_INFE, 1, 2),
           n = as.IDate(DT_NOTIF, format = "%d/%m/%Y"))]
  if (digit) x[, e := as.IDate(DT_DIGIT, format = "%d/%m/%Y")]
  x[, intersect(c("MUN_INFE", "LOC_INFE", "RES_EXAM", "ID_LVC", cols), names(x)) := NULL][]
}
s <- rbind(read_sivep(yr - 1L), read_sivep(yr))
if (!any(year(s$n) == yr - 1L, na.rm = TRUE)) stop("Need NOTI", (yr - 1) %% 100, "_SIVEP.csv (previous year's entry dates)")
s <- s[!is.na(n) & !is.na(e)][, u := year(n) * 12L + month(n)]
cat(sprintf("SIVEP %d-%d: %s cases with entry dates\n", yr - 1L, yr, format(nrow(s), big.mark = ",")))

# completeness by state from the previous year: share entered within x days of the start of the case's month
tr <- s[year(n) == yr - 1L][, x := as.integer(e - (n - mday(n) + 1L))]
Fcdf <- tr[, .(cdf = list(ecdf(x))), by = uf]
F_at <- function(st, x) { f <- Fcdf[uf == st, cdf]; if (!length(f)) 1 else f[[1]](x) }

# ---- cases as known on the 10th of each target month ----------------------------------------------------
known <- vector("list", 12); tok <- vector("list", 12)
for (k in 1:12) {
  t <- T0 + k; pd <- plan_date(t); us <- (t - 12L):(t - 1L)
  late <- s[u %in% us & e > pd, .N, by = .(unique_id, u)]
  d <- CJ(unique_id = ids, u = us)
  d[mg, on = .(unique_id, u = t), final := i.cases]
  d[late, on = .(unique_id, u), late := i.N][is.na(late), late := 0L]
  d[, `:=`(rep = pmax(final - late, 0), st = substr(unique_id, 1, 2))]
  d[, m12rep := mean(rep, na.rm = TRUE), by = unique_id]
  comp <- unique(d[, .(st, u)])[, F := mapply(F_at, st, as.integer(pd - mstart(u)))]
  d[comp, on = .(st, u), F := i.F]
  d[, w := fcoalesce(rep, 0) + 0.5 * fcoalesce(m12rep, 0)]
  d[, `:=`(obs = sum(rep, na.rm = TRUE), wsum = sum(w)), by = .(st, u)]
  d[, nc := rep + fifelse(F < 1 & wsum > 0, (obs + 0.5) * (1 - F) / F * w / wsum, 0)]
  known[[k]] <- d[, .(t = t, lag_final = final[u == t - 1L], lag_rep = rep[u == t - 1L], lag_nc = nc[u == t - 1L],
                      F_last = F[u == t - 1L], m12_final = mean(final), m12_rep = mean(rep), m12_nc = mean(nc)), by = unique_id]
  tok[[k]] <- d[, .(unique_id, t = t, u, cases_rep = rep, cases_nc = nc)]   # per history month, for the transformer
  L <- d[u == t - 1L]
  cat(sprintf("  plan %s: last month %s of %s cases entered (%.0f%%); nowcast %s; months before: %.1f%% entered\n",
      format(pd), format(sum(L$rep, na.rm = TRUE), big.mark = ","), format(sum(L$final, na.rm = TRUE), big.mark = ","),
      100 * sum(L$rep, na.rm = TRUE) / sum(L$final, na.rm = TRUE), format(round(sum(L$nc, na.rm = TRUE)), big.mark = ","),
      100 * d[u < t - 1L, sum(rep, na.rm = TRUE) / sum(final, na.rm = TRUE)]))
}
K <- rbindlist(known)

# ---- yearly layers as known in year yr: maps up to yr - 1 ---------------------------------------
Y <- CJ(unique_id = ids, t = T0 + 1:12)
Y[yearly[year == yr - 1L], on = .(unique_id), `:=`(fa = i.forest_area_prop, pop = i.population)]
# edge_change_lag1(t) = edge(year of t-1) - edge(year of t-13); with maps only to yr-1, the latest change known
Y[, y1 := pmin((t - 2L) %/% 12L, yr - 1L)][, y0 := y1 - 1L]
Y[yearly, on = .(unique_id, y1 = year), e1 := i.edge_prop]
Y[yearly, on = .(unique_id, y0 = year), e0 := i.edge_prop]
Y[, edge_change := e1 - e0]

# ---- deforestation: Alerta alerts published by the planning date --------------------------------------
fv <- file.path(path.expand(cfg$out_dir), "alerta_vintages.csv")
if (!file.exists(fv)) stop("Missing ", fv, ": run pipeline/pull_alerta_vintages.py")
av <- fread(fv)[defo_type %in% c("primary", "secondary")][, unique_id := as.character(unique_id)]
av <- av[unique_id %in% ids]
av[, `:=`(d = as.integer(substr(det_month, 1, 4)) * 12L + as.integer(substr(det_month, 6, 7)),
          kn = as.integer(substr(known_from, 1, 4)) * 12L + as.integer(substr(known_from, 6, 7)))]
Dk <- rbindlist(lapply(T0 + 1:12, function(t) {
  a <- av[kn <= t & d >= t - 24L & d <= t - 1L]
  a[, .(pri_last = sum(deforestation_m2[defo_type == "primary" & d == t - 1L]),
        sec_last = sum(deforestation_m2[defo_type == "secondary" & d == t - 1L]),
        pri_12 = sum(deforestation_m2[defo_type == "primary" & d >= t - 12L]),
        pri_prev = sum(deforestation_m2[defo_type == "primary" & d < t - 12L])), by = unique_id][, t := t]
}))
cat(sprintf("Alerta known on the 10th of the next month: %.1f km² of %.1f km² detected in %d and eventually published\n",
            Dk[, sum(pri_last + sec_last)] / 1e6, av[d >= T0 & d < T0 + 12L, sum(deforestation_m2)] / 1e6, yr))

# ---- the transformer's inputs as known on the 10th of each target month t ---------------------------
# The transformer reads a sequence of monthly tokens (dl/model.py), so its inputs are replaced token by token:
#   cases of the 12 months before t: as entered by then (cases_rep) and with the nowcast (cases_nc);
#     months t-24 .. t-13 keep their final counts (over 98% entered by then)
#   covariates of the tokens in year yr (up to and including t), built as for the INLA terms above:
#     forest area, population: yr - 1 maps; edge change: latest change known; deforestation: Alerta published by t
# Tokens before year yr keep the panel's values. dl/predict_realtime.py reads this file. Holds case counts: stays
# with the data (out_dir), outside the repository.
TU <- rbindlist(lapply(T0 + 1:12, function(t) data.table(t = t, u = (T0 + 1L):t)))
YT <- CJ(unique_id = ids, k = seq_len(nrow(TU)))[, `:=`(t = TU$t[k], u = TU$u[k])][, k := NULL]
YT[yearly[year == yr - 1L], on = .(unique_id), `:=`(forest_area_prop = i.forest_area_prop, population = i.population)]
YT[, y1 := pmin((u - 2L) %/% 12L, yr - 1L)][, y0 := y1 - 1L]
YT[yearly, on = .(unique_id, y1 = year), e1 := i.edge_prop]
YT[yearly, on = .(unique_id, y0 = year), e0 := i.edge_prop]
YT[, `:=`(edge_change_lag1 = e1 - e0, y1 = NULL, y0 = NULL, e1 = NULL, e0 = NULL)]
DT <- rbindlist(lapply(seq_len(nrow(TU)), function(k) {
  t <- TU$t[k]; uu <- TU$u[k]
  av[kn <= t & d >= uu - 24L & d <= uu - 1L,
     .(pri_last = sum(deforestation_m2[defo_type == "primary" & d == uu - 1L]),
       sec_last = sum(deforestation_m2[defo_type == "secondary" & d == uu - 1L]),
       pri_12 = sum(deforestation_m2[defo_type == "primary" & d >= uu - 12L]),
       pri_prev = sum(deforestation_m2[defo_type == "primary" & d < uu - 12L])), by = unique_id][, `:=`(t = t, u = uu)]
}))
YT[DT, on = .(unique_id, t, u), `:=`(pl = i.pri_last, sl = i.sec_last, p12 = i.pri_12, pp = i.pri_prev)]
for (v in c("pl", "sl", "p12", "pp")) set(YT, which(is.na(YT[[v]])), v, 0)
YT[, `:=`(primary_prop_lag1 = pl / 1e6 / BUF, secondary_prop_lag1 = sl / 1e6 / BUF,
          deforestation_change_12mo_period_primary = (p12 - pp) / 1e6 / BUF, pl = NULL, sl = NULL, p12 = NULL, pp = NULL)]
if (!MINING) {
  TI <- merge(rbindlist(tok), YT, by = c("unique_id", "t", "u"), all = TRUE)
  fti <- file.path(path.expand(cfg$out_dir), sprintf("transformer_inputs_%d.csv.gz", yr))
  fwrite(TI, fti)
  cat(sprintf("Wrote %s: %s rows (locality x target month x input month)\n", fti, format(nrow(TI), big.mark = ",")))
}

# ---- assemble the change in log(mu) -------------------------------------------------------------------
X <- cb[t > T0 & t <= T0 + 12L, c("unique_id", "t", paste0("x_", terms)), with = FALSE]
setnames(X, paste0("x_", terms), paste0("x", seq_along(terms)))      # x1..x10 in the order of `terms`
X <- K[X, on = .(unique_id, t)]; X <- Y[X, on = .(unique_id, t)]; X <- Dk[X, on = .(unique_id, t)]
for (v in c("pri_last", "sec_last", "pri_12", "pri_prev")) set(X, which(is.na(X[[v]])), v, 0)
cat(sprintf("Check: model's last-month and 12-month inputs reproduced from the history for %.1f%% / %.1f%% of rows\n",
            100 * X[, mean(abs(log1p(lag_final) - x1) < 1e-6, na.rm = TRUE)],
            100 * X[, mean(abs(log1p(m12_final) - x2) < 1e-6, na.rm = TRUE)]))
X[, `:=`(zfa = fifelse(is.na(fa), x4, z("forest_area_prop", fa)),
         zpop = fifelse(is.na(pop), x5, z("population", pop)),
         zec = fifelse(is.na(edge_change), x6, z("edge_change_lag1", edge_change)),
         zp = z("primary_prop_lag1", pri_last / 1e6 / BUF), zs = z("secondary_prop_lag1", sec_last / 1e6 / BUF),
         zdc = z("deforestation_change_12mo_period_primary", (pri_12 - pri_prev) / 1e6 / BUF))]
X[, `:=`(d_year = B[4] * (zfa - x4) + B[5] * (zpop - x5) + B[6] * (zec - x6),
         d_defo = B[7] * (zp - x7) + B[8] * (zs - x8) + B[9] * (zdc - x9) + B[10] * (zp * zfa - x10))]
if (MINING) {                               # Alerta illegal mining as known on the 10th: the u = t row
  fm <- file.path(path.expand(cfg$out_dir), sprintf("mining_realtime_%d.csv.gz", yr))
  if (!file.exists(fm)) stop("Missing ", fm, ": run pipeline/mining_features.py")
  mr <- fread(cmd = paste("gzip -dc", shQuote(fm)), select = c("unique_id", "t", "u", "mine_alerta_w10"))
  mr <- mr[t == u][, unique_id := as.character(unique_id)]
  X[mr, on = .(unique_id, t), ma := i.mine_alerta_w10]
  X[, d_defo := d_defo + B[11] * (fifelse(is.na(ma), x11, z("mine_alerta_w10", ma)) - x11)]
  cat(sprintf("Mining: as known on the 10th, the Alerta input is below its hold-out value for %.1f%% of locality-months\n",
              100 * X[, mean(z("mine_alerta_w10", ma) < x11 - 1e-6, na.rm = TRUE)]))
}
dcase <- function(lag, m12) with(X, B[1] * (log1p(lag) - x1) + B[2] * (log1p(m12) - x2) + B[3] * ((lag == 0) - x3))
# neighbour terms as known on the plan day (pipeline/neighbours/neighbour_features_realtime.py, target row)
nbk <- fread(path.expand(Sys.getenv("NB_REALTIME", "~/pixelMalariaBrazil_secrets/realtime/neighbour_features_realtime_2024_target.csv.gz")),
             colClasses = list(character = "unique_id"))
X[nbk, on = .(unique_id, t), `:=`(nb1_rep = i.nb1_rep, nb2_rep = i.nb2_rep, nb1_nc = i.nb1_nc, nb2_nc = i.nb2_nc)]
xn1 <- X[[paste0("x", match(NBT[1], terms))]]; xn2 <- X[[paste0("x", match(NBT[2], terms))]]
dnb <- function(a, b) B[[NBT[1]]] * (fcoalesce(z("nb10_log_lag1", a), xn1) - xn1) + B[[NBT[2]]] * (fcoalesce(z("nb10_change", b), xn2) - xn2)
X[, `:=`(dnb_nc = dnb(nb1_nc, nb2_nc), dnb_rep = dnb(nb1_rep, nb2_rep))]
cat("Neighbour terms, change in log(mu) as entered: median", round(median(X$dnb_rep, na.rm = TRUE), 3),
    "; with nowcast:", round(median(X$dnb_nc, na.rm = TRUE), 3), "\n")
X[, `:=`(d_nc = dcase(lag_nc, m12_nc) + dnb_nc, d_rep = dcase(lag_rep, m12_rep) + dnb_rep)]   # cases: own + neighbours
X <- X[!is.na(d_nc + d_year + d_defo)]
X[, `:=`(dnc = d_year + d_defo + d_nc, draw = d_year + d_defo + d_rep)]
q <- function(v) sprintf("median %+.3f, 5-95%% %+.2f to %+.2f", median(v), quantile(v, .05), quantile(v, .95))
cat("Change in log(mu), by input:\n  yearly layers:", q(X$d_year), if (MINING) "\n  deforestation + mining:" else "\n  deforestation:", q(X$d_defo),
    "\n  cases + nowcast:", q(X$d_nc), "\n  cases, no nowcast:", q(X$d_rep), "\n")

idx <- (match(X$unique_id, ids) - 1L) * 12L + (X$t - T0 - 1L)
arr <- function(v, dig) { a <- rep(NA_real_, N * 12); a[idx + 1L] <- round(v, dig); a }

# ---- cases notified in each planning window (10th to the 9th of the next month) ---------------------
nx <- read_sivep(yr + 1L, digit = FALSE)
if (is.null(nx)) message("No ", yr + 1L, " SIVEP file: the December window is missing January")
w <- rbind(s[, .(unique_id, n)], nx[, .(unique_id, n)])
w <- w[!is.na(n)][, wm := fifelse(mday(n) >= DAY, month(n), month(n) - 1L) + 12L * (year(n) - yr)]
w <- w[wm >= 1L & wm <= 12L & unique_id %in% ids]
W <- w[, .N, by = .(j = (match(unique_id, ids) - 1L) * 12L + (wm - 1L))][order(j)]
cat(sprintf("Window cases (Jan %d %d - Jan %d %d): %s\n", DAY, yr, DAY - 1L, yr + 1L, format(sum(W$N), big.mark = ",")))

# ---- for the real-time model comparison and the nowcast draws (dl/bootstrap_compare.py --realtime,
#      dl/nowcast_draws.py): local files in out_dir, as they hold case counts ----------------------------
# per locality-month: INLA's hold-out eta, its case-history terms with final counts (x1-x3), the change from the
# other real-time inputs (d_other), the changes with/without the nowcast, last month's counts, and window cases
ph <- fread(Sys.glob(file.path(fit_dir, "holdout_*", "All_predictions.csv.gz"))[1], select = c("unique_id", "year", "month", "eta"))
ph[, `:=`(unique_id = as.character(unique_id), t = year * 12L + month)]
IR <- ph[X, on = .(unique_id, t)][, .(unique_id, year = (t - 1L) %/% 12L, month = (t - 1L) %% 12L + 1L, eta_final = eta,
                                     x1, x2, x3, d_other = d_year + d_defo, d_nc, d_rep, lag_final, lag_rep, lag_nc)]
IR[, j := (match(unique_id, ids) - 1L) * 12L + (month - 1L)]
IR[W, on = .(j), window_cases := i.N][is.na(window_cases), window_cases := 0L][, j := NULL]
IR[, `:=`(B1 = B[1], B2 = B[2], B3 = B[3])]
IR[, `:=`(d_nb_nc = X$dnb_nc, d_nb_rep = X$dnb_rep, nb1_nc = X$nb1_nc, nb2_nc = X$nb2_nc,   # for dl/neighbours/nowcast_draws_nb.py
          Bn1 = B[[NBT[1]]], Bn2 = B[[NBT[2]]], n1_mean = sc[var == "nb10_log_lag1", mean], n1_sd = sc[var == "nb10_log_lag1", sd],
          n2_mean = sc[var == "nb10_change", mean], n2_sd = sc[var == "nb10_change", sd])]
fir <- file.path(path.expand(cfg$out_dir), sprintf("inla_realtime_%d_zinb2_nb.csv.gz", yr))
fwrite(IR, fir); cat("Wrote", fir, "\n")
if (MINING) {
  labs <- vapply(ad$models, function(m) m$label, "")
  label <- Sys.getenv("LABEL", labs[grepl("mining", labs, ignore.case = TRUE) & !grepl("transformer", labs, ignore.case = TRUE)][1])
  if (is.na(label) || !label %in% labs) stop("No INLA run with mining on the page: set LABEL")
  out <- list(label = label, year = yr, created = format(Sys.time(), "%Y-%m-%d %H:%M"), dnc = arr(X$dnc, 4), draw = arr(X$draw, 4))
  hp <- fread(file.path(fit_dir, "All_locality_hyperpar.csv"))          # zinb2: zero-probability per row (hurdle form)
  s_ <- hp[grepl("^size", term), `0.5quant`]; al <- hp[grepl("alpha", term), `0.5quant`]
  p0z <- function(eta) { mu <- exp(eta); p <- 1 - (mu / (1 + mu))^al; p + (1 - p) * (s_ / (s_ + mu))^s_ }
  if (length(al) == 1) out <- c(out, list(p0nc = arr(p0z(IR$eta_final + X$dnc), 4), p0raw = arr(p0z(IR$eta_final + X$draw), 4)))
  fo <- file.path(root, "app/data/realtime_mining.js")
  writeLines(paste0("window.REALTIME_MINING = ", toJSON(out, auto_unbox = TRUE, na = "null", digits = NA), ";"), fo)
  cat("Wrote", fo, sprintf("(%.1f MB) for '%s'\n", file.size(fo) / 1e6, label))
  quit(save = "no")
}
# completeness draws: each draw takes the delays of one random month of the previous year, per state and target
# month, so the share entered by the 10th varies as much as it did from month to month (NOWCAST_DRAWS, default 50)
nd <- as.integer(Sys.getenv("NOWCAST_DRAWS", "50")); set.seed(324)
Fm <- tr[uf %in% unique(substr(ids, 1, 2)), .(cdf = list(ecdf(x))), by = .(uf, m = month(n))]
FD <- rbindlist(lapply(T0 + 1:12, function(t) { pd <- plan_date(t); us <- (t - 12L):(t - 1L)
  rbindlist(lapply(unique(Fm$uf), function(st) { ms <- Fm[uf == st]
    pick <- sample(nrow(ms), nd, replace = TRUE)
    rbindlist(lapply(seq_len(nd), function(b) data.table(st = st, t = t, u = us, b = b,
                                                         F = ms$cdf[[pick[b]]](as.integer(pd - mstart(us))))))
  })) }))
ffd <- file.path(path.expand(cfg$out_dir), sprintf("nowcast_completeness_draws_%d.csv.gz", yr))
fwrite(FD, ffd)
cat(sprintf("Wrote %s: %d draws; share of last month entered by the 10th, 5-95%% across draws: %s\n", ffd, nd,
    FD[u == t - 1L, sprintf("%.2f to %.2f", quantile(F, .05), quantile(F, .95))]))

stn <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazonas", "14" = "Roraima", "15" = "Pará",
         "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão", "51" = "Mato Grosso")
Fst <- X[, .(F = round(sum(lag_rep, na.rm = TRUE) / sum(lag_final, na.rm = TRUE), 3)), by = .(st = substr(unique_id, 1, 2))]
out <- list(created = format(Sys.time(), "%Y-%m-%d %H:%M"), year = yr, days = I(DAY), months = I(1:12),
            completeness_from = yr - 1L, entered_share = as.list(setNames(Fst$F, stn[Fst$st])),
            dnc = arr(X$dnc, 4), draw = arr(X$draw, 4), lag_rep = arr(X$lag_rep, 0), lag_nc = arr(X$lag_nc, 2),
            window = list(start_day = DAY, j = W$j, n = W$N))
fo <- file.path(root, "app/data/realtime.js")
writeLines(paste0("window.REALTIME = ", toJSON(out, auto_unbox = TRUE, na = "null", digits = NA), ";"), fo)
cat("Wrote", fo, sprintf("(%.1f MB)\n", file.size(fo) / 1e6))
