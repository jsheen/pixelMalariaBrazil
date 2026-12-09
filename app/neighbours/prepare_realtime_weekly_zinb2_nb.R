# Copy of app/weekly/prepare_realtime_weekly.R for the INLA zinb2 + 4-week neighbours fit
# (FIT_DIR=results/page/inla_zinb2_nb10_4wk_weekly): the neighbour terms are also replaced by their values as known on the
# plan day (as entered / with the nowcast). Writes only inla_realtime_<yr>_zinb2_nb.csv.gz. Otherwise unchanged.
# =================================================================
# Weekly copy of app/prepare_realtime_data.R: the weekly models' inputs for each epi week of the hold-out year
# as known on the plan day (the week's Monday: Sunday + weekly.plan_offset_days), for the weekly page.
#
#   Rscript app/weekly/prepare_realtime_weekly.R
#
# The weekly INLA fit is kept (FIT_DIR, default results/weekly/holdout_2km/train2023_fixrho). For the prediction
# of week t, inputs are replaced by what was known on the plan day of week t, as in the monthly version:
#   - cases (last week, 52-week mean): weeks t-26 .. t-1 as entered in SIVEP by then (DT_DIGIT); earlier weeks
#     keep their final counts (a week counts as complete after 26 weeks: pipeline/weekly/config.yml); plus a nowcast
#     of the missing ones: completeness by state learnt from the PREVIOUS epi year (days from the case's week's
#     Sunday to entry); missing ~ (reported + 0.5)(1 - F)/F, shared out within the state in proportion to
#     reported + 0.5 x 52-week mean
#   - forest area, population: the previous year's maps; forest edge change: the latest year-over-year change known
#   - deforestation (last week; 52-week change): MapBiomas Alerta alerts published by then (alerta_vintages_weekly.csv)
#   - mining: the 52-week Alerta illegal-mining input counts only clearings published by then
#     (mining_realtime_2024.csv.gz from pipeline/weekly/mining_features.py); the garimpo map is unchanged
#   - climate, El Niño: unchanged
# Each replacement is standardised with the fit's means/SDs and applied with the fit's coefficients as a change in
# log(mu). Cases notified in each planning window (the plan day to the day before the next one) are counted for
# scoring. Needs <out_dir>/history_2021_2024.csv.gz (the 2021+ rows of the weekly merged.csv.gz; awk extract) and
# the SIVEP NOTIyy files for the previous, hold-out and next year.
# Writes (case counts: local only, in out_dir = ~/pixelMalariaBrazil_secrets/realtime_weekly):
#   inla_realtime_<yr>.csv.gz          per locality-week: eta_final, x1-x3, d_other, d_nc, d_rep, lag_*, window_cases
#   transformer_cases_<yr>.csv.gz      unique_id, t, u, cases_rep, cases_nc, m52rep for u = t-26 .. t-1 (rows with cases or
#                                      a nowcast share: the rest have none either way)
#   nowcast_completeness_draws_<yr>.csv.gz  st, t, u, b, F: per state and target week, the delays of one random week
#                                      of the previous year (NOWCAST_DRAWS draws, default 50; dl/weekly/nowcast_draws_weekly.py)
#   transformer_covs_<yr>.csv.gz       covariates of tokens u in epi year yr (u <= t) as known on week t's plan day:
#                                      forest_area_prop, population, edge_change_lag1 (by u); deforestation (by t, u;
#                                      every locality-week of yr, zeros included)
#   entered_share_<yr>.csv             share of last week's cases entered by the plan day, by state
# t and u are global week indices (pipeline/weekly/epiweek.R).
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(yaml) })
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "../.."))
source(file.path(root, "pipeline/weekly/epiweek.R"))
cfg <- read_yaml(file.path(root, "pipeline/weekly/config.yml"))
out_dir <- path.expand(cfg$out_dir)
sivep_dir <- path.expand("~/pixelMalariaBrazil_secrets/sivep")
fit_dir <- Sys.getenv("FIT_DIR", file.path(root, "results/weekly/holdout_2km/train2023_fixrho"))
OFF <- as.integer(cfg$weekly$plan_offset_days); BUF <- pi * 2^2; K <- as.integer(cfg$sivep$nowcast$max_delay_weeks)
gz <- function(f, ...) fread(cmd = paste("gzip -dc", shQuote(f)), ...)

ph <- gz(Sys.glob(file.path(fit_dir, "holdout_*", "All_predictions.csv.gz"))[1],
         select = c("unique_id", "year", "week", "eta"), colClasses = list(character = "unique_id"))
yr <- ph$year[1]; ids <- sort(unique(ph$unique_id)); N <- length(ids)
ph[, t := week_idx(epi_year_start(year) + 7L * (week - 1L))]
TS <- sort(unique(ph$t)); nT <- length(TS)
plan_day <- function(t) idx_start(t) + OFF
cat(sprintf("Fit %s: %d localities, epi year %d, %d weeks (t = %d .. %d)\n", fit_dir, N, yr, nT, min(TS), max(TS)))

# ---- the fit's coefficients and scaling -------------------------------------------------------------------
NBT <- c("z_nb10_log_lag1", "z_nb10_change")
terms <- c("log_cases_lag1", "log_cases_m52", "zero_lag1", "z_forest_area_prop", "z_population", "z_edge_change_lag1",
           "z_primary_prop_lag1", "z_secondary_prop_lag1", "z_deforestation_change_52wk_period_primary",
           "z_primary_prop_lag1:z_forest_area_prop", "z_mine_alerta_w10")
lc <- fread(file.path(fit_dir, "All_locality.csv"))
B <- setNames(lc$log_mean[match(terms, lc$term)], terms)
B <- c(B, setNames(lc$log_mean[match(NBT, lc$term)], NBT))
if (anyNA(B)) stop("Missing coefficients: ", paste(terms[is.na(B)], collapse = ", "))
cat("Coefficients:\n"); print(round(B, 4))
sc <- as.data.table(readRDS(file.path(fit_dir, "All_prep.rds"))$scale_info)
z <- function(v, x) (x - sc[var == v, mean]) / sc[var == v, sd]

# ---- history (final counts and layers), 2021+ ----------------------------------------------------------------
mg <- gz(file.path(out_dir, "history_2021_2024.csv.gz"), colClasses = list(character = "unique_id"))
mg <- mg[unique_id %in% ids][, t := week_idx(epi_year_start(year) + 7L * (week - 1L))]
setkey(mg, unique_id, t)
mg[, edge_change_lag1 := shift(edge_prop - shift(edge_prop, 52L), 1L), by = unique_id]
yearly <- mg[, .(forest_area_prop = first(forest_area_prop), edge_prop = first(edge_prop), population = first(population)),
             by = .(unique_id, year)]
mf <- gz(file.path(dirname(path.expand(cfg$history)), "mining_features.csv.gz"), select = c("unique_id", "year", "week", "mine_alerta_w10"),
         colClasses = list(character = "unique_id"))
mf <- mf[year == yr & unique_id %in% ids][, t := week_idx(epi_year_start(year) + 7L * (week - 1L))]

# final inputs of each target week (what the hold-out used), x1..x11 in the order of `terms`
X <- mg[t %in% TS, .(unique_id, t, cases, fa = forest_area_prop, pop = population, ec = edge_change_lag1,
                     pp = primary_prop_lag1, sp = secondary_prop_lag1, dc = deforestation_change_52wk_period_primary)]
lagf <- mg[, .(unique_id, t = t + 1L, lag_final = cases)]
m52f <- mg[, .(t, m52_final = frollmean(cases, 52L)), by = unique_id][, t := t + 1L]
X[lagf, on = .(unique_id, t), lag_final := i.lag_final][m52f, on = .(unique_id, t), m52_final := i.m52_final]
X[mf, on = .(unique_id, t), ma := i.mine_alerta_w10][is.na(ma), ma := 0]
X[, `:=`(x1 = log1p(lag_final), x2 = log1p(m52_final), x3 = as.numeric(lag_final == 0), x4 = z("forest_area_prop", fa),
         x5 = z("population", pop), x6 = z("edge_change_lag1", ec), x7 = z("primary_prop_lag1", pp),
         x8 = z("secondary_prop_lag1", sp), x9 = z("deforestation_change_52wk_period_primary", dc))]
X[, `:=`(x10 = x7 * x4, x11 = z("mine_alerta_w10", ma))]
# neighbour terms: final values (the hold-out's) and as known on the plan day (target row of
# pipeline/neighbours/neighbour_features_realtime.py --weekly, via app/neighbours/nb_target_rows.py --weekly)
NBT <- c("z_nb10_log_lag1", "z_nb10_change")
nbf <- gz(path.expand("~/pixelMalariaBrazil_secrets/twokm_weekly/neighbour_features_10km_4wk.csv.gz"),
          colClasses = list(character = "unique_id"))[year == yr]
nbf[, t := week_idx(epi_year_start(year) + 7L * (week - 1L))]
X[nbf, on = .(unique_id, t), `:=`(n1_fin = i.nb10_log_lag1, n2_fin = i.nb10_change)]
nbk <- gz(path.expand("~/pixelMalariaBrazil_secrets/realtime_weekly/neighbour_features_realtime_2024_4wk_target.csv.gz"),
          colClasses = list(character = "unique_id"))
X[nbk, on = .(unique_id, t), `:=`(nb1_rep = i.nb1_rep, nb2_rep = i.nb2_rep, nb1_nc = i.nb1_nc, nb2_nc = i.nb2_nc)]
X[, `:=`(xn1 = z("nb10_log_lag1", n1_fin), xn2 = z("nb10_change", n2_fin))]
cat(sprintf("Neighbour inputs: final for %.1f%%, as known for %.1f%% of locality-weeks\n", 100 * mean(!is.na(X$xn1)), 100 * mean(!is.na(X$nb1_nc))))

# ---- SIVEP: notification and entry dates ---------------------------------------------------------------------
read_sivep <- function(y, digit = TRUE) {
  f <- file.path(sivep_dir, sprintf("NOTI%02d_SIVEP.csv.gz", y %% 100))
  if (!file.exists(f)) return(NULL)
  cols <- c("DT_NOTIF", if (digit) "DT_DIGIT")
  x <- gz(f, colClasses = "character", select = c(cols, "MUN_INFE", "LOC_INFE", "RES_EXAM", "ID_LVC "))
  setnames(x, trimws(names(x)))
  x <- x[RES_EXAM != "1" & trimws(ID_LVC) != "1" & MUN_INFE != "" & LOC_INFE != ""]
  x[, `:=`(unique_id = paste0(MUN_INFE, "_", as.integer(LOC_INFE)), uf = substr(MUN_INFE, 1, 2),
           n = as.IDate(DT_NOTIF, format = "%d/%m/%Y"))]
  if (digit) x[, e := as.IDate(DT_DIGIT, format = "%d/%m/%Y")]
  x[, intersect(c("MUN_INFE", "LOC_INFE", "RES_EXAM", "ID_LVC", cols), names(x)) := NULL][]
}
s <- rbindlist(lapply(c(yr - 2L, yr - 1L, yr), read_sivep))
s <- s[!is.na(n) & !is.na(e)][, u := week_idx(n)]
cat(sprintf("SIVEP %d-%d: %s cases with entry dates\n", yr - 2L, yr, format(nrow(s), big.mark = ",")))
# completeness by state from the previous epi year: share entered within x days of the case's week's Sunday
tr <- s[epi_year(n) == yr - 1L][, x := as.integer(e - idx_start(u))]
Fcdf <- tr[, .(cdf = list(ecdf(x))), by = uf]
F_at <- function(st, x) { f <- Fcdf[uf == st, cdf]; if (!length(f)) 1 else f[[1]](x) }
cat(sprintf("Previous year: share of a week's cases entered by its plan day (8 days after its Sunday): %.0f%%; after 4 weeks %.0f%%; after %d weeks %.1f%%\n",
            100 * mean(tr$x <= 7L + OFF), 100 * mean(tr$x <= 28L + OFF), K, 100 * mean(tr$x <= 7L * K + OFF)))

# ---- cases as known on each plan day ---------------------------------------------------------------------------
known <- vector("list", nT); tok <- vector("list", nT)
hist_final <- mg[, .(unique_id, u = t, final = cases)]
for (k in seq_len(nT)) {
  t <- TS[k]; pd <- plan_day(t); us <- (t - 52L):(t - 1L)
  late <- s[u %in% us & e > pd, .N, by = .(unique_id, u)]
  d <- CJ(unique_id = ids, u = us)
  d[hist_final, on = .(unique_id, u), final := i.final]
  d[late, on = .(unique_id, u), late := i.N][is.na(late), late := 0L]
  d[, `:=`(rep = fifelse(u >= t - K, pmax(final - late, 0), final), st = substr(unique_id, 1, 2))]
  d[, m52rep := mean(rep, na.rm = TRUE), by = unique_id]
  comp <- unique(d[u >= t - K, .(st, u)])[, F := mapply(F_at, st, as.integer(pd - idx_start(u)))]
  d[comp, on = .(st, u), F := i.F][is.na(F), F := 1]
  d[, w := fcoalesce(rep, 0) + 0.5 * fcoalesce(m52rep, 0)]
  d[, `:=`(obs = sum(rep, na.rm = TRUE), wsum = sum(w)), by = .(st, u)]
  d[, nc := rep + fifelse(F < 1 & wsum > 0, (obs + 0.5) * (1 - F) / F * w / wsum, 0)]
  known[[k]] <- d[, .(t = t, lag_rep = rep[u == t - 1L], lag_nc = nc[u == t - 1L], F_last = F[u == t - 1L],
                      m52_rep = mean(rep), m52_nc = mean(nc)), by = unique_id]
  tok[[k]] <- d[u >= t - K & (final > 0 | w > 0), .(unique_id, t = t, u, cases_rep = rep, cases_nc = round(nc, 4), m52rep = round(m52rep, 4))]
  L <- d[u == t - 1L]
  if (k %% 4 == 1) cat(sprintf("  plan %s (%s): last week %s of %s cases entered (%.0f%%), nowcast %s\n", format(pd), week_lab(t),
      format(sum(L$rep, na.rm = TRUE), big.mark = ","), format(sum(L$final, na.rm = TRUE), big.mark = ","),
      100 * sum(L$rep, na.rm = TRUE) / sum(L$final, na.rm = TRUE), format(round(sum(L$nc, na.rm = TRUE)), big.mark = ",")))
}
X <- rbindlist(known)[X, on = .(unique_id, t)]

# ---- yearly layers as known in year yr: maps up to yr - 1 ----------------------------------------------------
X[yearly[year == yr - 1L], on = .(unique_id), `:=`(fa_rt = i.forest_area_prop, pop_rt = i.population)]
X[, y1 := pmin(idx_year(t - 1L), yr - 1L)][, y0 := y1 - 1L]
X[yearly, on = .(unique_id, y1 = year), e1 := i.edge_prop][yearly, on = .(unique_id, y0 = year), e0 := i.edge_prop]
X[, ec_rt := e1 - e0]

# ---- deforestation: Alerta alerts published by the plan day ----------------------------------------------------
av <- fread(file.path(path.expand(cfg$history_pulls), "alerta_vintages_weekly.csv"), colClasses = list(character = "unique_id"))
av <- av[defo_type %in% c("primary", "secondary") & unique_id %in% ids]
wk_of <- function(lab) { y <- as.integer(substr(lab, 1, 4)); w <- as.integer(substr(lab, 7, 8)); week_idx(epi_year_start(y) + 7L * (w - 1L)) }
av[, `:=`(d = wk_of(det_week), kn = wk_of(known_from))]
defo_at <- function(t, uu) av[kn <= t & d >= uu - 104L & d <= uu - 1L,
  .(pri_last = sum(deforestation_m2[defo_type == "primary" & d == uu - 1L]),
    sec_last = sum(deforestation_m2[defo_type == "secondary" & d == uu - 1L]),
    pri_52 = sum(deforestation_m2[defo_type == "primary" & d >= uu - 52L]),
    pri_prev = sum(deforestation_m2[defo_type == "primary" & d < uu - 52L])), by = unique_id]
Dk <- rbindlist(lapply(TS, function(t) defo_at(t, t)[, t := t]))
X[Dk, on = .(unique_id, t), `:=`(pl = i.pri_last, sl = i.sec_last, p52 = i.pri_52, ppv = i.pri_prev)]
for (v in c("pl", "sl", "p52", "ppv")) set(X, which(is.na(X[[v]])), v, 0)

# ---- mining: Alerta illegal mining as known on the plan day ------------------------------------------------
mr <- gz(file.path(out_dir, sprintf("mining_realtime_%d.csv.gz", yr)), select = c("unique_id", "t", "u", "mine_alerta_w10"),
         colClasses = list(character = "unique_id"))[t == u]
X[mr, on = .(unique_id, t), ma_rt := i.mine_alerta_w10]

# ---- the change in log(mu) -------------------------------------------------------------------------------------
X[, `:=`(zfa = fifelse(is.na(fa_rt), x4, z("forest_area_prop", fa_rt)), zpop = fifelse(is.na(pop_rt), x5, z("population", pop_rt)),
         zec = fifelse(is.na(ec_rt), x6, z("edge_change_lag1", ec_rt)),
         zp = z("primary_prop_lag1", pl / 1e6 / BUF), zs = z("secondary_prop_lag1", sl / 1e6 / BUF),
         zdc = z("deforestation_change_52wk_period_primary", (p52 - ppv) / 1e6 / BUF),
         zma = fifelse(is.na(ma_rt), x11, z("mine_alerta_w10", ma_rt)))]
X[, `:=`(d_year = B[4] * (zfa - x4) + B[5] * (zpop - x5) + B[6] * (zec - x6),
         d_defo = B[7] * (zp - x7) + B[8] * (zs - x8) + B[9] * (zdc - x9) + B[10] * (zp * zfa - x10) + B[11] * (zma - x11))]
q0 <- function(v) sprintf("median %+.3f, 5-95%% %+.2f to %+.2f", median(v, na.rm = TRUE), quantile(v, .05, na.rm = TRUE), quantile(v, .95, na.rm = TRUE))
dcase <- function(lag, m52) with(X, B[1] * (log1p(lag) - x1) + B[2] * (log1p(m52) - x2) + B[3] * ((lag == 0) - x3))
dnb <- function(a, b) with(X, B[["z_nb10_log_lag1"]] * (fcoalesce(z("nb10_log_lag1", a), xn1) - xn1) +
                             B[["z_nb10_change"]] * (fcoalesce(z("nb10_change", b), xn2) - xn2))
X[, `:=`(dnb_nc = fcoalesce(dnb(nb1_nc, nb2_nc), 0), dnb_rep = fcoalesce(dnb(nb1_rep, nb2_rep), 0))]
cat("Neighbour terms, change in log(mu): as entered", q0(X$dnb_rep), "; with nowcast", q0(X$dnb_nc), "\n")
X[, `:=`(d_nc = dcase(lag_nc, m52_nc) + dnb_nc, d_rep = dcase(lag_rep, m52_rep) + dnb_rep)]   # own cases + neighbours
q <- function(v) sprintf("median %+.3f, 5-95%% %+.2f to %+.2f", median(v, na.rm = TRUE), quantile(v, .05, na.rm = TRUE), quantile(v, .95, na.rm = TRUE))
cat("Change in log(mu), by input:\n  yearly layers:", q(X$d_year), "\n  deforestation + mining:", q(X$d_defo),
    "\n  cases + nowcast:", q(X$d_nc), "\n  cases, no nowcast:", q(X$d_rep), "\n")

# ---- cases notified in each planning window (plan day of week t to the day before the next plan day) -------
nx <- read_sivep(yr + 1L, digit = FALSE)
w <- rbind(s[, .(unique_id, n)], if (!is.null(nx)) nx[, .(unique_id, n)])
w <- w[!is.na(n)][, t := week_idx(n - OFF)][t %in% TS & unique_id %in% ids]
Wc <- w[, .(window_cases = .N), by = .(unique_id, t)]
X[Wc, on = .(unique_id, t), window_cases := i.window_cases][is.na(window_cases), window_cases := 0L]
cat(sprintf("Window cases (%s to %s): %s; final cases of the year's weeks: %s\n", format(plan_day(min(TS))), format(plan_day(max(TS)) + 6L),
            format(sum(X$window_cases), big.mark = ","), format(sum(X$cases), big.mark = ",")))

# ---- outputs ---------------------------------------------------------------------------------------------------
X[ph, on = .(unique_id, t), eta_final := i.eta]
IR <- X[, .(unique_id, year = idx_year(t), week = idx_week(t), eta_final, x1, x2, x3, d_other = d_year + d_defo, d_nc, d_rep,
            lag_final, lag_rep, lag_nc, F_last, cases, window_cases, B1 = B[1], B2 = B[2], B3 = B[3],
            d_nb_nc = dnb_nc, d_nb_rep = dnb_rep, nb1_nc, nb2_nc, Bn1 = B[["z_nb10_log_lag1"]], Bn2 = B[["z_nb10_change"]],
            n1_mean = sc[var == "nb10_log_lag1", mean], n1_sd = sc[var == "nb10_log_lag1", sd],
            n2_mean = sc[var == "nb10_change", mean], n2_sd = sc[var == "nb10_change", sd])]
fo <- file.path(out_dir, sprintf("inla_realtime_%d_zinb2_nb.csv.gz", yr))
fwrite(IR, fo); cat("Wrote", fo, "\n")
quit(save = "no")        # the transformer's input files are the base script's (unchanged by the INLA fit)
fwrite(rbindlist(tok), file.path(out_dir, sprintf("transformer_cases_%d.csv.gz", yr)))
# transformer covariates of tokens u in yr, u <= t: yearly layers by u; deforestation as known on t's plan day
U <- CJ(unique_id = ids, u = TS)
U[yearly[year == yr - 1L], on = .(unique_id), `:=`(forest_area_prop = i.forest_area_prop, population = i.population)]
U[, y1 := pmin(idx_year(u - 1L), yr - 1L)][, y0 := y1 - 1L]
U[yearly, on = .(unique_id, y1 = year), e1 := i.edge_prop][yearly, on = .(unique_id, y0 = year), e0 := i.edge_prop]
U[, `:=`(edge_change_lag1 = e1 - e0, y1 = NULL, y0 = NULL, e1 = NULL, e0 = NULL)]
fwrite(U, file.path(out_dir, sprintf("transformer_layers_%d.csv.gz", yr)))
DT <- rbindlist(lapply(TS, function(t) rbindlist(lapply(TS[TS <= t], function(uu) {
  a <- defo_at(t, uu); if (!nrow(a)) return(NULL)
  a[, .(unique_id, t = t, u = uu, primary_prop_lag1 = pri_last / 1e6 / BUF, secondary_prop_lag1 = sec_last / 1e6 / BUF,
        deforestation_change_52wk_period_primary = (pri_52 - pri_prev) / 1e6 / BUF)] }))))
fwrite(DT, file.path(out_dir, sprintf("transformer_defo_%d.csv.gz", yr)))
Fst <- X[, .(entered = sum(lag_rep, na.rm = TRUE) / sum(lag_final, na.rm = TRUE)), by = .(uf = substr(unique_id, 1, 2))]
fwrite(Fst, file.path(out_dir, sprintf("entered_share_%d.csv", yr)))
cat(sprintf("Wrote to %s: inla_realtime, transformer_cases (%s rows), transformer_layers, transformer_defo (%s rows; locality-weeks\n  not listed have no alert known: zero), entered_share\n",
            out_dir, format(sum(sapply(tok, nrow)), big.mark = ","), format(nrow(DT), big.mark = ",")))

# completeness draws: each draw takes the delays of one random week of the previous year, per state and target week,
# so the share entered by the plan day varies as much as it did from week to week (NOWCAST_DRAWS, default 50)
nd <- as.integer(Sys.getenv("NOWCAST_DRAWS", "50")); set.seed(324)
tr[, wk := idx_week(u)]
Fw <- tr[uf %in% unique(substr(ids, 1, 2)), .(cdf = list(ecdf(x)), n = .N), by = .(uf, wk)][n >= 20]
FD <- rbindlist(lapply(TS, function(t) { pd <- plan_day(t); us <- (t - K):(t - 1L)
  rbindlist(lapply(unique(Fw$uf), function(st) { ws <- Fw[uf == st]
    pick <- sample(nrow(ws), nd, replace = TRUE)
    rbindlist(lapply(seq_len(nd), function(b) data.table(st = st, t = t, u = us, b = b,
                                                         F = ws$cdf[[pick[b]]](as.integer(pd - idx_start(us))))))
  })) }))
fwrite(FD, file.path(out_dir, sprintf("nowcast_completeness_draws_%d.csv.gz", yr)))
cat(sprintf("Wrote nowcast_completeness_draws_%d.csv.gz: %d draws (weeks with 20+ cases); share of last week entered by the plan day, 5-95%% across draws: %s\n",
    yr, nd, FD[u == t - 1L, sprintf("%.2f to %.2f", quantile(F, .05), quantile(F, .95))]))
