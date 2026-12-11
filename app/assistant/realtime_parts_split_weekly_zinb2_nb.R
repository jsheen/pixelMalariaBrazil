# Copy of app/assistant/realtime_parts_weekly_zinb2_nb.R (unchanged otherwise) that splits own cases into two bars: last period's cases
# (with the 'no cases last period' term) and the past year's mean. Writes the same output file, with parts
# cases_last and cases_early in place of cases.
# Weekly copy of app/assistant/realtime_parts_zinb2_nb.R: per-input real-time terms for Foco's risk-factor panel,
# INLA zinb2 + mining + 4-week neighbours, weekly.
#
#   FIT_DIR=results/page/inla_zinb2_nb10_4wk_weekly Rscript app/assistant/realtime_parts_split_weekly_zinb2_nb.R
#
# Runs app/neighbours/prepare_realtime_weekly_zinb2_nb.R's calculations unchanged (its text up to its outputs; the
# original is not modified and nothing it writes is touched) and saves each input's real-time term (coefficient x
# input as known on the week's plan day): cases, nearby, forest, pop, edge, defo, mining, as in the monthly version.
# Writes app/data/weekly/realtime_parts_mining.js (private: the case terms can be turned back into case counts),
# indexed like the weekly page: locality (page order) x 52 + week - 1.
# =================================================================
self <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
src <- file.path(dirname(self), "../neighbours/prepare_realtime_weekly_zinb2_nb.R")
L <- readLines(src, warn = FALSE)
stop_at <- grep("^# ---- cases notified in each planning window", L)
if (length(stop_at) != 1) stop("Can't find where ", src, " moves on to its outputs: has it changed?")
eval(parse(text = L[seq_len(stop_at - 1L)]))       # defines X, B, z, yr, ...

P <- X[, .(unique_id, week = idx_week(t),
           cases_last  = B[1] * log1p(lag_nc) + B[3] * (lag_nc == 0),   # last period's cases, incl. 'none last period'
           cases_early = B[2] * log1p(m52_nc),                          # mean over the past year
          
           nearby = fcoalesce(B[["z_nb10_log_lag1"]] * fcoalesce(z("nb10_log_lag1", nb1_nc), xn1) +
                              B[["z_nb10_change"]] * fcoalesce(z("nb10_change", nb2_nc), xn2), 0),
           forest = B[4] * zfa, pop = B[5] * zpop, edge = B[6] * zec,
           defo   = B[7] * zp + B[8] * zs + B[9] * zdc + B[10] * zp * zfa,
           mining = B[11] * zma)]
# check against the script's own changes: parts minus the hold-out terms = d_year + d_defo + d_nc
hold <- X[, B[1] * x1 + B[2] * x2 + B[3] * x3 + B[4] * x4 + B[5] * x5 + B[6] * x6 + B[7] * x7 + B[8] * x8 + B[9] * x9 +
            B[10] * x10 + B[11] * x11 + fcoalesce(B[["z_nb10_log_lag1"]] * xn1 + B[["z_nb10_change"]] * xn2, 0)]
gap <- P[, cases_last + cases_early + nearby + forest + pop + edge + defo + mining] - hold - X[, d_year + d_defo + d_nc]
cat(sprintf("Check: parts minus hold-out terms vs the script's total, max |difference| %.2g\n", max(abs(gap), na.rm = TRUE)))

# the page's locality order (app/data/app_data.js, from app_locality_codes.csv)
cmap <- fread(Sys.getenv("LOCALITY_CODES", path.expand("~/pixelMalariaBrazil_secrets/app_locality_codes.csv")),
              colClasses = list(character = "unique_id"))[order(index)]
li <- match(P$unique_id, cmap$unique_id) - 1L
ok <- !is.na(li) & P$week >= 1 & P$week <= 52
cat(sprintf("Rows on the page: %d of %d\n", sum(ok), nrow(P)))
NP <- nrow(cmap)
arr <- function(v) { a <- rep(NA_real_, NP * 52); a[li[ok] * 52L + P$week[ok]] <- round(v[ok], 3); a }
parts <- c("cases_last", "cases_early", "nearby", "forest", "pop", "edge", "defo", "mining")
out <- list(label = "INLA zinb2 + mining + neighbours, weekly (fit to 2023)", year = yr, created = format(Sys.time(), "%Y-%m-%d %H:%M"),
            parts = setNames(lapply(parts, function(p) arr(P[[p]])), parts))
dir.create(file.path(root, "app/data/weekly"), showWarnings = FALSE)
fo <- file.path(root, "app/data/weekly/realtime_parts_mining.js")
writeLines(paste0("window.REALTIME_PARTS = ", jsonlite::toJSON(out, auto_unbox = TRUE, na = "null", digits = NA), ";"), fo)
cat("Wrote", fo, sprintf("(%.1f MB)\n", file.size(fo) / 1e6))
