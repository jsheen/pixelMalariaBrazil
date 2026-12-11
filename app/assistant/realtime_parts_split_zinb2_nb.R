# Copy of app/assistant/realtime_parts_zinb2_nb.R (unchanged otherwise) that splits own cases into two bars: last period's cases
# (with the 'no cases last period' term) and the past year's mean. Writes the same output file, with parts
# cases_last and cases_early in place of cases.
# Per-input real-time terms for Foco's risk-factor panel (INLA zinb2 + mining + neighbours, monthly).
#
#   FIT_DIR=results/page/inla_zinb2_nb10_monthly Rscript app/assistant/realtime_parts_split_zinb2_nb.R
#
# app/neighbours/prepare_realtime_zinb2_nb.R works out, for each locality-month, how each input as known on the
# 10th (cases as entered + nowcast, cases nearby, last year's maps, published alerts) changes log(mu), but saves only
# the sum (dnc). This script runs that script's calculations unchanged (its text up to where it starts writing
# files; the original is not modified and nothing it writes is touched) and saves each input's real-time term,
# coefficient x real-time input, so the panel can show them as separate bars:
#   cases     own cases: last month + 12-month mean + zero last month, as entered by the 10th + nowcast
#   nearby    cases in nearby localities, as entered + nowcast
#   forest    forest area (previous year's map)
#   pop       population (previous year's map)
#   edge      forest edge change (latest change known)
#   defo      deforestation: primary/secondary last month, 12-month change, primary x forest (alerts published by then)
#   mining    illegal-mining alerts published by then (fits with mining)
# Writes app/data/realtime_parts_mining.js (private: the case terms can be turned back into case counts).
# =================================================================
self <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
src <- file.path(dirname(self), "../neighbours/prepare_realtime_zinb2_nb.R")
L <- readLines(src, warn = FALSE)
stop_at <- grep("^idx <- \\(match\\(X\\$unique_id", L)
if (length(stop_at) != 1) stop("Can't find where ", src, " starts writing: has it changed?")
eval(parse(text = L[seq_len(stop_at - 1L)]))       # defines X, B, z, terms, NBT, ids, N, T0, MINING, ...
if (!MINING) stop("FIT_DIR is not a fit with mining")

xv <- function(term) X[[paste0("x", match(term, terms))]]
mz <- if (MINING) fifelse(is.na(X$ma), xv("z_mine_alerta_w10"), z("mine_alerta_w10", X$ma)) else 0
P <- X[, .(unique_id, t,
           cases_last  = B[1] * log1p(lag_nc) + B[3] * (lag_nc == 0),   # last period's cases, incl. 'none last period'
           cases_early = B[2] * log1p(m12_nc),                          # mean over the past year
          
           nearby = B[[NBT[1]]] * fcoalesce(z("nb10_log_lag1", nb1_nc), xv(NBT[1])) +
                    B[[NBT[2]]] * fcoalesce(z("nb10_change", nb2_nc), xv(NBT[2])),
           forest = B[4] * zfa, pop = B[5] * zpop, edge = B[6] * zec,
           defo   = B[7] * zp + B[8] * zs + B[9] * zdc + B[10] * zp * zfa,
           mining = B[11] * mz)]
# check: the parts' change from the hold-out terms adds up to the saved total (dnc)
hold <- X[, B[1] * x1 + B[2] * x2 + B[3] * x3 + B[4] * x4 + B[5] * x5 + B[6] * x6 + B[7] * x7 + B[8] * x8 + B[9] * x9 +
            B[10] * x10 + B[11] * xv("z_mine_alerta_w10") + B[[NBT[1]]] * xv(NBT[1]) + B[[NBT[2]]] * xv(NBT[2])]
gap <- P[, cases_last + cases_early + nearby + forest + pop + edge + defo + mining] - hold - X$dnc
cat(sprintf("Check: parts minus hold-out terms vs dnc, max |difference| %.2g\n", max(abs(gap), na.rm = TRUE)))

idx <- (match(P$unique_id, ids) - 1L) * 12L + (P$t - T0 - 1L)
arr <- function(v) { a <- rep(NA_real_, N * 12); a[idx + 1L] <- round(v, 3); a }
parts <- c("cases_last", "cases_early", "nearby", "forest", "pop", "edge", "defo", "mining")
out <- list(label = "INLA zinb2 + mining + neighbours (fit to 2023)", year = yr, created = format(Sys.time(), "%Y-%m-%d %H:%M"),
            parts = setNames(lapply(parts, function(p) arr(P[[p]])), parts))
fo <- file.path(root, "app/data/realtime_parts_mining.js")
writeLines(paste0("window.REALTIME_PARTS = ", toJSON(out, auto_unbox = TRUE, na = "null", digits = NA), ";"), fo)
cat("Wrote", fo, sprintf("(%.1f MB)\n", file.size(fo) / 1e6))
