# =================================================================
# Monthly case counts per locality from SIVEP-Malaria notifications, with a nowcast
# for the recent months that are still filling in.
#
#   Rscript pipeline/build_cases.R 2025-01 [--asof 2025-02-05]
#
# Writes, for the months from (month - max_delay + 1) to month:
#   <out_dir>/<month>/cases.csv          unique_id, year, month, cases_reported, cases (nowcast mean),
#                                        completeness (expected share already entered)
#   <out_dir>/<month>/cases_draws.csv.gz unique_id, year, month, draw, cases  (localities with added cases only)
#
# Method (a simple first version; an INLA delay model, as in Bastos et al. 2019, is the upgrade):
#   1. Reporting delay = days from the first day of the case's month to the day it was entered.
#   2. Completeness F_s(x), by state: of cases in the last `training_months` complete months,
#      the share entered within x days. A month is complete once max_delay_months have passed.
#   3. For a month whose first day is x days before the snapshot, missing state cases
#      ~ NegBin(reported + 0.5, F_s(x)),
#      drawn `draws` times, and shared out to localities in proportion to reported cases plus
#      half their mean over the previous 12 months.
# The snapshot date is the latest entry date in the file unless --asof is given.
# Output holds case counts: it stays in out_dir (outside the repo).
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(yaml) })

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) || !grepl("^\\d{4}-\\d{2}$", args[1])) stop("Usage: Rscript pipeline/build_cases.R YYYY-MM [--asof YYYY-MM-DD]")
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
cfg  <- read_yaml(Sys.getenv("PIPELINE_CONFIG", file.path(here, "config.yml")))
fill_in <- function(x, name) { if (is.null(x) || grepl("^FILL IN", x)) stop("Set ", name, " in pipeline/config.yml first."); x }
sv <- cfg$sivep; cn <- sv$columns; nc <- sv$nowcast
set.seed(1)

ty <- as.integer(substr(args[1], 1, 4)); tm <- as.integer(substr(args[1], 6, 7)); tt <- ty * 12L + tm

# --- read and count ---------------------------------------------------------------
parse_date <- function(x) {                     # SIVEP exports use dd/mm/yyyy or yyyy-mm-dd
  x <- as.character(x); out <- as.IDate(x, format = "%Y-%m-%d")
  i <- is.na(out); out[i] <- as.IDate(x[i], format = "%d/%m/%Y"); out
}
files <- Sys.glob(path.expand(fill_in(sv$file, "sivep.file")))
if (!length(files)) stop("No SIVEP files match ", sv$file)
keep_cols <- vapply(sv$keep, `[[`, "", "column")
raw <- rbindlist(lapply(files, function(f) {
  d <- fread(f, colClasses = "character", encoding = "Latin-1")
  setnames(d, trimws(names(d)))                  # some exports have trailing spaces (e.g. "ID_LVC ")
  d <- d[, unique(c(cn$municipality, cn$locality, cn$occurrence_date, cn$entry_date, keep_cols)), with = FALSE]
  for (k in sv$keep) {
    v <- trimws(d[[k$column]])
    d <- d[if (!is.null(k$not)) !(v %in% as.character(k$not)) else v %in% as.character(k$values)]
  }
  d[get(cn$municipality) != "" & get(cn$locality) != ""]
}))
raw[, (cn$locality) := as.character(as.integer(get(cn$locality)))]   # "0354" -> "354", as in locality_case.csv
raw[, `:=`(occ = parse_date(get(cn$occurrence_date)), ent = parse_date(get(cn$entry_date)))]
raw <- raw[!is.na(occ) & !is.na(get(cn$municipality)) & !is.na(get(cn$locality))]
raw[is.na(ent) | ent < occ, ent := occ]
asof <- if ("--asof" %in% args) as.IDate(args[which(args == "--asof") + 1]) else max(raw$ent)
raw <- raw[ent <= asof]                          # what was known at the snapshot
snap <- year(asof) * 12L + month(asof)
raw[, `:=`(unique_id = paste0(get(cn$municipality), "_", get(cn$locality)),
           state = substr(get(cn$municipality), 1, 2),
           t = year(occ) * 12L + month(occ), dd = as.integer(ent - (occ - mday(occ) + 1L)))]
cat(sprintf("SIVEP: %s cases, snapshot %s (%s)\n", format(nrow(raw), big.mark = ","), format(asof), args[1]))
if (tt >= snap) stop("The snapshot (", format(asof), ") is not after ", args[1], " has ended: wait for the month to close.")

# --- completeness by state and delay ---------------------------------------------
D <- nc$max_delay_months
Dd <- round(D * 30.44)
train <- raw[t <= snap - D & t > snap - D - nc$training_months & dd <= Dd]
completeness_at <- function(s, x) { v <- train[state == s, dd]; if (!length(v) || x >= Dd) 1 else mean(v <= x) }
cat("Share of cases entered within d months of the month's start, by state:\n")
print(train[, setNames(lapply(1:D, function(k) round(mean(dd <= round(k * 30.44)), 2)), paste0(1:D, "m")), by = state])

# --- counts and nowcast -----------------------------------------------------------
months <- (tt - D + 1L):tt
cnt <- raw[t %in% (min(months) - 12L):tt, .(cases_reported = .N), by = .(unique_id, state, t)]
hist12 <- function(m) cnt[t %in% (m - 12L):(m - 1L), .(m12 = sum(cases_reported) / 12), by = .(unique_id, state)]
out <- list(); draws <- list()
for (m in months) {
  x <- as.integer(asof - as.IDate(sprintf("%d-%02d-01", (m - 1L) %/% 12L, (m - 1L) %% 12L + 1L)))   # days so far
  cur <- merge(cnt[t == m, .(unique_id, state, cases_reported)], hist12(m), by = c("unique_id", "state"), all = TRUE)
  cur[is.na(cases_reported), cases_reported := 0L][is.na(m12), m12 := 0]
  cur[, completeness := vapply(state, completeness_at, numeric(1), x = x)]
  cur[, cases := as.numeric(cases_reported)]
  for (s in unique(cur[completeness < 1, state])) {
    k <- cur$state == s; obs <- sum(cur$cases_reported[k]); Fv <- cur$completeness[which(k)[1]]
    w <- cur$cases_reported[k] + 0.5 * cur$m12[k]; if (!sum(w)) next
    miss <- rnbinom(nc$draws, size = obs + 0.5, prob = Fv)
    add <- vapply(miss, function(n) as.numeric(rmultinom(1, n, w)), numeric(sum(k)))   # localities x draws
    cur$cases[k] <- cur$cases_reported[k] + rowMeans(add)
    nz <- which(rowSums(add) > 0)
    if (length(nz)) draws[[length(draws) + 1]] <- data.table(
      unique_id = rep(cur$unique_id[k][nz], nc$draws), t = m, draw = rep(seq_len(nc$draws), each = length(nz)),
      cases = as.integer(rep(cur$cases_reported[k][nz], nc$draws) + as.vector(add[nz, , drop = FALSE])))
  }
  out[[length(out) + 1]] <- cur[, .(unique_id, t = m, cases_reported, cases = round(cases, 3), completeness = round(completeness, 3))]
}
out <- rbindlist(out)[, `:=`(year = (t - 1L) %/% 12L, month = (t - 1L) %% 12L + 1L)]
dir <- file.path(path.expand(cfg$out_dir), args[1]); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
fwrite(out[, .(unique_id, year, month, cases_reported, cases, completeness)], file.path(dir, "cases.csv"))
if (length(draws)) {
  dr <- rbindlist(draws)[, `:=`(year = (t - 1L) %/% 12L, month = (t - 1L) %% 12L + 1L)]
  fwrite(dr[, .(unique_id, year, month, draw, cases)], file.path(dir, "cases_draws.csv.gz"))
}
print(out[, .(reported = sum(cases_reported), nowcast = round(sum(cases)), completeness = round(sum(cases_reported) / sum(cases), 2)),
          by = .(year, month)])
cat("Wrote", file.path(dir, "cases.csv"), "\n")
