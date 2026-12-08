# =================================================================
# Weekly case counts per locality from SIVEP-Malaria notifications, with a nowcast for the recent weeks
# that are still filling in (weekly copy of pipeline/build_cases.R).
#
#   Rscript pipeline/weekly/build_cases.R 2025-W07 [--asof 2025-02-17]
#
# Writes, for the weeks from (week - max_delay_weeks + 1) to week:
#   <out_dir>/<week>/cases.csv          unique_id, year, week, cases_reported, cases (nowcast mean), completeness
#   <out_dir>/<week>/cases_draws.csv.gz unique_id, year, week, draw, cases  (localities with added cases only)
#
# Method as in the monthly version, by epi week (Sunday to Saturday, from DT_NOTIF):
#   1. Reporting delay = days from the Sunday of the case's week to the day it was entered (DT_DIGIT).
#   2. Completeness F_s(x), by state: of cases in the last `training_weeks` complete weeks, the share entered
#      within x days. A week is complete once max_delay_weeks have passed.
#   3. For a week whose Sunday is x days before the snapshot, missing state cases ~ NegBin(reported + 0.5, F_s(x)),
#      drawn `draws` times and shared out to localities in proportion to reported cases plus half their mean
#      over the previous 52 weeks.
# The snapshot date is the latest entry date in the file unless --asof is given.
# Output holds case counts: it stays in out_dir (outside the repo).
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(yaml) })
source(file.path(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))), "epiweek.R"))

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) || !grepl("^\\d{4}-W\\d{2}$", args[1])) stop("Usage: Rscript pipeline/weekly/build_cases.R YYYY-Www [--asof YYYY-MM-DD]")
cfg <- weekly_config()
fill_in <- function(x, name) { if (is.null(x) || grepl("^FILL IN", x)) stop("Set ", name, " in pipeline/weekly/config.yml first."); x }
sv <- cfg$sivep; cn <- sv$columns; nc <- sv$nowcast
set.seed(1)
tt <- parse_week(args[1])

# --- read and count ---------------------------------------------------------------
parse_date <- function(x) {                     # SIVEP exports use dd/mm/yyyy or yyyy-mm-dd
  x <- as.character(x); out <- as.IDate(x, format = "%Y-%m-%d")
  i <- is.na(out); out[i] <- as.IDate(x[i], format = "%d/%m/%Y"); out
}
files <- Sys.glob(path.expand(fill_in(sv$file, "sivep.file")))
if (!length(files)) stop("No SIVEP files match ", sv$file)
keep_cols <- vapply(sv$keep, `[[`, "", "column")
raw <- rbindlist(lapply(files, function(f) {
  need <- unique(c(cn$municipality, cn$locality, cn$occurrence_date, cn$entry_date, keep_cols))
  hdr <- names(fread(f, nrows = 0, encoding = "Latin-1"))          # some exports have "ID_LVC " (trailing space)
  d <- fread(f, colClasses = "character", encoding = "Latin-1", select = hdr[trimws(hdr) %in% need])
  setnames(d, trimws(names(d)))
  for (k in sv$keep) {
    v <- trimws(d[[k$column]])
    d <- d[if (!is.null(k$not)) !(v %in% as.character(k$not)) else v %in% as.character(k$values)]
  }
  d[get(cn$municipality) != "" & get(cn$locality) != ""]
}))
raw[, (cn$locality) := as.character(as.integer(get(cn$locality)))]
raw[, `:=`(occ = parse_date(get(cn$occurrence_date)), ent = parse_date(get(cn$entry_date)))]
raw <- raw[!is.na(occ) & !is.na(get(cn$municipality)) & !is.na(get(cn$locality))]
raw[is.na(ent) | ent < occ, ent := occ]
asof <- if ("--asof" %in% args) as.IDate(args[which(args == "--asof") + 1]) else max(raw$ent)
raw <- raw[ent <= asof]
snap <- week_idx(asof)
raw[, `:=`(unique_id = paste0(get(cn$municipality), "_", get(cn$locality)),
           state = substr(get(cn$municipality), 1, 2), t = week_idx(occ))]
raw[, dd := as.integer(ent - idx_start(t))]
cat(sprintf("SIVEP: %s cases, snapshot %s (%s)\n", format(nrow(raw), big.mark = ","), format(asof), args[1]))
if (tt >= snap) stop("The snapshot (", format(asof), ") is not after ", args[1], " has ended: wait for the week to close.")

# --- completeness by state and delay ---------------------------------------------
D <- nc$max_delay_weeks; Dd <- 7L * D
train <- raw[t <= snap - D & t > snap - D - nc$training_weeks & dd <= Dd]
completeness_at <- function(s, x) { v <- train[state == s, dd]; if (!length(v) || x >= Dd) 1 else mean(v <= x) }
cat("Share of cases entered within k weeks of the week's Sunday, by state:\n")
show <- c(1, 2, 4, 8, D)
print(train[, setNames(lapply(show, function(k) round(mean(dd <= 7L * k), 2)), paste0(show, "w")), by = state])

# --- counts and nowcast -----------------------------------------------------------
weeks <- (tt - D + 1L):tt
cnt <- raw[t %in% (min(weeks) - 52L):tt, .(cases_reported = .N), by = .(unique_id, state, t)]
hist52 <- function(m) cnt[t %in% (m - 52L):(m - 1L), .(m52 = sum(cases_reported) / 52), by = .(unique_id, state)]
out <- list(); draws <- list()
for (m in weeks) {
  x <- as.integer(asof - idx_start(m))                          # days since the week's Sunday
  cur <- merge(cnt[t == m, .(unique_id, state, cases_reported)], hist52(m), by = c("unique_id", "state"), all = TRUE)
  cur[is.na(cases_reported), cases_reported := 0L][is.na(m52), m52 := 0]
  cmp <- data.table(state = unique(cur$state))[, completeness := vapply(state, completeness_at, numeric(1), x = x)]
  cur[cmp, on = "state", completeness := i.completeness]
  cur[, cases := as.numeric(cases_reported)]
  for (s in unique(cur[completeness < 1, state])) {
    k <- cur$state == s; obs <- sum(cur$cases_reported[k]); Fv <- cur$completeness[which(k)[1]]
    w <- cur$cases_reported[k] + 0.5 * cur$m52[k]; if (!sum(w)) next
    miss <- rnbinom(nc$draws, size = obs + 0.5, prob = Fv)
    add <- vapply(miss, function(n) as.numeric(rmultinom(1, n, w)), numeric(sum(k)))
    cur$cases[k] <- cur$cases_reported[k] + rowMeans(add)
    nz <- which(rowSums(add) > 0)
    if (length(nz)) draws[[length(draws) + 1]] <- data.table(
      unique_id = rep(cur$unique_id[k][nz], nc$draws), t = m, draw = rep(seq_len(nc$draws), each = length(nz)),
      cases = as.integer(rep(cur$cases_reported[k][nz], nc$draws) + as.vector(add[nz, , drop = FALSE])))
  }
  out[[length(out) + 1]] <- cur[, .(unique_id, t = m, cases_reported, cases = round(cases, 3), completeness = round(completeness, 3))]
}
out <- rbindlist(out)[, `:=`(year = idx_year(t), week = idx_week(t))]
dir <- file.path(path.expand(cfg$out_dir), args[1]); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
fwrite(out[, .(unique_id, year, week, cases_reported, cases, completeness)], file.path(dir, "cases.csv"))
if (length(draws)) {
  dr <- rbindlist(draws)[, `:=`(year = idx_year(t), week = idx_week(t))]
  fwrite(dr[, .(unique_id, year, week, draw, cases)], file.path(dir, "cases_draws.csv.gz"))
}
print(out[, .(reported = sum(cases_reported), nowcast = round(sum(cases)), completeness = round(sum(cases_reported) / sum(cases), 2)),
          by = .(year, week)])
cat("Wrote", file.path(dir, "cases.csv"), "\n")
