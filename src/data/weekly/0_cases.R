# =================================================================
# Weekly case counts per locality for the weekly history (2 km build), from the raw SIVEP-Malaria files.
#
#   Rscript src/data/weekly/0_cases.R
#
# The monthly locality_case.csv was aggregated from a processed case file (d_1.csv) by month; this counts the raw
# NOTIyy_SIVEP.csv files (sivep.file in pipeline/weekly/config.yml, e.g. Zenodo 20706957 for 2004-2024) by epi week,
# with the case definition of the real-time pipeline (positive exams, no cure-verification slides, week of
# DT_NOTIF, id MUN_INFE_LOC_INFE), which matched 98.9% of 2024 locality-months of locality_case.csv.
# The case-mix columns of the monthly file (imported, urban, garimpo, ...) are not rebuilt (left out of the models).
# Writes ~/pixelMalariaBrazil_secrets/twokm_weekly/locality_case_weekly.csv: unique_id, year, week, cases.
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(yaml) })
source("~/pixelMalariaBrazil/pipeline/weekly/epiweek.R")
cfg <- read_yaml(Sys.getenv("WEEKLY_PIPELINE_CONFIG", "~/pixelMalariaBrazil/pipeline/weekly/config.yml"))
sv <- cfg$sivep; cn <- sv$columns
yrs <- cfg$weekly$history_years
if (is.null(sv$file) || grepl("^FILL IN", sv$file)) stop("Set sivep.file in pipeline/weekly/config.yml first.")
files <- Sys.glob(path.expand(sv$file))
if (!length(files)) stop("No SIVEP files match ", sv$file)

parse_date <- function(x) {
  out <- as.IDate(x, format = "%Y-%m-%d"); i <- is.na(out); out[i] <- as.IDate(x[i], format = "%d/%m/%Y"); out
}
keep_cols <- vapply(sv$keep, `[[`, "", "column")
counts <- rbindlist(lapply(files, function(f) {
  need <- unique(c(cn$municipality, cn$locality, cn$occurrence_date, keep_cols))
  hdr <- names(fread(f, nrows = 0, encoding = "Latin-1"))          # some exports have "ID_LVC " (trailing space)
  d <- fread(f, colClasses = "character", encoding = "Latin-1", select = hdr[trimws(hdr) %in% need])
  setnames(d, trimws(names(d)))
  for (k in sv$keep) {
    v <- trimws(d[[k$column]])
    d <- d[if (!is.null(k$not)) !(v %in% as.character(k$not)) else v %in% as.character(k$values)]
  }
  d <- d[get(cn$municipality) != "" & get(cn$locality) != ""]
  d[, occ := parse_date(get(cn$occurrence_date))]
  d <- d[!is.na(occ)]
  d[, `:=`(unique_id = paste0(get(cn$municipality), "_", as.integer(get(cn$locality))), t = week_idx(occ))]
  out <- d[, .(cases = .N), by = .(unique_id, t)]
  cat(sprintf("%s: %s cases\n", basename(f), format(sum(out$cases), big.mark = ",")))
  rm(d); gc(verbose = FALSE); out
}))
# a case can sit in a neighbouring year's file (notified late): sum across files
counts <- counts[, .(cases = sum(cases)), by = .(unique_id, t)]
counts[, `:=`(year = idx_year(t), week = idx_week(t))]
counts <- counts[year >= yrs[1] & year <= yrs[2] & !grepl("_NA$", unique_id)]
setorder(counts, unique_id, t)
print(counts[, .(cases = sum(cases), localities = uniqueN(unique_id)), by = year])
# check against the monthly file where both exist: weekly counts regrouped by the month of DT_NOTIF are not
# recoverable here, so compare yearly totals per locality instead
lc <- "~/pixelMalariaBrazil_secrets/locality_case.csv"
if (file.exists(lc)) {
  m <- fread(lc)[, .(monthly = sum(cases)), by = .(unique_id = paste0(MUN_INFE, "_", LOC_INFE), year)]
  w <- counts[, .(weekly = sum(cases)), by = .(unique_id, year)]
  j <- merge(m, w, by = c("unique_id", "year"))
  cat("Locality-years matching the monthly file exactly (epi vs calendar year differ by a few days at the ends):",
      round(100 * j[, mean(monthly == weekly)], 1), "%\n")
}
dir <- "~/pixelMalariaBrazil_secrets/twokm_weekly"; dir.create(path.expand(dir), showWarnings = FALSE, recursive = TRUE)
fwrite(counts[, .(unique_id, year, week, cases)], file.path(dir, "locality_case_weekly.csv"))
cat("Wrote", file.path(dir, "locality_case_weekly.csv"), "\n")
