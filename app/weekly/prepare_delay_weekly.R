# =================================================================
# Weekly copy of app/prepare_delay_data.R: app/data/weekly/delays.js for the Delays tab of app/weekly.html.
# Same delays (DT_DIGIT - DT_NOTIF); the completeness measures are by epi week instead of month:
#   in_plan  share of a week's cases entered by its plan day (the Monday after it: 8 days after its Sunday)
#   in_4wk   ... within four weeks of the plan day (36 days after its Sunday)
#   by_week  in_plan for each epi week
#
#   Rscript app/weekly/prepare_delay_weekly.R [SIVEP file]
#
# Default: the most recent NOTIyy_SIVEP.csv.gz in ~/pixelMalariaBrazil_secrets/sivep (one year).
#
# Raw NOTIyy_SIVEP.csv files (';'-separated), e.g. from Zenodo record 20706957 (CC-BY 4.0).
# Cases as in pipeline/build_cases.R: positive exams, no cure-verification slides; state of infection.
# Delay = DT_DIGIT (entered) - DT_NOTIF (notified). Only summaries go to the page, no case rows.
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
files <- if (length(args)) Sys.glob(path.expand(args[1])) else tail(sort(Sys.glob(path.expand("~/pixelMalariaBrazil_secrets/sivep/NOTI*_SIVEP.csv.gz"))), 1)
if (!length(files)) stop("No SIVEP files found")
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))), "../.."))
source(file.path(root, "pipeline/weekly/epiweek.R"))

s <- rbindlist(lapply(files, function(f) {
  d <- fread(cmd = paste("gzip -dc", shQuote(f)), colClasses = "character", select = c("DT_NOTIF", "DT_DIGIT", "DT_ENVLO", "DT_SINTO", "DT_EXAME", "DT_TRATA", "SEM_NOTI", "MUN_INFE", "LOC_INFE", "MUN_NOTI", "RES_EXAM", "ID_LVC "))
  setnames(d, trimws(names(d)))
  d[RES_EXAM != "1" & trimws(ID_LVC) != "1" & MUN_INFE != "" & LOC_INFE != ""]
}))
s[, `:=`(n = as.IDate(DT_NOTIF, format = "%d/%m/%Y"), e = as.IDate(DT_DIGIT, format = "%d/%m/%Y"))]
# every date column, relative to the notification date (for the tab's legend of SIVEP dates)
date_cols <- list(
  list(col = "DT_SINTO", what = "Date of first symptoms", use = "When infection showed; often blank. Usable for timing, not for delay to the database."),
  list(col = "DT_NOTIF", what = "Notification date", use = "Sets the case's month in the model (reproduces the fitted counts)."),
  list(col = "DT_EXAME", what = "Exam date", use = "Clinic visit, almost always the notification day. Not a reporting delay."),
  list(col = "DT_TRATA", what = "Treatment start date", use = "Clinic visit, almost always the notification day. Not a reporting delay."),
  list(col = "DT_DIGIT", what = "Date the notification was entered in the system", use = "Used for the delay on this page."),
  list(col = "DT_ENVLO", what = "Date the batch was received in the national database", use = "Would be the best measure of national visibility, but the years look wrong in this release."),
  list(col = "SEM_NOTI", what = "Epidemiological week of notification (ww/yyyy)", use = "Same information as the notification date, by week."))
s[, n0 := as.IDate(DT_NOTIF, format = "%d/%m/%Y")]
dates <- lapply(date_cols, function(dc) {
  if (dc$col == "SEM_NOTI") return(c(dc, list(filled = round(mean(nzchar(s$SEM_NOTI)), 4), median = NA, same_day = NA, before = NA, years = NA)))
  v <- as.IDate(s[[dc$col]], format = "%d/%m/%Y"); d <- as.numeric(v - s$n0); ok <- !is.na(d)
  yrs <- if (any(!is.na(v))) range(year(v), na.rm = TRUE) else c(NA, NA)
  c(dc, list(filled = round(mean(!is.na(v)), 4), median = if (any(ok)) median(d[ok]) else NA,
             same_day = if (any(ok)) round(mean(d[ok] == 0), 4) else NA, before = if (any(ok)) round(mean(d[ok] < 0), 4) else NA,
             years = paste(unique(yrs), collapse = "–")))
})
s <- s[!is.na(n) & !is.na(e) & e >= n]
s[, `:=`(delay = as.integer(e - n), since_start = as.integer(e - idx_start(week_idx(n))))]   # days since the week's Sunday
st_names <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazonas", "14" = "Roraima", "15" = "Pará",
              "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão", "51" = "Mato Grosso")
st_abbr  <- c("11" = "RO", "12" = "AC", "13" = "AM", "14" = "RR", "15" = "PA", "16" = "AP", "17" = "TO", "21" = "MA", "51" = "MT")
s[, uf := substr(MUN_INFE, 1, 2)]; s <- s[uf %in% names(st_abbr)]

maxd <- 120L
summ <- function(d) {
  mun <- d[, .(cases = .N, in10 = mean(since_start <= 8)), by = MUN_NOTI][cases >= 200]
  list(cases = nrow(d),
       median = median(d$delay), p90 = quantile(d$delay, .9, names = FALSE),
       in_plan = round(mean(d$since_start <= 8), 4),         # week's cases in by its plan day (the Monday after)
       in_4wk = round(mean(d$since_start <= 36), 4),         # ... by four weeks after that
       mun_n = nrow(mun), mun_lo = if (nrow(mun)) round(min(mun$in10), 3) else NA,
       mun_hi = if (nrow(mun)) round(max(mun$in10), 3) else NA,
       cum = round(vapply(0:maxd, function(x) mean(d$delay <= x), numeric(1)), 4))
}
ord <- s[, .N, by = uf][order(-N), uf]
states <- lapply(ord, function(u) c(list(abbr = unname(st_abbr[u]), name = unname(st_names[u])), summ(s[uf == u])))
by_week <- s[, .(in_plan = round(mean(since_start <= 8), 4)), by = .(year = epi_year(n), week = epi_week(n))][order(year, week)]

out <- list(created = format(Sys.time(), "%Y-%m-%d %H:%M"), files = I(basename(files)), dates = dates,
            years = range(year(s$n)), max_day = maxd, all = summ(s), states = states, by_week = by_week, plan_day = 8L)
dir.create(file.path(root, "app/data/weekly"), showWarnings = FALSE)
f <- file.path(root, "app/data/weekly/delays.js")
writeLines(paste0("window.DELAYS = ", toJSON(out, auto_unbox = TRUE, na = "null", digits = NA), ";"), f)
cat("Wrote", f, sprintf("(%s cases, %d states, %d-%d)\n", format(nrow(s), big.mark = ","), length(states), out$years[1], out$years[2]))
