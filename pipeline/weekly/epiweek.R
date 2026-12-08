# Epi-week helpers for the R scripts of the weekly build (pipeline/weekly/, src/data/weekly/).
# Brazilian epidemiological weeks: Sunday to Saturday; week 1 of epi year Y holds 4 January.
# Global week index t = weeks since Sunday 2 January 2000. Labels YYYY-Www.
suppressPackageStartupMessages(library(data.table))
WEEK_REF <- as.IDate("2000-01-02")
epi_year_start <- function(y) { j4 <- as.IDate(sprintf("%d-01-04", y)); j4 - (wday(j4) - 1L) }
epi_year <- function(d) { y <- year(d); y + (d >= epi_year_start(y + 1L)) - (d < epi_year_start(y)) }
epi_week <- function(d) as.integer(d - epi_year_start(epi_year(d))) %/% 7L + 1L
week_idx <- function(d) as.integer(d - WEEK_REF) %/% 7L                 # date -> global week index
idx_start <- function(t) WEEK_REF + 7L * as.integer(t)                  # global week index -> its Sunday
idx_year <- function(t) epi_year(idx_start(t))
idx_week <- function(t) epi_week(idx_start(t))
week_lab <- function(t) sprintf("%04d-W%02d", idx_year(t), idx_week(t))
parse_week <- function(s) {
  if (!grepl("^\\d{4}-W\\d{2}$", s)) stop("Week must look like 2025-W07, got ", s)
  y <- as.integer(substr(s, 1, 4)); w <- as.integer(substr(s, 7, 8))
  t <- week_idx(epi_year_start(y)) + w - 1L
  if (w < 1 || idx_year(t) != y) stop(s, " is not a week of epi year ", y)
  t
}
weekly_config <- function() {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
  f <- Sys.getenv("WEEKLY_PIPELINE_CONFIG", file.path(here, "config.yml"))
  if (!file.exists(f)) f <- path.expand("~/pixelMalariaBrazil/pipeline/weekly/config.yml")
  yaml::read_yaml(f)
}
