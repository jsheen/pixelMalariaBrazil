# Builds app/data/compare.js for the page's Compare tab:
#   realtime   dl/bootstrap_compare.py --realtime: inputs as known on the 10th, scored on planning-window cases
#   hindsight  dl/bootstrap_compare.py: final inputs, scored on calendar-month cases
#   nowcast    dl/nowcast_draws.py: how much the nowcast's uncertainty moves each model's plan (if present)
#   Rscript app/prepare_compare_data.R [results/dl]
# Runs with mining (bootstrap_*_mining.csv, nowcast_draws_*_mining.csv) go to app/data/compare_mining.js.
# Summary numbers only (no locality counts).
suppressPackageStartupMessages({ library(data.table); library(jsonlite) })
here <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), ".."))
args <- commandArgs(TRUE)
dir <- if (length(args)) args[1] else file.path(here, "results/dl")

mode_data <- function(f) {
  b <- fread(f)
  meta <- setNames(b[metric == "meta", estimate], b[metric == "meta", rule])
  ord <- function(m) b[metric == m][order(estimate), rule]
  pick <- function(m) { x <- b[metric == m]; lapply(split(x, by = "rule", keep.by = FALSE), function(r)
    list(budget = r$budget, est = r$estimate, lo = r$lo95, hi = r$hi95,
         above0 = if ("share_reps_above_0" %in% names(r)) r$share_reps_above_0 else NULL)) }
  list(reps = meta[["resamples"]], municipalities = meta[["municipalities"]], source = basename(f),
       rules = ord("rule_order"), pairs = ord("pair_order"),
       share = pick("share"), share_diff = pick("share_diff"),
       fit = lapply(split(b[metric %in% c("nll", "nll_diff", "pred_over_obs")], by = c("metric", "rule"), keep.by = FALSE),
                    function(r) list(est = r$estimate, lo = r$lo95, hi = r$hi95)))
}
fs <- Sys.glob(file.path(dir, "bootstrap_[0-9][0-9][0-9][0-9].csv"))
if (!length(fs)) stop("No bootstrap results in ", dir, ": run dl/bootstrap_compare.py first")
year <- max(as.integer(sub(".*_(\\d{4})\\.csv$", "\\1", fs)))

# runs without mining -> compare.js (window.COMPARE); with mining (files ending _mining) -> compare_mining.js
for (sfx in c("", "_mining")) {
  fh <- file.path(dir, sprintf("bootstrap_%d%s.csv", year, sfx))
  if (!file.exists(fh)) { if (nzchar(sfx)) next else stop("Missing ", fh) }
  modes <- list()
  fr <- file.path(dir, sprintf("bootstrap_realtime_%d%s.csv", year, sfx))
  if (file.exists(fr)) modes$realtime <- mode_data(fr)
  modes$hindsight <- mode_data(fh)
  fn <- file.path(dir, sprintf("nowcast_draws_%d%s.csv", year, sfx))
  nowcast <- if (file.exists(fn)) { n <- fread(fn)
    list(draws = n$draws[1], source = basename(fn),
         models = lapply(split(n, by = "model", keep.by = FALSE), function(r) as.list(r[, !"draws"]))) } else NULL
  run <- jsonlite::fromJSON(file.path(dir, paste0("train", year - 1L, sfx), "run.json"))
  out <- list(year = year, created = format(Sys.time(), "%Y-%m-%d %H:%M"), best_epoch = run$best_epoch,
              mining = nzchar(sfx), modes = modes, nowcast = nowcast)
  dst <- file.path(here, sprintf("app/data/compare%s.js", sfx))
  writeLines(paste0("window.COMPARE", toupper(sfx), " = ", toJSON(out, auto_unbox = TRUE, na = "null", digits = NA, null = "null"), ";"), dst)
  cat("Wrote", dst, "with", paste(names(modes), collapse = " and "), if (!is.null(nowcast)) "+ nowcast draws", "\n")
}
