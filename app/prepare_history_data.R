# =================================================================
# Builds app/data/history.js for the targeting app: the localities with at least one
# case in a window of years (default 2019-2023), from the 2 km merged data.
#
#   Rscript app/prepare_history_data.R [FROM TO]
#
# Holds locality codes only (no counts, no SIVEP ids), but stays local with the rest of app/data.
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(jsonlite) })

args <- as.integer(commandArgs(trailingOnly = TRUE))
from <- if (length(args) >= 2) args[1] else 2019L
to   <- if (length(args) >= 2) args[2] else 2023L
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))), ".."))

d <- fread("~/pixelMalariaBrazil_secrets/twokm/merged.csv", select = c("year", "unique_id", "cases"))
d <- d[year >= from & year <= to, .(tot = sum(cases, na.rm = TRUE)), by = unique_id]
any_ids <- sort(as.character(d[tot > 0, unique_id]))
# the page lists localities by code (prepare_app_data.R); ids not on the page are dropped
cmap <- fread(Sys.getenv("LOCALITY_CODES", path.expand("~/pixelMalariaBrazil_secrets/app_locality_codes.csv")),
              colClasses = list(character = "unique_id"))
any_codes <- sort(cmap[unique_id %in% any_ids, code])
cat(sprintf("%d-%d: %d of %d localities with >= 1 case (%.1f%%)\n",
            from, to, length(any_ids), nrow(d), 100 * length(any_ids) / nrow(d)))

f <- file.path(root, "app/data/history.js")
writeLines(paste0("window.HISTORY = ", toJSON(list(from = from, to = to, n = nrow(d), ids = any_codes),
                                              auto_unbox = TRUE), ";"), f)
cat("Wrote", f, sprintf("(%.0f KB)\n", file.size(f) / 1e3))
