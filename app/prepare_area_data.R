# Builds app/data/areas.js: each municipality's area (km2), so the page can compare the area a team searches
# (the 2 km circle around each targeted locality, pi * 2^2 = 12.6 km2) with the area of its municipality.
#   Rscript app/prepare_area_data.R
# Public boundaries only (IBGE); no counts.
suppressPackageStartupMessages({ library(sf); library(jsonlite) })
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))), ".."))
mu <- readRDS(file.path(root, "shapefile/legal_amazon_municipalities.rds"))
mu <- st_transform(st_make_valid(mu), 4326)
sf_use_s2(TRUE)
a <- as.numeric(st_area(mu)) / 1e6                                   # geodesic area, km2
code6 <- as.integer(floor(as.numeric(mu$code_muni) / 10))            # the data use the first 6 digits
out <- list(buffer_km = 2, circle_km2 = round(pi * 2^2, 3), mun = as.list(setNames(round(a, 1), code6)))
f <- file.path(root, "app/data/areas.js")
writeLines(paste0("window.AREAS = ", toJSON(out, auto_unbox = TRUE, digits = NA), ";"), f)
cat(sprintf("Wrote %s: %d municipalities, median %.0f km2 (range %.0f to %.0f)\n", f, length(a), median(a), min(a), max(a)))
