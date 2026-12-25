# Area of every outlined locality among the 15,221 studied, next to its municipality's area (for Figure S12; same linking as app/prepare_coverage_data.R).
#   Rscript src/plots/paper/outline_areas.R      writes results/paper/outline_areas.csv (unique_id, outline_km2)
suppressMessages({library(sf); library(data.table)})
sf_use_s2(FALSE)
po <- st_make_valid(st_transform(st_read(path.expand("~/pixelMalariaBrazil_secrets/Localidade_29072025/Localidade_29072025.shp"), quiet = TRUE), 5880))
po <- po[!is.na(po$cod_sivep), ]
po$uid <- paste0(substr(po$geocodigo, 1, 6), "_", as.integer(po$cod_sivep))
g <- split(st_geometry(po), po$uid)
d <- data.table(unique_id = names(g), outline_km2 = vapply(g, function(s) as.numeric(st_area(st_union(s))) / 1e6, 0))
fwrite(d, "results/paper/outline_areas.csv"); cat(nrow(d), "linked localities\n")
