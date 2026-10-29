# =================================================================
# Per-state checks of the k-nearest-neighbour graph used in the
# locality INLA models
# =================================================================
library(spdep)
library(sf)
library(data.table)

# -----------------------------------------------------------------
# 1. Data (same exclusions as the model script)
# -----------------------------------------------------------------
merged <- fread('~/pixelMalariaBrazil_secrets/merged.csv')
merged[, unique_id := as.character(unique_id)]
merged <- merged[UF_IBGE != 23]                          # Ceará
setorder(merged, unique_id, year, month)

locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)
locs$unique_id <- as.character(locs$unique_id)

# coordinate screening (skipped if the drop list doesn't exist yet)
drop_file <- '~/pixelMalariaBrazil/data/dropped_localities_coords.csv'
if (file.exists(drop_file)) {
  drop_ids <- as.character(fread(drop_file)$unique_id)
  merged <- merged[!unique_id %in% drop_ids]
  locs   <- locs[!locs$unique_id %in% drop_ids, ]
  cat("Applied coordinate drop list:", length(drop_ids), "ids\n")
}

locs_m <- st_transform(locs[locs$unique_id %in% unique(merged$unique_id), ], 5880)

# keep only points with valid coordinates, one per id
xy <- st_coordinates(locs_m)
locs_m <- locs_m[!st_is_empty(locs_m) & complete.cases(xy), ]
locs_m <- locs_m[!duplicated(locs_m$unique_id), ]

# diagnostics
cat("Ids in merged without a valid point:",
    sum(!unique(merged$unique_id) %in% locs_m$unique_id), "\n")
print(merged[, .(localities = uniqueN(unique_id)), by = UF_IBGE][order(localities)])

# -----------------------------------------------------------------
# 2. Settings
# -----------------------------------------------------------------
uf_names <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazonas", "14" = "Roraima",
              "15" = "Pará", "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão",
              "51" = "Mato Grosso")

k_nn        <- 6
max_link_km <- 100   # flag any neighbour link longer than this
map_dir     <- '~/pixelMalariaBrazil/results/graph_checks/'
dir.create(map_dir, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------
# 3. Graph check for one set of localities
# -----------------------------------------------------------------
check_graph <- function(ids, label) {
  n_requested <- length(ids)
  ids <- intersect(ids, locs_m$unique_id)              # skip ids without a valid point
  
  k_use <- min(k_nn, length(ids) - 1)                  # small states: fewer neighbours
  if (k_use < 1) {
    return(data.table(state = label, localities = length(ids),
                      skipped = n_requested - length(ids), k_used = k_use,
                      note = "too few localities"))
  }
  
  pts    <- locs_m[match(ids, locs_m$unique_id), ]
  coords <- st_coordinates(pts)
  nb     <- suppressWarnings(make.sym.nb(knn2nb(knearneigh(coords, k = k_use))))
  dists  <- nbdists(nb, coords)
  d_km   <- unlist(dists) / 1000
  far_km <- sapply(dists, max) / 1000
  comp   <- n.comp.nb(nb)
  far_pts <- far_km > max_link_km
  
  # map of the links (red = locality with a link > max_link_km)
  png(file.path(map_dir, paste0("graph_", gsub(" ", "_", label), ".png")),
      width = 1600, height = 1600, res = 200)
  plot(st_geometry(pts), pch = 16, cex = 0.3, col = "grey40", main = label)
  plot(nb, coords, add = TRUE, col = "steelblue", lwd = 0.4)
  if (any(far_pts)) points(coords[far_pts, , drop = FALSE], col = "red", pch = 16, cex = 0.8)
  dev.off()
  
  ord <- order(-far_km)
  data.table(
    state        = label,
    localities   = length(ids),
    skipped      = n_requested - length(ids),           # ids with no valid point
    k_used       = k_use,
    min_nb       = min(card(nb)),
    median_nb    = median(card(nb)),
    max_nb       = max(card(nb)),
    symmetric    = is.symmetric.nb(nb),
    components   = comp$nc,
    largest_comp = max(table(comp$comp.id)),
    median_km    = round(median(d_km), 1),
    p90_km       = round(quantile(d_km, 0.90), 1),
    p99_km       = round(quantile(d_km, 0.99), 1),
    max_km       = round(max(d_km), 1),
    n_far_locs   = sum(far_pts),                        # localities with a link > max_link_km
    n_zero_dist  = sum(d_km == 0) / 2,                  # neighbour pairs at identical coordinates
    worst_ids    = paste(head(ids[ord][far_km[ord] > max_link_km], 5), collapse = ", "),
    note         = ""
  )
}

# -----------------------------------------------------------------
# 4. Run for each state and for All
# -----------------------------------------------------------------
states <- sort(unique(as.character(merged$UF_IBGE)))
states <- states[states %in% names(uf_names)]          # Legal Amazon states only

graph_checks <- rbindlist(c(
  lapply(states, function(s)
    check_graph(sort(unique(merged[as.character(UF_IBGE) == s, unique_id])), uf_names[[s]])),
  list(check_graph(sort(unique(merged[as.character(UF_IBGE) %in% states, unique_id])), "All"))
), fill = TRUE)

# -----------------------------------------------------------------
# 5. Flags and summary
# -----------------------------------------------------------------
graph_checks[, ok := !is.na(min_nb) & min_nb >= k_used & symmetric &
               n_far_locs == 0 & skipped == 0]

print(graph_checks[, .(state, localities, skipped, k_used, min_nb, median_nb, max_nb,
                       symmetric, components, largest_comp, median_km, p99_km, max_km,
                       n_far_locs, n_zero_dist, ok, note)])

cat("\nStates needing attention:\n")
print(graph_checks[ok == FALSE | is.na(ok), .(state, skipped, k_used, max_km, n_far_locs, worst_ids, note)])

fwrite(graph_checks, file.path(map_dir, "graph_checks_summary.csv"))

# -----------------------------------------------------------------
# 6. Localities at identical coordinates (possible duplicates)
# -----------------------------------------------------------------
xy_dt <- data.table(unique_id = locs_m$unique_id, round(st_coordinates(locs_m)))
dupes <- xy_dt[, n_same := .N, by = .(X, Y)][n_same > 1][order(X, Y)]
cat("\nLocalities sharing coordinates:", nrow(dupes), "in", uniqueN(dupes[, .(X, Y)]), "locations\n")
print(head(dupes, 20))

