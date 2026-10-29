
library(data.table)
library(sf)
library(spdep)

merged <- fread('~/pixelMalariaBrazil_secrets/merged.csv')
merged[, unique_id := as.character(unique_id)]
setorder(merged, unique_id, year, month)

locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf", quiet = TRUE)
locs$unique_id <- as.character(locs$unique_id)
locs_m <- st_transform(locs[locs$unique_id %in% unique(merged$unique_id), ], 5880)

# Coordinate issues ------------------------------------------------------------
# =================================================================
# Check locality coordinates against their municipality
# Classifies each locality outside its own municipality as:
#   keep           - within 10 km or in a bordering municipality
#   flip latitude  - latitude sign error (correctable)
#   drop           - other coordinate errors
# Requires: merged (data.table) and locs (sf) already loaded
# =================================================================
library(data.table)
library(sf)
library(geobr)

# -----------------------------------------------------------------
# 1. Municipality boundaries and locality points (same projection)
# -----------------------------------------------------------------
all_muni <- st_read("~/secVegDefo/data/muni_mun_exp/muni_mun_exp.shp") |> st_transform(5880)
muni$mun6 <- substr(as.character(muni$code_mn), 1, 6)

locs_m <- st_transform(locs, 5880)
locs_m$unique_id <- as.character(locs_m$unique_id)
locs_m <- locs_m[locs_m$unique_id %in% unique(merged$unique_id), ]

# -----------------------------------------------------------------
# 2. Localities outside the municipality in their id
# -----------------------------------------------------------------
chk <- locs_m
chk$mun6 <- sub("_.*", "", chk$unique_id)
chk <- st_join(chk, muni[, c("mun6")], join = st_within, suffix = c("", "_actual"))

bad_loc <- chk[is.na(chk$mun6_actual) | chk$mun6 != chk$mun6_actual, ]
cat("Localities outside their municipality:", nrow(bad_loc), "\n")

own <- muni[match(bad_loc$mun6, muni$mun6), ]
bad_loc$dist_km <- as.numeric(st_distance(bad_loc, own, by_element = TRUE)) / 1000
print(summary(bad_loc$dist_km))

# -----------------------------------------------------------------
# 3. Latitude sign flips: does flipping latitude put the point in its own municipality?
# -----------------------------------------------------------------
xy <- st_coordinates(st_transform(bad_loc, 4326))
flipped <- st_as_sf(data.frame(unique_id = bad_loc$unique_id, mun6 = bad_loc$mun6,
                               lon = xy[, 1], lat = -xy[, 2]),
                    coords = c("lon", "lat"), crs = 4326) |> st_transform(5880)
flipped <- st_join(flipped, muni[, "mun6"], join = st_within, suffix = c("", "_actual"))
bad_loc$fixable <- bad_loc$unique_id %in%
  flipped$unique_id[!is.na(flipped$mun6_actual) & flipped$mun6 == flipped$mun6_actual]

# -----------------------------------------------------------------
# 4. Adjacency: is the point in a municipality bordering its own?
#    (takes a minute: compares all municipalities)
# -----------------------------------------------------------------
touch  <- st_touches(muni)
nbr_of <- setNames(lapply(touch, function(j) muni$mun6[j]), muni$mun6)
bad_loc$adjacent <- mapply(function(own_m, actual) !is.na(actual) && actual %in% nbr_of[[own_m]],
                           bad_loc$mun6, bad_loc$mun6_actual)

# -----------------------------------------------------------------
# 5. Classify
# -----------------------------------------------------------------
bad_loc$action <- fifelse(bad_loc$dist_km <= 10 | bad_loc$adjacent, "keep",
                          fifelse(bad_loc$fixable, "flip latitude", "drop"))
print(table(bad_loc$action))

# -----------------------------------------------------------------
# 6. By state: localities and cases affected
# -----------------------------------------------------------------
uf_names <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazonas", "14" = "Roraima",
              "15" = "Pará", "16" = "Amapá", "17" = "Tocantins", "21" = "Maranhão",
              "51" = "Mato Grosso")

bl <- data.table(unique_id = bad_loc$unique_id, uf = substr(bad_loc$mun6, 1, 2),
                 action = bad_loc$action)
bl <- merge(bl, merged[, .(cases = sum(cases)), by = unique_id], by = "unique_id", all.x = TRUE)
tot <- merged[, .(n_loc = uniqueN(unique_id), total_cases = sum(cases)),
              by = .(uf = substr(unique_id, 1, 2))]
by_state <- merge(bl[, .(localities = .N, cases = sum(cases, na.rm = TRUE)), by = .(uf, action)],
                  tot, by = "uf")
by_state[, `:=`(state     = uf_names[uf],
                pct_loc   = round(100 * localities / n_loc, 1),
                pct_cases = round(100 * cases / total_cases, 2))]
setorder(by_state, -pct_cases)
print(by_state[action != "keep", .(state, action, localities, pct_loc, cases, pct_cases)])

# -----------------------------------------------------------------
# 7. Data conserved if "flip latitude" and "drop" are removed
# -----------------------------------------------------------------
drop_ids <- bad_loc$unique_id[bad_loc$action %in% c("flip latitude", "drop")]
cat("Localities to drop:", length(drop_ids), "\n")

kept <- merged[!unique_id %in% drop_ids]
print(data.table(
  measure   = c("localities", "rows (locality-months)", "cases"),
  total     = c(uniqueN(merged$unique_id), nrow(merged), merged[, sum(cases)]),
  conserved = c(uniqueN(kept$unique_id),  nrow(kept),   kept[, sum(cases)])
)[, pct_conserved := round(100 * conserved / total, 2)][])

# -----------------------------------------------------------------
# 8. Apply (uncomment once you're happy with the numbers)
# -----------------------------------------------------------------
merged <- merged[!unique_id %in% drop_ids]
locs   <- locs[!as.character(locs$unique_id) %in% drop_ids, ]
fwrite(data.table(unique_id = drop_ids), '~/pixelMalariaBrazil_secrets/dropped_localities_coords.csv')



