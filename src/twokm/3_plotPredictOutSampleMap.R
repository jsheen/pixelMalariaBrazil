# =================================================================
# Maps of the rolling out-of-sample results, one page per test year:
#   A. mean monthly prediction error at each locality (predicted - observed)
#   B. localities with at least 1 observed case in the year (coloured by cases)
#   C. cases missed by the best combination (purple line) at a 5% monthly budget:
#      cases in locality-months that were NOT visited, summed over the year
#   D. wasted visits by the same rule: months visited with 0 cases, summed over the year
#
# Needs predict_holdout.R (current version) rerun for each test year, which writes
#   holdout_<Y>/All_visited.csv.gz   (which localities each rule visited each month)
# and the rolling script's rolling_best_combination_by_budget_2km.csv
# (the purple line: one best rule at 5%, used for every test year).
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)
library(geobr)
library(sf)

res_root   <- '~/pixelMalariaBrazil/results/'
test_years <- 2020:2024
plot_dir   <- file.path(res_root, "rolling_2km")
budget_map <- 0.05       # must be one of MAP_BUDGETS used in predict_holdout.R
err_type   <- "signed"   # "signed" = mean(pred - obs); "abs" = mean(|pred - obs|)

# ---- INPUT: locality shapefile (points or polygons) ----------------
shp_file <- '~/pixelMalariaBrazil/shapefile/locs_sf'   # same shapefile as locality_models.R
shp_id   <- "unique_id"  # column in the shapefile that matches unique_id
# --------------------------------------------------------------------

hold_dir <- function(y) file.path(res_root, paste0("locality_models_2km_train", y - 1), paste0("holdout_", y))

# best combination at 5% (same rule as the purple line in the rolling figure)
best_tab  <- fread(file.path(plot_dir, "rolling_best_combination_by_budget_2km.csv"))
best_rule <- best_tab[abs(budget_pct - 100 * budget_map) < 1e-9, best_rule]
if (length(best_rule) != 1) stop("No best rule found for budget ", budget_map)
best_col  <- if (best_rule == "split budget") "split" else sub("blend w=", "w", best_rule, fixed = TRUE)
cat("Best combination at", 100 * budget_map, "%:", best_rule, "(column", best_col, ")\n")

# locality coordinates from the shapefile (polygon -> point inside it)
shp <- st_read(path.expand(shp_file), quiet = TRUE)
if (is.na(st_crs(shp))) stop("The shapefile has no coordinate reference system")
shp <- st_transform(shp, 4326)
if (!all(st_geometry_type(shp) %in% c("POINT", "MULTIPOINT"))) shp <- suppressWarnings(st_point_on_surface(shp))
xy   <- st_coordinates(shp)
locs <- data.table(unique_id = as.character(shp[[shp_id]]), lon = xy[, 1], lat = xy[, 2])
locs <- unique(locs, by = "unique_id")

# optional state outlines (legal Amazon) if geobr can download them
library(geobr); library(sf)
states <- read_state(year = 2020)
states <- st_transform(states[states$code_state %in% c(11:17, 21, 51), ], 4326)
# states <- NULL
# if (requireNamespace("geobr", quietly = TRUE)) {
#   states <- tryCatch(geobr::read_state(year = 2020, showProgress = FALSE), error = function(e) NULL)
#   if (!is.null(states)) states <- st_transform(states[states$code_state %in% c(11:17, 21, 51), ], 4326)
# }
add_states <- function(p) {
  if (is.null(states)) return(p + coord_sf(crs = 4326, default_crs = 4326, expand = FALSE))
  p + geom_sf(data = states, fill = NA, colour = "grey60", linewidth = 0.25, inherit.aes = FALSE) +
    coord_sf(expand = FALSE)
}
map_theme <- theme_void(base_size = 11) +
  theme(legend.position = "bottom", legend.key.width = unit(1.2, "cm"),
        plot.title = element_text(face = "bold"), plot.subtitle = element_text(size = 9))

pdf(file.path(plot_dir, "rolling_maps_2km.pdf"), width = 18, height = 15)
all_sum <- list()
for (y in test_years) {
  vf <- file.path(hold_dir(y), "All_visited.csv.gz")
  if (!file.exists(vf)) { message("No All_visited.csv.gz for ", y, ": rerun the current predict_holdout.R (skipped)"); next }
  d <- fread(vf, colClasses = list(character = "unique_id"))
  d <- d[abs(budget - budget_map) < 1e-9]
  if (!best_col %in% names(d)) stop("Column ", best_col, " not in ", vf)
  d[, visited := get(best_col) == 1L]
  
  # check against the hold-out totals (should match exactly)
  cap <- fread(file.path(hold_dir(y), "All_capture_monthly.csv"))
  ref <- if (best_col == "split") cap[rule == "Split budget: half last month, half model"] else
    cap[abs(blend_weight - as.numeric(sub("w", "", best_col))) < 1e-9]
  ref <- ref[abs(budget - budget_map) < 1e-9, cases_prevented]
  cat(sprintf("%d: cases prevented %s (hold-out file: %s)\n", y,
              format(d[visited == TRUE, sum(cases)], big.mark = ","), format(ref, big.mark = ",")))
  
  # per-locality summary for the year
  s <- d[, .(err      = if (err_type == "abs") mean(abs(expected - cases)) else mean(expected - cases),
             mae      = mean(abs(expected - cases)),
             observed = sum(cases),
             predicted = sum(expected),
             missed   = sum(cases[!visited]),
             visits   = sum(visited),
             wasted   = sum(visited & cases == 0)), by = unique_id]
  n_nocoord <- s[!unique_id %in% locs$unique_id, .N]
  if (n_nocoord) message(y, ": ", n_nocoord, " localities not found in the shapefile (not mapped)")
  s <- merge(s, locs, by = "unique_id")
  s[, test_year := y]
  all_sum[[as.character(y)]] <- s
  
  # A. prediction error
  lim <- quantile(abs(s$err), 0.99, na.rm = TRUE)
  pA <- add_states(ggplot(s[order(abs(err))], aes(lon, lat, colour = err)) + geom_point(size = 0.5)) +
    { if (err_type == "abs")
      scale_colour_viridis_c(option = "magma", direction = -1, limits = c(0, lim), oob = scales::squish,
                             trans = scales::pseudo_log_trans(sigma = 0.1), name = "Mean |pred - obs|\nper month")
      else
        scale_colour_gradient2(low = "#2166ac", mid = "grey90", high = "#b2182b", midpoint = 0,
                               limits = c(-lim, lim), oob = scales::squish,
                               trans = scales::pseudo_log_trans(sigma = 0.1),
                               name = "Mean (pred - obs)\nper month") } +
    labs(title = "A. Prediction error per month",
         subtitle = paste0("Red = over-predicted, blue = under-predicted; colour capped at the 99th percentile.\n",
                           "Mean |error| = ", round(mean(s$mae), 2), " cases per locality-month")) +
    map_theme
  
  # B. localities with at least one case in the year
  n_pos <- s[observed > 0, .N]
  pB <- add_states(ggplot() +
                     geom_point(data = s[observed == 0], aes(lon, lat), colour = "grey88", size = 0.3) +
                     geom_point(data = s[observed > 0][order(observed)], aes(lon, lat, colour = observed), size = 0.7)) +
    scale_colour_viridis_c(option = "mako", direction = -1, end = 0.9, trans = "log10", labels = scales::comma,
                           name = "Observed cases
in the year") +
    labs(title = "B. Localities with at least 1 case in the year",
         subtitle = paste0(format(n_pos, big.mark = ","), " of ", format(nrow(s), big.mark = ","),
                           " localities (", round(100 * n_pos / nrow(s), 1), "%) had at least 1 case; ",
                           format(sum(s$observed), big.mark = ","), " cases in total.\nLight grey = no cases")) +
    map_theme
  
  # C. cases missed
  tot_cases <- sum(s$observed); tot_miss <- sum(s$missed)
  n_all_caught <- s[observed > 0 & missed == 0, .N]
  pC <- add_states(ggplot() +
                     geom_point(data = s[observed == 0], aes(lon, lat), colour = "grey88", size = 0.3) +
                     geom_point(data = s[observed > 0 & missed == 0], aes(lon, lat), colour = "#3182bd", size = 0.6) +
                     geom_point(data = s[missed > 0][order(missed)], aes(lon, lat, colour = missed), size = 0.7)) +
    scale_colour_viridis_c(option = "inferno", direction = -1, trans = "log10", labels = scales::comma,
                           name = "Cases missed\nin the year") +
    labs(title = paste0("C. Cases missed: ", best_rule, ", ", 100 * budget_map, "% visited per month"),
         subtitle = paste0(format(tot_miss, big.mark = ","), " of ", format(tot_cases, big.mark = ","),
                           " cases missed (", round(100 * tot_miss / tot_cases, 1), "%). Blue = had cases, all caught (",
                           format(n_all_caught, big.mark = ","), " localities).\nLight grey = no cases")) +
    map_theme
  
  # D. wasted visits
  tot_vis <- sum(s$visits); tot_w <- sum(s$wasted)
  n_unvisited_pos <- s[visits == 0 & observed > 0, .N]
  pD <- add_states(ggplot() +
                     geom_point(data = s[visits == 0 & observed == 0], aes(lon, lat), colour = "grey88", size = 0.3) +
                     geom_point(data = s[visits == 0 & observed > 0], aes(lon, lat), colour = "grey45", size = 0.4) +
                     geom_point(data = s[visits > 0][order(wasted)], aes(lon, lat, colour = wasted), size = 0.7)) +
    scale_colour_viridis_c(option = "viridis", direction = -1, limits = c(0, 12), breaks = c(0, 3, 6, 9, 12),
                           name = "Wasted visits\n(months visited\nwith 0 cases)") +
    labs(title = paste0("D. Wasted visits: ", best_rule, ", ", 100 * budget_map, "% visited per month"),
         subtitle = paste0(format(tot_w, big.mark = ","), " of ", format(tot_vis, big.mark = ","),
                           " visits wasted (", round(100 * tot_w / tot_vis, 1), "%). Dark grey = never visited but had cases (",
                           format(n_unvisited_pos, big.mark = ","), ").\nLight grey = never visited, no cases")) +
    map_theme
  
  print(((pA | pB) / (pC | pD)) + plot_annotation(
    title = paste0("Test year ", y, " (model fit on years up to ", y - 1, "), 2 km buffers"),
    subtitle = "Assumes a visit prevents every case in that locality that month (upper bound)."))
}
invisible(dev.off())

if (length(all_sum)) fwrite(rbindlist(all_sum)[order(test_year, unique_id)],
                            file.path(plot_dir, "rolling_locality_map_summary_2km.csv"))
cat("Saved to", plot_dir, "\n")

