# =================================================================
# Where does the neighbour-smoothed rule help, and where does it hurt?
# For each test year and budget, both rules are recomputed locality by locality:
#   two-way:   score = w2 * rank(own last month) + (1 - w2) * rank(model)       (alpha = 0)
#   neighbour: score = w  * rank(own + alpha * neighbours) + (1 - w) * rank(model)
# using the best settings per budget from rolling_nb_summary_2km.csv (mean over test years).
# Per locality: cases caught by each rule (visited in that month), and the difference.
# The budget is fixed, so gains in some localities are paid for by losses in others:
# the summaries show where the trade-off goes.
#
# Groups: state, transmission tier (top 25% by cases in the 3 years before),
#         isolation (mean distance to its neighbours), and neighbourhood activity
#         (share of months in which its neighbours had any case last month).
# Reads All_visited.csv.gz (cases, last month's cases, prediction) and transmission_tiers.csv
# per test year, the locality shapefile, and rolling_nb_summary_2km.csv.
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)
library(sf)
suppressPackageStartupMessages({ library(spdep); library(Matrix) })

res_root   <- '~/pixelMalariaBrazil/results/'
test_years <- 2020:2024
plot_dir   <- file.path(res_root, "rolling_2km")
budgets    <- c(0.05, 0.2, 0.3)    # budgets to compare (5% = maps; 20-30% = where neighbours helped)
map_budget <- 0.2                 # budget shown on the map of gains
nb_k       <- 6                   # must match NB_K in predict_holdout.R
shp_file   <- '~/pixelMalariaBrazil/shapefile/locs_sf'
set.seed(324)

hold_dir <- function(y) file.path(res_root, paste0("locality_models_2km_train", y - 1), paste0("holdout_", y))

# best settings per budget (mean over test years)
nbsum <- fread(file.path(plot_dir, "rolling_nb_summary_2km.csv"))
pick  <- function(b, two_way) {
  x <- nbsum[abs(budget - b) < 1e-9 & (if (two_way) nb_alpha == 0 else nb_alpha > 0)][which.max(mean_pct)]
  list(alpha = x$nb_alpha, w = x$blend_weight)
}
settings <- rbindlist(lapply(budgets, function(b) {
  t2 <- pick(b, TRUE); nb <- pick(b, FALSE)
  data.table(budget = b, w2 = t2$w, alpha = nb$alpha, w = nb$w)
}))
cat("Settings compared:\n"); print(settings)

# coordinates (metres) for the neighbour graph and distances; lon/lat for the map
shp_m <- st_transform(st_read(path.expand(shp_file), quiet = TRUE), 5880)
shp_m$unique_id <- as.character(shp_m$unique_id)
ll <- st_coordinates(suppressWarnings(st_transform(shp_m, 4326)))
locs <- data.table(unique_id = shp_m$unique_id, lon = ll[, 1], lat = ll[, 2])

state_abbrev <- c("Rondônia" = "RO", "Acre" = "AC", "Amazônas" = "AM", "Roraima" = "RR", "Pará" = "PA",
                  "Amapá" = "AP", "Tocantins" = "TO", "Maranhão" = "MA", "Mato Grosso" = "MT")

per_loc <- list()
for (y in test_years) {
  vf <- file.path(hold_dir(y), "All_visited.csv.gz")
  if (!file.exists(vf)) { message("No All_visited.csv.gz for ", y, " (skipped)"); next }
  d <- fread(vf, colClasses = list(character = "unique_id"))
  d <- unique(d[, .(unique_id, year, month, cases, cases_lag1, expected)])
  
  # neighbour graph (same as predict_holdout.R) and each locality's mean distance to its neighbours
  ids <- sort(unique(d$unique_id))
  if (anyNA(match(ids, shp_m$unique_id))) stop("Some localities are not in the shapefile")
  xy  <- st_coordinates(shp_m[match(ids, shp_m$unique_id), ])
  nbl <- make.sym.nb(knn2nb(knearneigh(xy, k = nb_k)))
  dist_km <- vapply(seq_along(nbl), function(i)
    mean(sqrt((xy[nbl[[i]], 1] - xy[i, 1])^2 + (xy[nbl[[i]], 2] - xy[i, 2])^2)) / 1000, numeric(1))
  W <- sparseMatrix(i = rep(seq_along(nbl), lengths(nbl)), j = unlist(nbl), x = 1, dims = c(length(ids), length(ids)))
  d[, pos := match(unique_id, ids)]
  d[, own0 := fifelse(is.na(cases_lag1), 0, as.numeric(cases_lag1))]
  d[, nb_lag := { v <- numeric(length(ids)); v[pos] <- own0; as.numeric(W %*% v)[pos] }, by = .(year, month)]
  d[, lag_score := fifelse(is.na(cases_lag1), -1, as.numeric(cases_lag1))]
  d[, n_month := .N, by = .(year, month)]
  d[, pr_model := frank(expected, ties.method = "average") / .N, by = .(year, month)]
  d[, pr_own   := frank(lag_score, ties.method = "average") / .N, by = .(year, month)]
  
  for (i in seq_len(nrow(settings))) {
    st <- settings[i]
    d[, pr_sm := frank(lag_score + st$alpha * nb_lag, ties.method = "average") / .N, by = .(year, month)]
    d[, v_two := frank(-(st$w2 * pr_own + (1 - st$w2) * pr_model), ties.method = "random") <= ceiling(st$budget * .N),
      by = .(year, month)]
    d[, v_nb  := frank(-(st$w  * pr_sm  + (1 - st$w)  * pr_model), ties.method = "random") <= ceiling(st$budget * .N),
      by = .(year, month)]
    s <- d[, .(caught_two = sum(cases[v_two]), caught_nb = sum(cases[v_nb]),
               visits_two = sum(v_two), visits_nb = sum(v_nb),
               wasted_two = sum(v_two & cases == 0), wasted_nb = sum(v_nb & cases == 0),
               cases = sum(cases), nb_active = mean(nb_lag > 0)), by = .(unique_id, pos)]
    s[, `:=`(test_year = y, budget = st$budget, nb_dist_km = dist_km[pos])]
    per_loc[[length(per_loc) + 1]] <- s[, !"pos"]
  }
  
  # attach state and transmission tier for this test year
  tf <- file.path(hold_dir(y), "transmission_tiers.csv")
  if (file.exists(tf)) {
    tiers <- fread(tf, colClasses = list(character = "unique_id"))[, .(unique_id, state_name, tier)]
    for (j in which(vapply(per_loc, function(z) z$test_year[1] == y, logical(1))))
      per_loc[[j]] <- merge(per_loc[[j]], tiers, by = "unique_id", all.x = TRUE)
  }
}
pl <- rbindlist(per_loc, fill = TRUE)
pl[, diff := caught_nb - caught_two]
fwrite(pl, file.path(plot_dir, "rolling_nb_by_locality_2km.csv"))

# -----------------------------------------------------------------
# Groups
# -----------------------------------------------------------------
pl[, state := state_abbrev[state_name]]
iso_cut <- quantile(unique(pl[, .(unique_id, nb_dist_km)])$nb_dist_km, c(0, .25, .5, .75, 1))
pl[, isolation := cut(nb_dist_km, iso_cut, include.lowest = TRUE,
                      labels = sprintf("%s (%.0f-%.0f km)", c("Q1 closest", "Q2", "Q3", "Q4 most isolated"),
                                       head(iso_cut, -1), tail(iso_cut, -1)))]
pl[, activity := cut(nb_active, c(-Inf, 0, 0.25, 0.5, 1),
                     labels = c("Neighbours never had cases", "Neighbours active <25% of months",
                                "25-50% of months", ">50% of months"))]
pl[, budget_lab := factor(paste0(budget * 100, "%"), levels = paste0(budgets * 100, "%"))]

summ <- function(by) {
  g <- pl[, .(caught_two = sum(caught_two), caught_nb = sum(caught_nb), cases = sum(cases),
              wasted_two = sum(wasted_two), wasted_nb = sum(wasted_nb)), by = c("budget_lab", "test_year", by)]
  g[, .(diff_per_year = mean(caught_nb - caught_two),
        diff_min = min(caught_nb - caught_two), diff_max = max(caught_nb - caught_two),
        pct_of_group_cases = 100 * mean((caught_nb - caught_two) / pmax(cases, 1)),
        wasted_diff_per_year = mean(wasted_nb - wasted_two),
        cases_per_year = mean(cases)), by = c("budget_lab", by)]
}
by_state <- summ("state"); by_tier <- summ("tier"); by_iso <- summ("isolation"); by_act <- summ("activity")
tot <- pl[, .(diff = sum(diff)), by = .(budget_lab, test_year)][, .(net_diff_per_year = mean(diff)), by = budget_lab]
cat("\nNet extra cases caught per year by the neighbour rule (all localities):\n"); print(tot)
for (nm in c("tier", "state", "isolation", "activity")) {
  cat("\nBy", nm, ":\n")
  print(get(paste0("by_", c(tier = "tier", state = "state", isolation = "iso", activity = "act")[nm]))[
    order(budget_lab), c("budget_lab", nm, "diff_per_year", "diff_min", "diff_max", "wasted_diff_per_year"), with = FALSE])
}
fwrite(rbindlist(list(by_state[, group := "state"][, level := state][, !"state"],
                      by_tier[, group := "tier"][, level := tier][, !"tier"],
                      by_iso[, group := "isolation"][, level := as.character(isolation)][, !"isolation"],
                      by_act[, group := "activity"][, level := as.character(activity)][, !"activity"]), use.names = TRUE),
       file.path(plot_dir, "rolling_nb_by_group_2km.csv"))

# -----------------------------------------------------------------
# Plots
# -----------------------------------------------------------------
bar <- function(dt, xvar, title) {
  ggplot(dt, aes(x = .data[[xvar]], y = diff_per_year, fill = diff_per_year > 0)) +
    geom_hline(yintercept = 0, colour = "grey40") +
    geom_col(width = 0.7) +
    geom_errorbar(aes(ymin = diff_min, ymax = diff_max), width = 0.25, colour = "grey30") +
    facet_wrap(~ budget_lab, nrow = 1, scales = "free_y") +
    scale_fill_manual(values = c(`TRUE` = "#1b9e77", `FALSE` = "#d95f02"), guide = "none") +
    scale_y_continuous(labels = scales::comma) +
    labs(title = title, x = NULL, y = "Extra cases caught per year\n(neighbour - two-way)") +
    theme_minimal(base_size = 11) + theme(panel.grid.minor = element_blank(),
                                          axis.text.x = element_text(angle = 30, hjust = 1))
}
p_tier  <- bar(by_tier[!is.na(tier)], "tier", "By transmission tier")
p_state <- bar(by_state[!is.na(state)], "state", "By state")
p_iso   <- bar(by_iso, "isolation", "By isolation (mean distance to its neighbours)")
p_act   <- bar(by_act, "activity", "By neighbourhood activity (share of months neighbours had cases last month)")

page1 <- (p_tier | p_state) / (p_iso | p_act) + plot_annotation(
  title = paste0("Where the neighbour-smoothed rule gains or loses cases vs the two-way blend (", min(test_years), "-", max(test_years), ")"),
  subtitle = paste("Bars = mean over test years; whiskers = lowest to highest year. Green = neighbour rule catches more.",
                   "The budget is fixed, so gains in one group are paid for by losses in another.",
                   "\nSettings per budget:", paste(sprintf("%s%%: two-way w=%.1f vs alpha=%g, w=%.1f",
                                                           settings$budget * 100, settings$w2, settings$alpha, settings$w),
                                                   collapse = "; ")))

# map: mean difference per locality at map_budget
mp <- merge(pl[abs(budget - map_budget) < 1e-9, .(diff = mean(diff)), by = unique_id], locs, by = "unique_id")
lim <- quantile(abs(mp$diff[mp$diff != 0]), 0.98, na.rm = TRUE)
p_map <- ggplot() +
  geom_point(data = mp[diff == 0], aes(lon, lat), colour = "grey88", size = 0.3) +
  geom_point(data = mp[diff != 0][order(abs(diff))], aes(lon, lat, colour = diff), size = 0.8) +
  scale_colour_gradient2(low = "#d95f02", mid = "grey85", high = "#1b9e77", midpoint = 0,
                         limits = c(-lim, lim), oob = scales::squish,
                         trans = scales::pseudo_log_trans(sigma = 1), name = "Extra cases caught\nper year") +
  coord_sf(crs = 4326, default_crs = 4326, expand = FALSE) +
  labs(title = paste0("Per locality: extra cases caught per year by the neighbour rule at ", map_budget * 100, "% (mean over test years)"),
       subtitle = "Green = neighbour rule catches more; orange = fewer; grey = no difference") +
  theme_void(base_size = 11) + theme(legend.position = "bottom", legend.key.width = unit(1.4, "cm"))

pdf(file.path(plot_dir, "rolling_nb_heterogeneity_2km.pdf"), width = 18, height = 11)
print(page1); print(p_map)
invisible(dev.off())
cat("Saved to", plot_dir, "\n")