# =================================================================
# Checks that a buffer-specific merged.csv really uses that buffer's
# data (e.g. 2 km), by comparing it with the raw exports and with the
# 7 km merged.csv. Run locally after building merged.csv.
#
# Checks
#   1. every *_prop column lies between 0 and 1
#   2. raw exports stay within the circle's area
#   3. merged values match the raw exports exactly (edge, forest)
#   4. against 7 km: never larger, smaller on average, correlation < 1
# =================================================================
library(data.table)

# --- settings ------------------------------------------------------
buffer_km   <- 2
merged_new  <- "~/pixelMalariaBrazil_secrets/twokm/merged.csv"
merged_7km  <- "~/pixelMalariaBrazil_secrets/merged.csv"
raw_dir     <- "~/pixelMalariaBrazil/data/predict_twokm/"   # folder holding predict_edge/, predict_forest/, ...
tol         <- 0.01                                         # 1% tolerance for buffer-polygon approximation

circle_ha <- pi * buffer_km^2 * 100
results   <- list()
record    <- function(check, pass, detail) {
  results[[length(results) + 1]] <<- data.table(check = check, result = if (pass) "PASS" else "FAIL", detail = detail)
  cat(sprintf("[%s] %s: %s\n", if (pass) "PASS" else "FAIL", check, detail))
}
read_raw <- function(sub) {
  files <- list.files(file.path(raw_dir, sub), pattern = "\\.csv$", full.names = TRUE)
  if (!length(files)) return(NULL)
  dt <- rbindlist(lapply(files, fread), fill = TRUE)
  dt[, unique_id := as.character(unique_id)]
  dt
}

cat("Reading merged files...\n")
m_new <- fread(merged_new); m_new[, unique_id := as.character(unique_id)]
m_7   <- fread(merged_7km); m_7[,   unique_id := as.character(unique_id)]

# -----------------------------------------------------------------
# 1. Proportions between 0 and 1
# -----------------------------------------------------------------
cat("\n--- 1. Proportions ---\n")
prop_cols <- grep("_prop$", names(m_new), value = TRUE)
for (v in prop_cols) {
  r <- range(m_new[[v]], na.rm = TRUE)
  record(paste("range", v), r[1] >= -tol && r[2] <= 1 + tol,
         sprintf("min %.3f, max %.3f", r[1], r[2]))
}

# -----------------------------------------------------------------
# 2. Raw exports within the circle's area
# -----------------------------------------------------------------
cat("\n--- 2. Raw exports vs circle area (", round(circle_ha, 1), "ha ) ---\n")
raw_edge   <- read_raw("predict_edge")
raw_forest <- read_raw("predict_forest")
if (!is.null(raw_edge)) {
  mx <- max(raw_edge$edge_ha, na.rm = TRUE)
  record("raw edge within circle", mx <= circle_ha * (1 + tol), sprintf("max %.1f ha", mx))
} else record("raw edge files found", FALSE, paste("none in", file.path(raw_dir, "predict_edge")))
if (!is.null(raw_forest)) {
  mx <- max(raw_forest$forest_area_ha, na.rm = TRUE)
  record("raw forest within circle", mx <= circle_ha * (1 + tol), sprintf("max %.1f ha", mx))
} else record("raw forest files found", FALSE, paste("none in", file.path(raw_dir, "predict_forest")))
if (!is.null(raw_edge) && !is.null(raw_forest)) {
  ef <- merge(raw_edge, raw_forest, by = c("unique_id", "year"))
  n_bad <- ef[edge_ha > forest_area_ha * (1 + tol), .N]
  record("raw edge <= raw forest", n_bad == 0, sprintf("%d of %d rows have edge > forest", n_bad, nrow(ef)))
}

# -----------------------------------------------------------------
# 3. Merged values match the raw exports
# -----------------------------------------------------------------
cat("\n--- 3. Merged vs raw exports ---\n")
match_raw <- function(raw, raw_col, merged_col, label) {
  if (is.null(raw) || !merged_col %in% names(m_new)) {
    record(paste(label, "matches raw"), FALSE, paste("missing raw files or column", merged_col)); return()
  }
  chk <- merge(unique(m_new[, .(unique_id, year, merged = get(merged_col))]),
               raw[, .(unique_id, year, raw = get(raw_col) / 100)],        # ha -> km2
               by = c("unique_id", "year"))
  pct <- 100 * mean(abs(chk$merged - chk$raw) < 1e-6, na.rm = TRUE)
  record(paste(label, "matches raw"), pct > 99.9, sprintf("%.1f%% of %d locality-years identical", pct, nrow(chk)))
}
match_raw(raw_edge,   "edge_ha",        "edge_km2",        "edge")
match_raw(raw_forest, "forest_area_ha", "forest_area_km2", "forest")

# -----------------------------------------------------------------
# 4. Against the 7 km file
# -----------------------------------------------------------------
cat("\n--- 4. New buffer vs 7 km ---\n")
vars <- intersect(c("edge_km2", "forest_area_km2", "protected_km2", "population", "unpaved_km", "paved_km",
                    "primary_prop", "secondary_prop"), intersect(names(m_new), names(m_7)))
mm <- merge(m_7[,   c("unique_id", "year", "month", vars), with = FALSE],
            m_new[, c("unique_id", "year", "month", vars), with = FALSE],
            by = c("unique_id", "year", "month"), suffixes = c("_7", "_new"))
comp <- rbindlist(lapply(vars, function(v) {
  a <- mm[[paste0(v, "_7")]]; b <- mm[[paste0(v, "_new")]]
  data.table(variable   = v,
             cor        = round(cor(a, b, use = "complete.obs"), 3),
             mean_ratio = round(mean(b, na.rm = TRUE) / mean(a, na.rm = TRUE), 3),
             pct_bigger = round(100 * mean(b > a * (1 + tol), na.rm = TRUE), 2))
}))
print(comp)
for (i in seq_len(nrow(comp))) {
  v <- comp$variable[i]
  if (grepl("_prop$", v)) {
    # proportions are not nested, so only check that the data differ
    record(paste(v, "differs from 7 km"), comp$cor[i] < 0.999, sprintf("cor %.3f", comp$cor[i]))
  } else {
    record(paste(v, "smaller than 7 km and not a copy"),
           comp$pct_bigger[i] < 1 && comp$mean_ratio[i] < 0.9 && comp$cor[i] < 0.999,
           sprintf("cor %.3f, mean ratio %.3f, %.2f%% rows bigger", comp$cor[i], comp$mean_ratio[i], comp$pct_bigger[i]))
  }
}

# climate: reported only (7 km climate may be kept on purpose)
clim <- intersect(c("temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1"), intersect(names(m_new), names(m_7)))
if (length(clim)) {
  cc <- merge(m_7[, c("unique_id", "year", "month", clim), with = FALSE],
              m_new[, c("unique_id", "year", "month", clim), with = FALSE],
              by = c("unique_id", "year", "month"), suffixes = c("_7", "_new"))
  for (v in clim) cat(sprintf("[INFO] %s: %.1f%% of rows identical to 7 km (100%% = 7 km climate reused)\n",
                              v, 100 * mean(cc[[paste0(v, "_7")]] == cc[[paste0(v, "_new")]], na.rm = TRUE)))
}

# -----------------------------------------------------------------
# Summary
# -----------------------------------------------------------------
res <- rbindlist(results)
cat("\n================ SUMMARY ================\n")
cat(sum(res$result == "PASS"), "passed,", sum(res$result == "FAIL"), "failed\n")
if (any(res$result == "FAIL")) {
  print(res[result == "FAIL"])
  cat("Do NOT run the models on this file until the failures are fixed.\n")
} else cat("All checks passed: this merged.csv uses", buffer_km, "km data.\n")