# =================================================================
# In-sample fit of the All-states model: observed vs predicted cases
# over time, 7 km vs 2 km buffers.
# Reads All_predictions.csv.gz written by predict_All.R for each run
# (lines: predictions from posterior means).
# If All_pred_samples.csv.gz from predict_All_samples.R is available
# (fits made with CONFIG=1), adds 95% bands from posterior samples, and
# plots the selected localities from All_pred_samples_localities.csv.gz.
# Without the sample files the plots are exactly as before.
# Run locally after copying the files over.
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)
if (!requireNamespace("R.utils", quietly = TRUE)) stop("install.packages('R.utils') to read .csv.gz files")

res_root <- '~/pixelMalariaBrazil/results/'
files <- c("7 km" = file.path(res_root, "locality_models",     "All_predictions.csv.gz"),
           "2 km" = file.path(res_root, "locality_models_2km", "All_predictions.csv.gz"))
# posterior samples from the CONFIG=1 refits (missing files are skipped)
sample_dirs <- c("7 km" = file.path(res_root, "locality_models_config"),
                 "2 km" = file.path(res_root, "locality_models_2km_config"))
band_type <- "expected"    # "simulated" = 95% predictive band (counts); "expected" = 95% credible band (mean)
line_from_samples <- TRUE  # TRUE: predicted line = posterior median of the samples (consistent with the band);
# FALSE: plug-in prediction from posterior means (can fall outside the band)
loc_ids   <- NULL          # localities to plot, e.g. c("12345", "67890"). NULL = the 20 with the most cases
# (with ALL_LOCALITY_BANDS=1 any locality works; otherwise only the sampled ones)
plot_dir <- file.path(res_root, "compare_7km_2km")
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

pred <- rbindlist(lapply(names(files), function(b) {
  dt <- fread(files[[b]], select = c("unique_id", "state_name", "year", "month", "cases", "expected"))
  dt[, buffer := b]
}))
pred <- pred[state_name != "Tocantins"]   # only 2 localities, no cases; left out of plots and statistics

# -----------------------------------------------------------------
# 1. Fit statistics at the locality-month level
# -----------------------------------------------------------------
fit_stats <- function(dt) dt[, .(rows      = .N,
                                 observed  = sum(cases),
                                 predicted = round(sum(expected)),
                                 cor       = round(cor(cases, expected), 3),
                                 MAE       = round(mean(abs(cases - expected)), 3),
                                 RMSE      = round(sqrt(mean((cases - expected)^2)), 3))]
stats <- rbind(pred[, fit_stats(.SD), by = buffer][, state_name := "All states"],
               pred[, fit_stats(.SD), by = .(buffer, state_name)])
setcolorder(stats, c("state_name", "buffer"))
setorder(stats, state_name, buffer)
fwrite(stats, file.path(plot_dir, "fit_statistics.csv"))
print(stats)

# the two runs can differ slightly in which rows had complete covariates
obs_check <- pred[, .(observed = sum(cases)), by = buffer]
if (uniqueN(obs_check$observed) > 1)
  message("Note: observed totals differ between buffers (different rows with complete data): ",
          paste(obs_check$buffer, obs_check$observed, collapse = "; "))

# -----------------------------------------------------------------
# 2. Monthly time series: observed and predicted (summed over localities)
# -----------------------------------------------------------------
monthly <- pred[, .(observed = sum(cases), predicted = sum(expected)),
                by = .(buffer, state_name, year, month)]
monthly_all <- monthly[, .(observed = sum(observed), predicted = sum(predicted)),
                       by = .(buffer, year, month)][, state_name := "All states"]
monthly <- rbind(monthly, monthly_all)
monthly[, date := as.IDate(sprintf("%d-%02d-01", year, month))]

# long format: one observed line (from the 7 km rows) plus one predicted line per buffer
ts <- rbind(monthly[buffer == "7 km", .(state_name, date, series = "Observed", cases = observed)],
            monthly[, .(state_name, date, series = paste0("Predicted (", buffer, ")"), cases = predicted)])
series_levels <- c("Observed", "Predicted (7 km)", "Predicted (2 km)")
ts[, series := factor(series, levels = series_levels)]
state_order <- c("All states", sort(setdiff(unique(ts$state_name), "All states")))
ts[, state_name := factor(state_name, levels = state_order)]

series_cols <- c("Observed" = "black", "Predicted (7 km)" = "#1f77b4", "Predicted (2 km)" = "#d62728")
series_lty  <- c("Observed" = "solid", "Predicted (7 km)" = "solid", "Predicted (2 km)" = "dashed")

# --- 95% bands from posterior samples (if available) ---
samp_files <- file.path(sample_dirs, "All_pred_samples.csv.gz"); names(samp_files) <- names(sample_dirs)
has_band <- file.exists(samp_files)
band <- NULL
if (any(has_band)) {
  sm <- rbindlist(lapply(names(samp_files)[has_band], function(b)
    fread(samp_files[[b]])[, buffer := b]))
  sm <- sm[state_name != "Tocantins"]
  sm[, val := get(band_type)]
  sm_all <- sm[, .(val = sum(val)), by = .(buffer, sample, year, month)][, state_name := "All states"]
  sm <- rbind(sm[, .(buffer, sample, state_name, year, month, val)], sm_all)
  band <- sm[, .(lo = quantile(val, 0.025, names = FALSE), hi = quantile(val, 0.975, names = FALSE),
                 mid = median(val)),
             by = .(buffer, state_name, year, month)]
  band[, date := as.IDate(sprintf("%d-%02d-01", year, month))]
  band[, series := factor(paste0("Predicted (", buffer, ")"), levels = series_levels)]
  band[, state_name := factor(state_name, levels = state_order)]
  
  # coverage: share of months where the observed total falls inside the band
  cov <- merge(band, monthly[buffer == "7 km", .(state_name, year, month, observed)], by = c("state_name", "year", "month"))
  cov <- cov[, .(months = .N, coverage_95 = round(mean(observed >= lo & observed <= hi), 3)), by = .(buffer, state_name)]
  setorder(cov, state_name, buffer)
  cat("\nShare of months with the observed total inside the 95%", band_type, "band:\n"); print(cov)
  fwrite(cov, file.path(plot_dir, paste0("band_coverage_", band_type, ".csv")))
  if (!all(has_band)) message("No posterior samples for: ", paste(names(samp_files)[!has_band], collapse = ", "))
  
  # line for buffers with samples = posterior median of the samples (consistent with the band);
  # the plug-in prediction exp(mean eta) can sit below the band where locality effects are uncertain
  if (line_from_samples) {
    smp_series <- band[, .(state_name, date, series, cases = mid)]
    ts <- rbind(ts[!series %in% unique(smp_series$series)], smp_series)
  }
}
band_lab <- if (band_type == "simulated") "95% predictive band from posterior samples" else
  "95% credible band (expected cases) from posterior samples"
add_band <- function(p, dat) {
  if (is.null(dat) || !nrow(dat)) return(p)
  p + geom_ribbon(data = dat, aes(x = date, ymin = lo, ymax = hi, fill = series), inherit.aes = FALSE,
                  alpha = 0.2, colour = NA) +
    scale_fill_manual(values = series_cols, guide = "none")
}

base_theme <- theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

p_total <- add_band(ggplot(ts[state_name == "All states"], aes(date, cases, colour = series, linetype = series)),
                    band[state_name == "All states"]) +
  geom_line(linewidth = 0.6) +
  scale_colour_manual(values = series_cols) +
  scale_linetype_manual(values = series_lty) +
  scale_y_continuous(labels = scales::comma) +
  expand_limits(y = 0) +                      # every panel starts at 0
  labs(title = "All states: observed vs in-sample predicted cases per month",
       subtitle = paste0("All-states model; ",
                         if (!is.null(band) && line_from_samples) "line with band = posterior median of samples, other lines = plug-in prediction"
                         else "lines = plug-in predictions from posterior means",
                         if (!is.null(band)) paste0("; shaded = ", band_lab) else ""),
       x = NULL, y = "Cases per month", colour = NULL, linetype = NULL) +
  base_theme

p_states <- add_band(ggplot(ts[state_name != "All states"], aes(date, cases, colour = series, linetype = series)),
                     band[state_name != "All states"]) +
  geom_line(linewidth = 0.4) +
  facet_wrap(~ state_name, scales = "free_y", ncol = 2) +
  scale_colour_manual(values = series_cols) +
  scale_linetype_manual(values = series_lty) +
  scale_y_continuous(labels = scales::comma) +
  expand_limits(y = 0) +                      # every panel starts at 0
  labs(title = "By state (All-states model)", x = NULL, y = "Cases per month",
       colour = NULL, linetype = NULL) +
  base_theme

ggsave(file.path(plot_dir, "timeseries_all_states.png"), p_total,  width = 12, height = 5,  dpi = 300)
ggsave(file.path(plot_dir, "timeseries_by_state.png"),   p_states, width = 12, height = 12, dpi = 300)
ggsave(file.path(plot_dir, "timeseries_fit.pdf"),
       p_total / p_states + plot_layout(heights = c(1, 3)), width = 12, height = 16)
print(p_total); print(p_states)

# -----------------------------------------------------------------
# 3. Selected localities (from predict_All_samples.R)
# -----------------------------------------------------------------
loc_files  <- file.path(sample_dirs, "All_pred_samples_localities.csv.gz"); names(loc_files) <- names(sample_dirs)
band_files <- file.path(sample_dirs, "All_pred_bands_localities.csv.gz");   names(band_files) <- names(sample_dirs)
lq <- NULL
if (any(file.exists(band_files))) {
  # bands for every locality (ALL_LOCALITY_BANDS=1): plot loc_ids, or the 20 with the most cases
  pre <- if (band_type == "simulated") "sim" else "exp"
  lq <- rbindlist(lapply(names(band_files)[file.exists(band_files)], function(b)
    fread(band_files[[b]], colClasses = list(character = "unique_id"))[, buffer := b]))
  sel <- if (!is.null(loc_ids)) as.character(loc_ids) else
    lq[buffer == buffer[1], .(t = sum(cases)), by = unique_id][order(-t)][seq_len(min(20, .N)), unique_id]
  lq <- lq[unique_id %in% sel, .(buffer, unique_id, state_name, year, month, cases,
                                 lo = get(paste0(pre, "_lo")), hi = get(paste0(pre, "_hi")), mid = exp_median)]
} else if (any(file.exists(loc_files))) {
  # samples kept for selected localities only
  ls_ <- rbindlist(lapply(names(loc_files)[file.exists(loc_files)], function(b)
    fread(loc_files[[b]], colClasses = list(character = "unique_id"))[, buffer := b]))
  if (!is.null(loc_ids)) ls_ <- ls_[unique_id %in% as.character(loc_ids)]
  ls_[, val := get(band_type)]
  lq <- ls_[, .(lo = quantile(val, 0.025, names = FALSE), hi = quantile(val, 0.975, names = FALSE),
                mid = median(expected), cases = cases[1]),
            by = .(buffer, unique_id, state_name, year, month)]
}
if (!is.null(lq) && nrow(lq)) {
  lq[, date := as.IDate(sprintf("%d-%02d-01", year, month))]
  lq[, series := factor(paste0("Predicted (", buffer, ")"), levels = series_levels)]
  # order panels by total observed cases
  ord <- lq[buffer == buffer[1], .(tot = sum(cases)), by = .(unique_id, state_name)][order(-tot)]
  ord[, lab := paste0(unique_id, " (", state_name, ", ", scales::comma(tot), " cases)")]
  lq[, lab := factor(ord$lab[match(unique_id, ord$unique_id)], levels = ord$lab)]
  obs_l <- unique(lq[buffer == buffer[1], .(lab, date, series = factor("Observed", levels = series_levels), cases)])
  
  p_loc <- ggplot() +
    geom_ribbon(data = lq, aes(date, ymin = lo, ymax = hi, fill = series), alpha = 0.2) +
    geom_line(data = lq, aes(date, mid, colour = series, linetype = series), linewidth = 0.4) +
    geom_line(data = obs_l, aes(date, cases, colour = series, linetype = series), linewidth = 0.4) +
    facet_wrap(~ lab, scales = "free_y", ncol = 4) +
    scale_colour_manual(values = series_cols) + scale_fill_manual(values = series_cols, guide = "none") +
    scale_linetype_manual(values = series_lty) +
    scale_y_continuous(labels = scales::comma) + expand_limits(y = 0) +
    labs(title = "Selected localities: observed vs in-sample predicted cases per month",
         subtitle = paste0("Lines = posterior median of expected cases; shaded = ", band_lab),
         x = NULL, y = "Cases per month", colour = NULL, linetype = NULL) +
    base_theme + theme(strip.text = element_text(size = 8))
  n_loc <- uniqueN(lq$unique_id)
  ggsave(file.path(plot_dir, "timeseries_localities.pdf"), p_loc, width = 16, height = 2.6 * ceiling(n_loc / 4) + 1.5,
         limitsize = FALSE)
  print(p_loc)
}
cat("Saved to", plot_dir, "\n")