# =================================================================
# In-sample fit of the All-states model: observed vs predicted cases
# over time, 7 km vs 2 km buffers.
# Reads All_predictions.csv.gz written by predict_All.R for each run
# (predictions use posterior means, so no uncertainty bands).
# Run locally after copying both prediction files over.
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)
if (!requireNamespace("R.utils", quietly = TRUE)) stop("install.packages('R.utils') to read .csv.gz files")

res_root <- '~/pixelMalariaBrazil/results/'
files <- c("7 km" = file.path(res_root, "locality_models",     "All_predictions.csv.gz"),
           "2 km" = file.path(res_root, "locality_models_2km", "All_predictions.csv.gz"))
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
ts[, series := factor(series, levels = c("Observed", "Predicted (7 km)", "Predicted (2 km)"))]
state_order <- c("All states", sort(setdiff(unique(ts$state_name), "All states")))
ts[, state_name := factor(state_name, levels = state_order)]

series_cols <- c("Observed" = "black", "Predicted (7 km)" = "#1f77b4", "Predicted (2 km)" = "#d62728")
series_lty  <- c("Observed" = "solid", "Predicted (7 km)" = "solid", "Predicted (2 km)" = "dashed")

base_theme <- theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

p_total <- ggplot(ts[state_name == "All states"], aes(date, cases, colour = series, linetype = series)) +
  geom_line(linewidth = 0.6) +
  scale_colour_manual(values = series_cols) +
  scale_linetype_manual(values = series_lty) +
  scale_y_continuous(labels = scales::comma) +
  expand_limits(y = 0) +                      # every panel starts at 0
  labs(title = "All states: observed vs in-sample predicted cases per month",
       subtitle = "All-states model, predictions from posterior means",
       x = NULL, y = "Cases per month", colour = NULL, linetype = NULL) +
  base_theme

p_states <- ggplot(ts[state_name != "All states"], aes(date, cases, colour = series, linetype = series)) +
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
cat("Saved to", plot_dir, "\n")
