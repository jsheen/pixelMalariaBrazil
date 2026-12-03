# =================================================================
# Calibration of the All-states model, 7 km vs 2 km buffers.
# Locality-months are grouped into equal-sized bins by predicted
# cases; each point compares the bin's mean predicted cases with its
# mean observed cases. A well-calibrated model lies on the diagonal.
# Uses All_predictions.csv.gz from predict_All.R (posterior-mean plug-in,
# in-sample). Run locally.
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
n_bins <- 20

pred <- rbindlist(lapply(names(files), function(b)
  fread(files[[b]], select = c("state_name", "cases", "expected"))[, buffer := b]))
pred <- pred[state_name != "Tocantins"]

# equal-count bins by predicted value (ranks, so ties at the floor are split evenly)
calibrate <- function(dt) {
  dt[, bin := ceiling(frank(expected, ties.method = "random") / .N * n_bins)]
  dt[, .(n = .N,
         mean_pred = mean(expected),
         mean_obs  = mean(cases),
         se_obs    = sd(cases) / sqrt(.N)), by = bin][order(bin)]
}
set.seed(324)
cal_all   <- pred[, calibrate(copy(.SD)), by = buffer][, state_name := "All states"]
cal_state <- pred[, calibrate(copy(.SD)), by = .(buffer, state_name)]
cal <- rbind(cal_all, cal_state)
cal[, buffer := factor(buffer, levels = names(files))]
fwrite(cal, file.path(plot_dir, "calibration_bins.csv"))

# summary: ratio of observed to predicted in the lowest and highest bins
summ <- cal[, .(obs_over_pred_lowest_bin  = round(mean_obs[bin == 1]      / mean_pred[bin == 1], 2),
                obs_over_pred_highest_bin = round(mean_obs[bin == n_bins] / mean_pred[bin == n_bins], 2)),
            by = .(state_name, buffer)]
print(summ)

buffer_cols <- c("7 km" = "#1f77b4", "2 km" = "#d62728")
pl_scale <- scales::pseudo_log_trans(sigma = 0.01, base = 10)   # handles bins with zero observed cases
brks <- c(0, 0.01, 0.1, 1, 10, 100)

cal_plot <- function(dt, title) {
  ggplot(dt, aes(mean_pred, mean_obs, colour = buffer)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50") +
    geom_errorbar(aes(ymin = pmax(mean_obs - 1.96 * se_obs, 0), ymax = mean_obs + 1.96 * se_obs),
                  width = 0, alpha = 0.6) +
    geom_line(alpha = 0.6) +
    geom_point(size = 1.8) +
    scale_x_continuous(trans = pl_scale, breaks = brks, labels = scales::label_number(drop0trailing = TRUE)) +
    scale_y_continuous(trans = pl_scale, breaks = brks, labels = scales::label_number(drop0trailing = TRUE)) +
    scale_colour_manual(values = buffer_cols) +
    labs(title = title,
         subtitle = paste0(n_bins, " equal-sized bins of locality-months by predicted cases; dashed line = perfect calibration"),
         x = "Mean predicted cases per locality-month", y = "Mean observed cases per locality-month",
         colour = "Buffer") +
    theme_minimal(base_size = 12) +
    theme(panel.grid.minor = element_blank(), legend.position = "bottom")
}

p_all   <- cal_plot(cal[state_name == "All states"], "Calibration: All-states model")
p_state <- cal_plot(cal[state_name != "All states"], "Calibration by state") +
  facet_wrap(~ state_name, ncol = 4)

ggsave(file.path(plot_dir, "calibration_all_states.png"), p_all,   width = 7,  height = 6, dpi = 300)
ggsave(file.path(plot_dir, "calibration_by_state.png"),   p_state, width = 14, height = 8, dpi = 300)

# both plots on one PDF page: All states on the left, states on the right
page <- (p_all + labs(subtitle = NULL) | p_state + labs(subtitle = NULL)) +
  plot_layout(widths = c(1, 2.4), guides = "collect") +
  plot_annotation(title = "Calibration: All-states model, 7 km vs 2 km",
                  subtitle = paste0(n_bins, " equal-sized bins of locality-months by predicted cases; ",
                                    "dashed line = perfect calibration")) &
  theme(legend.position = "bottom")
ggsave(file.path(plot_dir, "calibration.pdf"), page, width = 20, height = 8, device = "pdf")
print(p_all); print(p_state)
cat("Saved to", plot_dir, "\n")