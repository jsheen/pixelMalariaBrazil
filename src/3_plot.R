# =================================================================
# Forest plots of locality-level INLA results by state:
# 7 km and 2 km buffers side by side
# Reads the *_locality.csv files written by locality_models.R
# IRRs are per 1 standard deviation of each covariate (z_ variables),
# standardized within each run, so 7 km and 2 km IRRs are each per 1 SD
# of their own buffer's variable.
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)

res_dirs <- c("7 km" = '~/pixelMalariaBrazil/results/locality_models/',
              "2 km" = '~/pixelMalariaBrazil/results/locality_models_2km/')
plot_dir <- '~/pixelMalariaBrazil/results/locality_models_2km/forest_plots'
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

state_names <- c(AC = "Acre", AP = "Amapá", AM = "Amazonas", MA = "Maranhão",
                 MT = "Mato Grosso", PA = "Pará", RO = "Rondônia", RR = "Roraima",
                 TO = "Tocantins", All = "All states")
buffer_cols <- c("7 km" = "#1f77b4", "2 km" = "#d62728")

# -----------------------------------------------------------------
# 1. Load every state result that exists, for both buffers
# -----------------------------------------------------------------
res <- rbindlist(lapply(names(res_dirs), function(b) {
  files <- list.files(res_dirs[[b]], pattern = "^[A-Za-z]+_locality\\.csv$", full.names = TRUE)
  rbindlist(lapply(files, function(f) {
    abbr <- sub("_locality\\.csv$", "", basename(f))
    dt <- fread(f)
    dt[, state := fifelse(abbr %in% names(state_names), state_names[abbr], abbr)]
    dt[, buffer := b]
    dt
  }))
}))
res <- res[state != "Tocantins"]
for (b in names(res_dirs))
  cat(b, "states found:", paste(sort(unique(res[buffer == b, state])), collapse = ", "), "\n")

# "All states" first (top of each plot), then states alphabetically
state_levels <- c(intersect("All states", unique(res$state)),
                  setdiff(sort(unique(res$state)), "All states"))
res[, buffer := factor(buffer, levels = names(res_dirs))]

# numeric y position: states top to bottom, 7 km just above 2 km within each state
res[, y := (length(state_levels) + 1 - match(state, state_levels)) +
      fifelse(buffer == "7 km", 0.15, -0.15)]

# -----------------------------------------------------------------
# 2. Plot helper: one or more covariates (one panel per covariate)
# -----------------------------------------------------------------
forest_terms <- function(term_names, labels, title, file_stub) {
  dt <- res[term %in% term_names]
  if (nrow(dt) == 0) { message("No results for ", paste(term_names, collapse = ", ")); return(invisible(NULL)) }
  dt[, term_label := factor(labels[match(term, term_names)], levels = labels)]
  p <- ggplot(dt, aes(y = y, colour = buffer)) +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey50") +
    geom_segment(aes(x = IRR_lower, xend = IRR_upper, yend = y), linewidth = 0.6) +
    geom_point(aes(x = IRR), size = 2.5) +
    scale_x_log10() +
    scale_y_continuous(breaks = seq_along(state_levels), labels = rev(state_levels),
                       expand = expansion(add = 0.5)) +
    scale_colour_manual(values = buffer_cols) +
    labs(title = title, x = "Incidence rate ratio per 1 SD (95% CrI, log scale)",
         y = NULL, colour = "Buffer") +
    theme_minimal(base_size = 12) +
    theme(panel.grid.minor = element_blank(), legend.position = "bottom")
  if (length(term_names) > 1) p <- p + facet_wrap(~ term_label, nrow = 1)
  ggsave(file.path(plot_dir, paste0("forest_", file_stub, ".png")), p,
         width = 4 + 3.5 * length(term_names), height = 5, dpi = 300)
  p
}

# -----------------------------------------------------------------
# 3. The four plots
# -----------------------------------------------------------------
p_primary   <- forest_terms("z_primary_prop_lag1",   "Primary deforestation",
                            "Primary deforestation (previous month)",       "primary")
p_secondary <- forest_terms("z_secondary_prop_lag1", "Secondary deforestation",
                            "Secondary deforestation (previous month)",     "secondary")
p_edge      <- forest_terms("z_edge_change_lag1",    "Forest edge change",
                            "Forest edge change (year over year, lagged)",  "edge")
p_roads     <- forest_terms(c("z_unpaved_km", "z_paved_km"),
                            c("Unpaved roads (km)", "Paved roads (km)"),
                            "Road access",                                  "roads")

print(p_primary); print(p_secondary); print(p_edge); print(p_roads)

plots <- Filter(Negate(is.null), list(p_primary, p_secondary, p_edge, p_roads))
page <- wrap_plots(plots, ncol = 2) + plot_layout(guides = "collect") +
  plot_annotation(title = "Locality-level malaria models by state: 7 km vs 2 km buffers",
                  subtitle = "Incidence rate ratios per 1 SD of each buffer's covariate, 95% credible intervals") &
  theme(legend.position = "bottom")
ggsave(file.path(plot_dir, "forest_plots_7km_vs_2km.pdf"), page, width = 16, height = 11, device = "pdf")

# table of both buffers side by side, for reference
tab <- dcast(res[!grepl("^factor\\(year\\)", term)], state + term ~ buffer,
             value.var = c("IRR", "IRR_lower", "IRR_upper"))
fwrite(tab, file.path(plot_dir, "irr_7km_vs_2km.csv"))
cat("Plots and table saved to", plot_dir, "\n")