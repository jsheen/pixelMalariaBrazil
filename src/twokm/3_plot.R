# =================================================================
# Forest plots of locality-level INLA results by state
# Reads the *_locality.csv files written by locality_inla_models.R
# IRRs are per 1 standard deviation of each covariate (z_ variables)
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)

out_dir  <- '~/pixelMalariaBrazil/results/locality_models/'
plot_dir <- file.path(out_dir, "forest_plots")
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

state_names <- c(AC = "Acre", AP = "Amapá", AM = "Amazonas", MA = "Maranhão",
                 MT = "Mato Grosso", PA = "Pará", RO = "Rondônia", RR = "Roraima",
                 TO = "Tocantins", All = "All states")

# -----------------------------------------------------------------
# 1. Load every state result that exists
# -----------------------------------------------------------------
files <- list.files(out_dir, pattern = "^[A-Za-z]+_locality\\.csv$", full.names = TRUE)
res <- rbindlist(lapply(files, function(f) {
  abbr <- sub("_locality\\.csv$", "", basename(f))
  dt <- fread(f)
  dt[, state := fifelse(abbr %in% names(state_names), state_names[abbr], abbr)]
  dt
}))
cat("States found:", paste(unique(res$state), collapse = ", "), "\n")

# "All states" first (top of each plot), then states alphabetically
state_levels <- c(intersect("All states", unique(res$state)),
                  setdiff(sort(unique(res$state)), "All states"))
res[, state := factor(state, levels = rev(state_levels))]   # rev: first level is drawn at the top

# -----------------------------------------------------------------
# 2. Plot helpers
# -----------------------------------------------------------------
# single covariate: one row per state
forest_one <- function(term_name, title) {
  dt <- res[term == term_name]
  if (nrow(dt) == 0) { message("No results for ", term_name); return(invisible(NULL)) }
  p <- ggplot(dt, aes(x = IRR, y = state)) +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey50") +
    geom_errorbarh(aes(xmin = IRR_lower, xmax = IRR_upper), height = 0.2, colour = "grey30") +
    geom_point(size = 3, colour = "steelblue") +
    scale_x_log10() +
    labs(title = title, x = "Incidence rate ratio per 1 SD (95% CrI, log scale)", y = NULL) +
    theme_minimal(base_size = 12) +
    theme(panel.grid.minor = element_blank())
  ggsave(file.path(plot_dir, paste0("forest_", term_name, ".png")), p, width = 7, height = 4, dpi = 300)
  p
}

# several covariates: terms on the y-axis, states as coloured points
forest_multi <- function(term_names, labels, title, file_stub) {
  dt <- res[term %in% term_names]
  if (nrow(dt) == 0) { message("No results for these terms"); return(invisible(NULL)) }
  dt[, term_label := factor(labels[match(term, term_names)], levels = rev(labels))]
  dt[, state := factor(as.character(state), levels = rev(state_levels))]  # All states on top within each term
  pd <- position_dodge(width = 0.7)
  p <- ggplot(dt, aes(x = IRR, y = term_label, colour = state)) +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey50") +
    geom_errorbarh(aes(xmin = IRR_lower, xmax = IRR_upper), height = 0.2, position = pd) +
    geom_point(size = 2.5, position = pd) +
    scale_x_log10() +
    labs(title = title, x = "Incidence rate ratio per 1 SD (95% CrI, log scale)",
         y = NULL, colour = "State") +
    guides(colour = guide_legend(reverse = TRUE)) +                         # legend lists All states first
    theme_minimal(base_size = 12) +
    theme(panel.grid.minor = element_blank(), legend.position = "right")
  ggsave(file.path(plot_dir, paste0("forest_", file_stub, ".png")), p, width = 9, height = 6, dpi = 300)
  p
}

# -----------------------------------------------------------------
# 3. The four plots
# -----------------------------------------------------------------
p_primary   <- forest_one("z_primary_prop_lag1",   "Primary deforestation (previous month)")
p_secondary <- forest_one("z_secondary_prop_lag1", "Secondary deforestation (previous month)")
p_edge      <- forest_one("z_edge_change_lag1",    "Forest edge change (year over year, lagged)")

road_terms  <- c("z_unpaved_km", "z_paved_km")
road_labels <- c("Unpaved roads (km)", "Paved roads (km)")
p_roads <- forest_multi(road_terms, road_labels, "Road access", "roads")

print(p_primary); print(p_secondary); print(p_edge); print(p_roads)
cat("Plots saved to", plot_dir, "\n")

plots <- Filter(Negate(is.null), list(p_primary, p_secondary, p_edge, p_roads))

page <- wrap_plots(plots, ncol = 2) +
  plot_annotation(title = "Locality-level malaria models by state",
                  subtitle = "Incidence rate ratios per 1 SD, 95% credible intervals")

ggsave(file.path(plot_dir, "forest_plots_all.pdf"), page,
       width = 16, height = 11, device = "pdf")