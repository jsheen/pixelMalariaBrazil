# =================================================================
# Plot targeting results from predict_All.R (fixed monthly budget)
# Reads All_capture_monthly.csv; run locally after copying it over
# =================================================================
library(data.table)
library(ggplot2)
library(patchwork)

out_dir  <- '~/pixelMalariaBrazil/results/locality_models_2km'
plot_dir <- file.path(out_dir, "targeting_plots")
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

m <- fread(file.path(out_dir, "All_capture_monthly.csv"))
rule_levels <- c("Model: predicted cases", "Cases last month", "Primary deforestation only", "Random")
m[, rule := factor(rule, levels = intersect(rule_levels, unique(rule)))]
m[, budget_lab := paste0(budget * 100, "%\n(~", visits_per_month, "/mo)")]
m[, budget_lab := factor(budget_lab, levels = unique(budget_lab[order(budget)]))]
# total cases per year (for the secondary axis), recovered from the Random rule
sum_cases_per_year <- m[rule == "Random", mean(cases_prevented_per_year / share_cases)]

rule_cols <- c("Model: predicted cases" = "#1f77b4", "Cases last month" = "#ff7f0e",
               "Primary deforestation only" = "#2ca02c", "Random" = "grey50")

# cases prevented per year, assuming a visit prevents all cases that month
p_share <- ggplot(m, aes(x = budget_lab, y = cases_prevented_per_year, colour = rule, group = rule)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.5) +
  scale_y_continuous(labels = scales::comma, limits = c(0, NA),
                     sec.axis = sec_axis(~ . / (sum_cases_per_year), labels = scales::percent,
                                         name = "Share of all cases")) +
  scale_colour_manual(values = rule_cols) +
  labs(title = "Cases prevented per year",
       x = "Monthly budget (share of localities visited each month)",
       y = "Cases prevented per year", colour = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

# efficiency: cases per visit
p_eff <- ggplot(m, aes(x = budget_lab, y = cases_per_visit, colour = rule, group = rule)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.5) +
  scale_colour_manual(values = rule_cols) +
  labs(title = "Cases per visit",
       x = "Monthly budget (share of localities visited each month)",
       y = "Cases per locality-month visited", colour = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

# wasted visits: visited locality-months with zero cases
p_waste <- ggplot(m, aes(x = budget_lab, y = share_visits_wasted, colour = rule, group = rule)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.5) +
  scale_y_continuous(labels = scales::percent, limits = c(0, 1)) +
  scale_colour_manual(values = rule_cols) +
  labs(title = "Wasted visits (no cases that month)",
       x = "Monthly budget (share of localities visited each month)",
       y = "Share of visits wasted", colour = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

page <- (p_share | p_eff | p_waste) + plot_layout(guides = "collect") &
  theme(legend.position = "bottom")
page <- page + plot_annotation(
  title = "Targeting localities for visits: All-states model (in-sample)",
  subtitle = paste("Each rule visits the same number of localities each month.",
                   "Assumes a visit prevents every case in that locality that month (upper bound)."))

ggsave(file.path(plot_dir, "targeting_monthly_budget_2km.png"), page, width = 16, height = 5.5, dpi = 300)
ggsave(file.path(plot_dir, "targeting_monthly_budget_2km.pdf"), page, width = 16, height = 5.5)
print(page)
cat("Saved to", plot_dir, "\n")
