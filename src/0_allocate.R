# Libraries
library(dplyr)
library(reshape2)
library(lubridate)
library(zoo)
library(geobr)
library(ggplot2)
library(pscl)
library(sf)
library(data.table)
library(tidyr)
library(caret)
library(MASS)
library(randomForest)
library(dplyr)
library(gridExtra)
library(sdmTMB)
library(pak)
library(glmmTMB)
library(scales)
library(viridis)
set.seed(0)

# Look at overlap of spatial points
# st_read accepts the folder or the .shp file itself
locs <- st_read("~/pixelMalariaBrazil/shapefile/locs_sf")
nrow(locs)
st_crs(locs)
# project to meters (Brazil Polyconic) so distances are exact and fast
locs_m <- st_transform(locs, 5880)
# neighbors within 14 km (each list includes the point itself, so subtract 1)
nb14 <- st_is_within_distance(locs_m, dist = 14000)
n_close <- lengths(nb14) - 1
mean(n_close > 0) * 100        # % of localities with at least one other within 14 km
summary(n_close)               # how many neighbors they typically have
table(cut(n_close, c(-1, 0, 1, 3, 10, Inf),
          labels = c("0", "1", "2-3", "4-10", ">10")))

# nearest-neighbor distance for each locality (km)
nn <- st_nearest_feature(locs_m)          # nearest *other* point
nn_km <- as.numeric(st_distance(locs_m, locs_m[nn, ], by_element = TRUE)) / 1000
summary(nn_km)
mean(nn_km < 2) * 100                     # % essentially on top of another locality


# Annual deforestation
batches <- c(1:10)
for (batch in batches) {
  batch_defo <- fread(paste0('~/pixelMalariaBrazil/data/predict_defo_mb/Buffer7km_Standing_and_Defo_2002_2024_batch_', batch, '.csv'))
  if (batch == 1) {
    annual_defo <- batch_defo
  } else {
    annual_defo <- rbind(annual_defo, batch_defo)
  }
}

years <- 2003:2024
tots_prim <- c()
tots_sec <- c()
for (fyear in 2003:2024) {
  tots_prim <- c(tots_prim, sum(annual_defo$primary_deforest_m2[which(annual_defo$year == fyear)]))
  tots_sec <- c(tots_sec, sum(annual_defo$secondary_deforest_m2[which(annual_defo$year == fyear)]))
}
plot(years, tots_prim, type='l', ylim=c(0, max(tots_prim)))
lines(years, tots_sec)

# Monthly deforestation 2019-2024 (764 municipalities)
batches <- 1:10
monthly_defo <- rbindlist(lapply(batches, function(batch) {
  fread(paste0('~/pixelMalariaBrazil/data/predict_defo_deter/Weekly_Alerta_PrimSec_7km_batch_', batch, '.csv'))
}))


# Split the Data by Age, which is primary or secondary deforestation classification
monthly_defo_age_0 <- monthly_defo %>% filter(age == -1)
monthly_defo_age_not0 <- monthly_defo %>% filter(age > -1)

# Plot the annual distribution of secondary deforestation, and month distribution
annual_summary <- monthly_defo_age_not0 %>%
  group_by(year) %>%
  summarise(total_area = sum(area_ha, na.rm = TRUE), .groups = 'drop')
ggplot(annual_summary, aes(x = year, y = total_area)) +
  geom_bar(stat = "identity", fill = "steelblue", color = "white", width = 0.6) + 
  theme_minimal() +
  labs(title = "Secondary deforestation", x = "Year", y = "Area (ha)")
monthly_summary <- monthly_defo_age_not0 %>%
  group_by(year, month) %>%
  summarise(total_area = sum(area_ha, na.rm = TRUE), .groups = 'drop') %>%
  mutate(month_label = factor(month, levels = 1:12, 
                              labels = c("Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                                         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")))
ggplot(monthly_summary, aes(x = month_label, y = total_area)) +
  geom_bar(stat = "identity", fill = "chocolate3", color = "white", width = 0.5) +
  facet_wrap(~year, ncol = 1, scales = "free_y") +
  theme_minimal() +
  labs(title = "Monthly Deforestation", x = "Month", y = "Area (ha)")

# Reallocate the January 2020 surplus (for both primary and secondary)
# Calculate January 2020 totals per municipality
jan_totals <- monthly_defo %>%
  dplyr::filter(year == 2020, month == 1) %>%
  group_by(mun_exp) %>%
  summarise(jan_sum = sum(area_ha, na.rm = TRUE), .groups = "drop")
monthly_defo_reallocated <- monthly_defo %>%
  left_join(jan_totals, by = "mun_exp") %>%
  mutate(jan_sum = coalesce(jan_sum, 0)) %>%
  group_by(mun_exp, year, month) %>%
  mutate(
    total_month_area = sum(area_ha, na.rm = TRUE),
    prop = ifelse(total_month_area == 0, 1/n(), area_ha / total_month_area),
    addition = jan_sum / 12,
    
    # Calculate the new area column
    area_ha_adjusted = case_when(
      year == 2020 & month == 1 ~ addition * prop,
      year == 2020 & month != 1 ~ area_ha + (addition * prop),
      TRUE ~ area_ha
    )
  ) %>%
  ungroup()
comparison_data <- monthly_defo_reallocated %>%
  group_by(year, month) %>%
  summarise(
    Original = sum(area_ha, na.rm = TRUE),
    Redistributed = sum(area_ha_adjusted, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(plot_date = as.Date(paste(year, month, "01", sep = "-"))) %>%
  pivot_longer(cols = c(Original, Redistributed), 
               names_to = "Status", 
               values_to = "Total_Area_ha")
ggplot(comparison_data, aes(x = plot_date, y = Total_Area_ha, color = Status, linetype = Status)) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = c("Original" = "gray70", "Redistributed" = "firebrick")) +
  scale_linetype_manual(values = c("Original" = "dashed", "Redistributed" = "solid")) +
  scale_x_date(date_labels = "%Y", date_breaks = "1 year") +
  theme_minimal() +
  labs(
    title = "Impact of January 2020 Deforestation Redistribution",
    subtitle = "Comparing the raw satellite reporting spike vs. the smoothed 12-month allocation",
    x = "Year",
    y = "Total Area (ha)",
    color = "Data Version",
    linetype = "Data Version"
  ) +
  theme(legend.position = "bottom")
# Check before and after
comparison_totals <- tibble(
  Version = c("Before Reallocation", "After Reallocation"),
  Total_ha_2020 = c(
    # Summing original area for the year 2020
    monthly_defo %>% 
      filter(year == 2020) %>% 
      summarise(total = sum(area_ha, na.rm = TRUE)) %>% 
      pull(total),
    
    # Summing reallocated area for the year 2020
    monthly_defo_reallocated %>% 
      filter(year == 2020) %>% 
      summarise(total = sum(area_ha, na.rm = TRUE)) %>% 
      pull(total)
  )
)
print(comparison_totals)
identical_totals <- all.equal(comparison_totals$Total_ha_2020[1], 
                              comparison_totals$Total_ha_2020[2])
if (!identical_totals) {
  stop('Error in reallocation.')
}

# Seasonal trend data after reallocation (first for primary)
seasonal_data <- monthly_defo_reallocated[which(monthly_defo_reallocated$age == -1),] %>%
  group_by(month) %>%
  summarise(total_ha = sum(area_ha_adjusted, na.rm = TRUE), .groups = "drop")
ggplot(seasonal_data, aes(x = factor(month), y = total_ha, group = 1)) +
  geom_area(fill = "steelblue", alpha = 0.3) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "steelblue", size = 2) +
  scale_x_discrete(labels = month.abb) + # Converts 1-12 to Jan-Dec
  theme_minimal() +
  labs(
    title = "Seasonality of Deforestation in the Brazilian Amazon",
    subtitle = "Aggregated monthly totals (Post-2020 Redistribution)",
    x = "Month",
    y = "Total Area (ha)"
  ) +
  theme(
    panel.grid.minor = element_blank(),
    axis.title.x = element_blank()
  )

# Seasonal trend data after reallocation (for secondary)
seasonal_data <- monthly_defo_reallocated[which(monthly_defo_reallocated$age > -1),] %>%
  group_by(month) %>%
  summarise(total_ha = sum(area_ha_adjusted, na.rm = TRUE), .groups = "drop")
ggplot(seasonal_data, aes(x = factor(month), y = total_ha, group = 1)) +
  geom_area(fill = "steelblue", alpha = 0.3) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "steelblue", size = 2) +
  scale_x_discrete(labels = month.abb) + # Converts 1-12 to Jan-Dec
  theme_minimal() +
  labs(
    title = "Seasonality of Deforestation in the Brazilian Amazon",
    subtitle = "Aggregated monthly totals (Post-2020 Redistribution)",
    x = "Month",
    y = "Total Area (ha)"
  ) +
  theme(
    panel.grid.minor = element_blank(),
    axis.title.x = element_blank()
  )

# Seasonal trend data after reallocation (for secondary, one line per year)
seasonal_data_yearly <- monthly_defo_reallocated %>%
  filter(age > -1) %>% # Filter for secondary deforestation
  group_by(year, month) %>%
  summarise(total_ha = sum(area_ha_adjusted, na.rm = TRUE), .groups = "drop") %>%
  mutate(year = as.factor(year)) # Convert year to a factor for distinct line colors
ggplot(seasonal_data_yearly, aes(x = factor(month), y = total_ha, group = year, color = year)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 2) +
  scale_x_discrete(labels = month.abb) + # Converts 1-12 to Jan-Dec
  scale_color_viridis_d(option = "plasma") + # Uses the viridis palette loaded in your libraries
  theme_minimal() +
  labs(
    title = "Seasonality of Secondary Deforestation in the Brazilian Amazon",
    subtitle = "Monthly totals per year 2019-2024 (Post-2020 Redistribution)",
    x = "Month",
    y = "Total Area (ha)",
    color = "Year"
  ) +
  theme(
    panel.grid.minor = element_blank(),
    axis.title.x = element_blank(),
    legend.position = "bottom"
  )

# Split the allocated Data by Age, which is primary or secondary deforestation classification
monthly_defo_age_0_reallocated <- monthly_defo_reallocated %>% filter(age == -1)
monthly_defo_age_not0_reallocated <- monthly_defo_reallocated %>% filter(age > -1)

# Create the Alert intensity distribution Function
analyze_deforest <- function(data_subset) {
  if (nrow(data_subset) == 0) return(NULL)
  
  intensity <- data_subset %>%
    group_by(mun_exp, year) %>%
    mutate(total_year_area = sum(area_ha_adjusted, na.rm = TRUE)) %>%
    group_by(mun_exp, year, month) %>%
    summarize(month_area = sum(area_ha_adjusted, na.rm = TRUE),
              total_year_area = first(total_year_area), .groups = "drop") %>%
    
    mutate(pct = ifelse(total_year_area > 0, month_area / total_year_area, 0)) %>%
    
    group_by(mun_exp, month) %>% 
    summarize(
      mean_pct = mean(pct, na.rm = TRUE),
      calc_sd = coalesce(sd(pct, na.rm = TRUE), 0),
      .groups = "drop_last"
    ) %>% 
    mutate(
      # 1. Calculate CV scaled by 1/100
      cv_scaled = ifelse(mean_pct > 0, (calc_sd / mean_pct) / 100, 0),
      
      # 2. Normalize intensity (the original seasonal fingerprint)
      normalized_intensity = mean_pct / sum(mean_pct, na.rm = TRUE)
    ) %>%
    dplyr::select(-calc_sd) %>%
    ungroup()
  
  return(intensity)
}
results_age_0 <- analyze_deforest(monthly_defo_age_0_reallocated)
results_age_not0 <- analyze_deforest(monthly_defo_age_not0_reallocated)

# Plot intensities for 50 municipalities
common_muns <- intersect(results_age_0$mun_exp, results_age_not0$mun_exp)
sample_50 <- sample(common_muns, min(50, length(common_muns)))
# Combine data for plotting
plot_data <- bind_rows(
  results_age_0 %>% filter(mun_exp %in% sample_50) %>% mutate(type = "Age == 0"),
  results_age_not0 %>% filter(mun_exp %in% sample_50) %>% mutate(type = "Age > 0")
)
ggplot(plot_data, aes(x = month, y = normalized_intensity, group = mun_exp)) +
  geom_line(alpha = 0.2, color = "grey") +
  stat_summary(aes(group = 1), fun = mean, geom = "line", color = "blue", size = 1) +
  facet_wrap(~type) +
  scale_x_continuous(breaks = 1:12) +
  theme_minimal() +
  labs(title = "Seasonal Intensity: New Alerts (Age 0) vs. Older Alerts",
       y = "Normalized Intensity", x = "Month")

# Check that normalized intensity per municipality per year sums to 1
intensity_check <- results_age_0 %>%
  group_by(mun_exp) %>%
  summarise(
    sum_intensity = sum(normalized_intensity, na.rm = TRUE),
    .groups = "drop"
  )
# Small tolerance (1e-10) to account for floating-point math
discrepancies <- intensity_check %>%
  filter(abs(sum_intensity - 1) > 1e-10)
if (nrow(discrepancies) == 0) {
  message("Success: normalized_intensity sums to exactly 1 for all municipalities and years.")
} else {
  warning("Discrepancies found in ", nrow(discrepancies), " groups.")
  print(head(discrepancies))
}
intensity_check <- results_age_not0 %>%
  group_by(mun_exp) %>%
  summarise(
    sum_intensity = sum(normalized_intensity, na.rm = TRUE),
    .groups = "drop"
  )
# Small tolerance (1e-10) to account for floating-point math
discrepancies <- intensity_check %>%
  filter(abs(sum_intensity - 1) > 1e-10)
if (nrow(discrepancies) == 0) {
  message("Success: normalized_intensity sums to exactly 1 for all municipalities and years.")
} else {
  warning("Discrepancies found in ", nrow(discrepancies), " groups.")
  print(head(discrepancies))
}

# Get seasonality profile of alert intensity distribution
global_prim_intensity <- results_age_0 %>%
  group_by(month) %>%
  summarise(
    mean_intensity = mean(normalized_intensity, na.rm = TRUE),
    sd_intensity = sd(normalized_intensity, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(month_label = factor(month, levels = 1:12, labels = month.abb))
ggplot(global_prim_intensity, aes(x = month_label, y = mean_intensity, group = 1)) +
  geom_ribbon(aes(ymin = mean_intensity - sd_intensity, 
                  ymax = mean_intensity + sd_intensity), 
              fill = "red", alpha = 0.2) +
  geom_line(color = "red", linewidth = 1.2) +
  geom_point(color = "red", size = 3) +
  theme_minimal() +
  labs(
    title = "Modeled Seasonality Profile: Primary Forest (Age == -1)",
    x = "Month",
    y = "Mean Normalized Intensity"
  ) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold")
  )
#fwrite(global_prim_intensity, '~/Desktop/Emily/global_prim_intensity.csv')
global_sec_intensity <- results_age_not0 %>%
  group_by(month) %>%
  summarise(
    mean_intensity = mean(normalized_intensity, na.rm = TRUE),
    sd_intensity = sd(normalized_intensity, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(month_label = factor(month, levels = 1:12, labels = month.abb))
ggplot(global_sec_intensity, aes(x = month_label, y = mean_intensity, group = 1)) +
  geom_ribbon(aes(ymin = mean_intensity - sd_intensity, 
                  ymax = mean_intensity + sd_intensity), 
              fill = "steelblue", alpha = 0.2) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "steelblue", size = 3) +
  theme_minimal() +
  labs(
    title = "Modeled Seasonality Profile: Secondary Forest (Age > -1)",
    x = "Month",
    y = "Mean Normalized Intensity"
  ) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold")
  )
#fwrite(global_sec_intensity, '~/Desktop/Emily/global_sec_intensity.csv')

# Now allocate annual data to monthly level ------------------------------------
colnames(annual_defo) <- c('mun_exp', 'mun_name', 'cod_stt', 'nam_stt', 
                           'year', 'primary_deforest_km2', 'secondary_deforest_km2')
annual_defo$primary_deforest_m2 <- annual_defo$primary_deforest_km2 * 1e6
annual_defo$secondary_deforest_m2 <- annual_defo$secondary_deforest_km2 * 1e6

# Primary deforest allocation
annual_defo_expanded <- annual_defo %>%
  mutate(month = list(1:12)) %>% 
  unnest(month)
# Pre-calculate the Amazon-wide average CV for primary deforestation
global_avg_cv_prim <- mean(results_age_0$cv_scaled, na.rm = TRUE)
# Prepare Primary Global Fallback
global_prim_fallback <- global_prim_intensity %>%
  dplyr::select(month, mean_intensity)
# Join and stochastically allocate
prim_allocated <- annual_defo_expanded %>%
  left_join(results_age_0, by = c("mun_exp", "month")) %>%
  left_join(global_prim_fallback, by = "month") %>% 
  group_by(mun_exp, year) %>%
  mutate(
    # Check for local data presence
    has_data = sum(!is.na(normalized_intensity)) > 0,
    
    # Use global profile if local is missing
    final_intensity = if_else(has_data, coalesce(normalized_intensity, 0), mean_intensity),
    
    # Use the pre-calculated global average CV instead of the grouped mean
    final_cv = if_else(has_data, coalesce(cv_scaled, 0), global_avg_cv_prim),
    
    # Safety check: ensure final_cv and final_intensity are finite numbers
    final_cv = if_else(is.finite(final_cv), final_cv, 0),
    final_intensity = if_else(is.finite(final_intensity), final_intensity, 0),
    
    # Stochastic Draw
    intensity_draw = final_intensity + rnorm(n(), mean = 0, sd = final_cv),
    intensity_draw = pmax(intensity_draw, 0),
    
    # Renormalize to preserve mass balance
    sum_draw = sum(intensity_draw, na.rm = TRUE),
    adj_normalized_intensity = if_else(sum_draw > 0, intensity_draw / sum_draw, 1/12),
    
    # Distribute annual total
    monthly_deforest_m2 = primary_deforest_m2 * adj_normalized_intensity
  ) %>%
  ungroup() %>%
  dplyr::select(-mean_intensity, -final_intensity, -final_cv, -intensity_draw, -sum_draw)
paste0(round(mean(prim_allocated$has_data) * 100, 1), " %")

# Check balance (annual primary_deforest_m2 should equal sum(monthly_deforest_m2))
verification <- prim_allocated %>%
  group_by(mun_exp, year) %>%
  summarise(
    original_annual = first(primary_deforest_m2),
    sum_monthly = sum(monthly_deforest_m2),
    .groups = "drop"
  ) %>%
  mutate(diff = original_annual - sum_monthly)
summary(verification$diff)

# Double check seasonal profile makes sense
prim_seasonal <- prim_allocated %>%
  group_by(month) %>%
  summarise(total_m2 = sum(monthly_deforest_m2, na.rm = TRUE), .groups = "drop")
ggplot(prim_seasonal, aes(x = factor(month), y = total_m2, group = 1)) +
  # Area fill helps visualize the 'volume' of clearing throughout the year
  geom_area(fill = "forestgreen", alpha = 0.2) +
  geom_line(color = "forestgreen", linewidth = 1.2) +
  geom_point(color = "forestgreen", size = 2) +
  # Convert numeric months (1-12) to labels (Jan-Dec)
  scale_x_discrete(labels = month.abb) + 
  theme_minimal() +
  labs(
    title = "Monthly Seasonality Profile: Primary Deforestation",
    x = "Month",
    y = "Total Primary Deforestation (m2)"
  ) +
  theme(
    panel.grid.minor = element_blank(),
    axis.title.x = element_blank(),
    plot.title = element_text(face = "bold")
  )

# Secondary deforest allocation
annual_defo_expanded_sec <- annual_defo %>%
  mutate(month = list(1:12)) %>% 
  unnest(month)
global_sec_fallback <- global_sec_intensity %>%
  dplyr::select(month, mean_intensity)
# Calculate a single global average CV to use when a municipality has NO data
global_avg_cv <- mean(results_age_not0$cv_scaled, na.rm = TRUE)
# 2. JOIN AND STOCHASTICALLY ALLOCATE
sec_allocated <- annual_defo_expanded_sec %>%
  left_join(results_age_not0, by = c("mun_exp", "month")) %>%
  left_join(global_sec_fallback, by = "month") %>% 
  group_by(mun_exp, year) %>%
  mutate(
    has_data = sum(!is.na(normalized_intensity)) > 0,
    
    final_intensity = if_else(has_data, 
                              coalesce(normalized_intensity, 0), 
                              mean_intensity),
    
    # Use the pre-calculated global_avg_cv instead of a grouped mean
    final_cv = if_else(has_data, 
                       coalesce(cv_scaled, 0), 
                       global_avg_cv),
    
    # Ensure final_cv is never NA or negative before passing to rnorm
    final_cv = coalesce(final_cv, 0),
    
    # Generate the random variation
    intensity_draw = final_intensity + rnorm(n(), mean = 0, sd = final_cv),
    intensity_draw = pmax(intensity_draw, 0),
    
    sum_draw = sum(intensity_draw, na.rm = TRUE),
    adj_normalized_intensity = if_else(sum_draw > 0, intensity_draw / sum_draw, 1/12),
    
    secondary_deforest_m2_adj = secondary_deforest_m2 * adj_normalized_intensity
  ) %>%
  ungroup() %>%
  dplyr::select(-mean_intensity, -final_intensity, -final_cv, -intensity_draw, -sum_draw)
paste0(round(mean(sec_allocated$has_data) * 100, 1), " %")

# Verify balance
verification_sec <- sec_allocated %>%
  group_by(mun_exp, year) %>%
  summarise(
    original_annual = first(secondary_deforest_m2),
    sum_monthly = sum(secondary_deforest_m2_adj, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(diff = original_annual - sum_monthly)
print("Secondary Deforestation Mass Balance Summary:")
summary(verification_sec$diff)

# Double check seasonal profile
sec_seasonal <- sec_allocated %>%
  group_by(month) %>%
  summarise(total_m2 = sum(secondary_deforest_m2_adj, na.rm = TRUE), .groups = "drop")
ggplot(sec_seasonal, aes(x = factor(month), y = total_m2, group = 1)) +
  geom_area(fill = "steelblue", alpha = 0.2) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "steelblue", size = 2) +
  scale_x_discrete(labels = month.abb) + 
  theme_minimal() +
  labs(
    title = "Seasonal Profile: Secondary Deforestation",
    subtitle = "Aggregated monthly totals for secondary forest clearing",
    x = "Month",
    y = "Total Secondary Deforestation (m2)"
  )

# Write results
fwrite(prim_allocated, '~/Desktop/Emily/prim_allocated.csv')
fwrite(sec_allocated, '~/Desktop/Emily/sec_allocated.csv')





