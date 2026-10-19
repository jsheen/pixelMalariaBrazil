# Libraries
library(dplyr)
library(reshape2)
library(lubridate)
library(zoo)
library(geobr)
library(ggplot2)
library(pscl)
library(sf)
library(caret)
library(MASS)
library(randomForest)
library(dplyr)
library(gridExtra)
library(sdmTMB)
library(pak)
library(data.table)
library(ggspatial)
library(glmmTMB)
library(stringr)
library(readr)
library(rnaturalearth)
set.seed(0)

# Case data
d_1 <- fread('~/malaria/weekly/out/d_1.csv')
case_data <- d_1
case_data_cases <- case_data[which(case_data$case == 1),]
rm(d_1)
rm(case_data)
length(unique(case_data_cases$LOC_INFE))

# Locality data
locs <- read.csv('~/Desktop/Prediction/LOCAINF.csv', sep=';')
nrow(locs)

# This is what we run for shape file
unique_combos_locs <- locs %>%
  filter(!LATITUDE %in% c(0, "0", ""), !LONGITUD %in% c(0, "0", "")) %>%
  distinct(CD_LOCAL, MUN_IBGE)
nrow(unique_combos_locs) # 16,003

# Find unique combinations in case data
threshold_year_all <- 2003
case_data_unique_locs <- case_data_cases %>%
  filter(!is.na(LOC_INFE), !is.na(MUN_INFE), year >= threshold_year_all) %>%
  distinct(LOC_INFE, MUN_INFE)
nrow(case_data_unique_locs) # 50,359

## Subset case data localities to look only from some year onward and some threshold number of cases in the locality
threshold_cases <- 1
threshold_year_recent <- 2020
case_data_unique_locs_recent <- case_data_cases %>%
  filter(!is.na(LOC_INFE), !is.na(MUN_INFE), year >= threshold_year_recent) %>%
  count(LOC_INFE, MUN_INFE) %>%
  filter(n >= threshold_cases) %>%
  dplyr::select(LOC_INFE, MUN_INFE) # Keeps only the two location columns
nrow(case_data_unique_locs_recent) # 50,359 for everything, and from 2020 onward it is 16,749

# Number of case localities that are found in locality file
matches_recent <- case_data_unique_locs_recent %>%
  semi_join(
    unique_combos_locs, 
    by = c("LOC_INFE" = "CD_LOCAL", "MUN_INFE" = "MUN_IBGE")
  )
nrow(matches_recent)
nrow(matches_recent) / nrow(case_data_unique_locs_recent)

# Look at percentage of cases retained and lost
unaccounted_cases <- case_data_unique_locs_recent %>%
  anti_join(
    unique_combos_locs, 
    by = c("LOC_INFE" = "CD_LOCAL", "MUN_INFE" = "MUN_IBGE")
  )
n_missing_cases <- case_data_cases[which(case_data_cases$year >= 2020),] %>%
  semi_join(
    unaccounted_cases, 
    by = c("LOC_INFE", "MUN_INFE")
  ) %>%
  nrow()
n_missing_cases
1 - (n_missing_cases / nrow(case_data_cases[which(case_data_cases$year >= 2020),]))
# Roughly 79% of cases are accounted for with these 8,429 localities

# Create a shape file based on these buffers
# Step 1: Attempt to download the data
amazon_raw <- read_amazon(year = 2012, showProgress = FALSE)
# Step 2: Check if it worked before transforming
if (!is.null(amazon_raw)) {
  # If successful, project to EPSG:5880 (SIRGAS 2000 / Brazil Polyconic)
  amazon_proj <- st_transform(amazon_raw, crs = 5880)
  print("Data successfully downloaded and projected!")
} else {
  # If it failed, print a warning
  warning("Failed to download data. The IPEA server might be down.")
}

# Fetch state lines via rnaturalearth and clip to the Amazon
brazil_states <- ne_states(country = "Brazil", returnclass = "sf")
states_proj <- st_transform(brazil_states, crs = 5880)
amazon_states <- st_intersection(states_proj, amazon_proj)

# Clean locality file
problem_rows <- locs[is.na(locs$LONGITUD) | is.na(locs$LATITUDE), ]
locs$LONGITUD <- as.numeric(gsub(",", ".", locs$LONGITUD))
locs$LATITUDE <- as.numeric(gsub(",", ".", locs$LATITUDE))
locs_clean <- locs[which(!is.na(locs$LONGITUD) &
                           !is.na(locs$LATITUDE) &
                           locs$LONGITUD != '' &
                           locs$LATITUDE != '' &
                           locs$LONGITUD != 0 &
                           locs$LATITUDE != 0),]
locs_map_ready <- subset(locs_clean,
                         LONGITUD >= -74.0 & LONGITUD <= -34.0 &
                           LATITUDE >= -34.0 & LATITUDE <= 6.0)
locs_sf <- st_as_sf(locs_map_ready, coords = c("LONGITUD", "LATITUDE"), crs = 4326)

# dist = 7000 means a 7,000 meter (7 km) radius circle around each point
locs_proj <- st_transform(locs_sf, crs = 5880)
locs_amazon <- st_intersection(locs_proj, amazon_proj)
locs_buffers <- st_buffer(locs_amazon, dist = 7000)
all_muni <- st_read("~/secVegDefo/data/muni_mun_exp/muni_mun_exp.shp")
all_muni_proj <- st_transform(all_muni, crs = 5880)
amazon_munis  <- st_intersection(all_muni_proj, amazon_proj)
buffer_map <- ggplot() +
  # Layer 1: Amazon base background
  geom_sf(data = amazon_proj, fill = "gray95", color = "gray60", linewidth = 0.5) +
  
  # Layer 2: The circular buffers (semi-transparent blue so overlapping areas darken naturally)
  geom_sf(data = locs_buffers, fill = "skyblue", color = "blue", 
          alpha = 0.2, linewidth = 0.1) +
  
  # Layer 2: Municipalities
  geom_sf(data = amazon_munis, fill = NA, color = "gray40", 
          linewidth = 0.3) +
  
  # Layer 3: Bold state boundaries on top
  # geom_sf(data = amazon_states, fill = NA, color = "black", 
  #         linewidth = 0.8) +
  
  # Layer 4: Original locality points
  #geom_sf(data = locs_amazon, color = "red", size = 0.3, alpha = 0.6) +
  
  # Clean styling
  theme_minimal() +
  theme(panel.grid.major = element_blank(),
        panel.grid.minor = element_blank()) +
  labs(title = "7-Kilometer Buffers (approx. 63 football fields length)",
       #subtitle = "Legal Amazon Region with State Boundaries",
       x = "", y = "")
buffer_map

# Create unique unicode
locs_buffers <- locs_buffers %>%
  mutate(unique_id = paste0(MUN_IBGE, "_", CD_LOCAL))

if (nrow(locs_buffers) != length(unique(locs_buffers$unique_id))) {
  stop('Error in unique locality code.')
}
# Export the buffers as a shapefile
st_write(
  obj = locs_buffers, 
  dsn = "~/Desktop/Prediction/locs_buffers_7km/locs_buffers_7km.shp", 
  delete_layer = TRUE
)











