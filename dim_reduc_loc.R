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

# Ensure you have a truly unique ID combining Municipality and Locality code
locs_sf$unique_id <- paste0(locs_sf$MUN_IBGE, "_", locs_sf$CD_LOCAL)
# (or just: locs_sf$unique_id <- locs_sf$CD_LOCAL if you are certain they are globally unique)

# Clean & Save as points (recommended for GEE to avoid heavy polygon vertex files)
st_write(
  obj = locs_sf, 
  dsn = "~/Desktop/Prediction/locs_sf/locs_sf.shp", 
  delete_layer = TRUE
)

# =================================================================
# NEW: 1 KM GRID & LOCALITY CATEGORIZATION
# =================================================================

# 1. Project locs_sf to EPSG:5880 (meters)
locs_proj <- st_transform(locs_sf, crs = 5880)

# 2. Extract X and Y coordinates in meters
coords <- st_coordinates(locs_proj)

grid_size <- 1000

# 3. Mathematically bin coordinates into 1000m (1km) grid cells
# This floors each coordinate to the nearest 1000m grid origin
grid_x <- floor(coords[, "X"] / grid_size) * grid_size
grid_y <- floor(coords[, "Y"] / grid_size) * grid_size

# 4. Create a unique grid ID based on these coordinates
locs_proj$grid_id <- paste0("grid_X", grid_x, "_Y", grid_y)

# If you still need an sf object with the grid categorization:
locs_with_grid <- locs_proj

# Quick summary of how many localities fall into each 1km grid cell
grid_summary <- locs_proj %>%
  st_drop_geometry() %>%
  group_by(grid_id) %>%
  summarise(n_localities = n())
length(which(grid_summary$n_localities != 1))
nrow(grid_summary)


# =================================================================
# Clean & Save
# =================================================================
# Optionally save your gridded objects too:
st_write(
  obj = locs_with_grid, 
  dsn = "~/Desktop/Prediction/locs_sf/locs_with_grid.shp", 
  delete_layer = TRUE
)


