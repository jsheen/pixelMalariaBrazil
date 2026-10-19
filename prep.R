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

# Find unique combinations in locality data

## This one keeps the blanks
unique_combos_locs <- locs %>%
  # 1. Filter out rows where BOTH latitude and longitude are blank or NA
  filter(!(LATITUDE %in% c(NA) & LONGITUD %in% c(NA))) %>%

  # 2. Flag the remaining rows (0s, partial NAs, or valid)
  mutate(
    coord_status = case_when(
      LATITUDE %in% c('') & LONGITUD %in% c('') ~ "Blank",
      is.na(LATITUDE) | is.na(LONGITUD) ~ "NA",
      LATITUDE %in% c(0, "0") | LONGITUD %in% c(0, "0") ~ "Zero",
      TRUE ~ "Valid"
    )
  ) %>%

  # 3. Keep unique combinations
  distinct(CD_LOCAL, MUN_IBGE, coord_status, LATITUDE, LONGITUD)
# Check the new row count
nrow(unique_combos_locs)
length(which(unique_combos_locs$coord_status == 'Valid')) # 16,036
length(which(unique_combos_locs$coord_status == 'Blank')) # 362,444
length(which(unique_combos_locs$coord_status == 'Zero')) # 158,408
length(which(unique_combos_locs$coord_status == 'Valid')) + length(which(unique_combos_locs$coord_status == 'Blank')) + length(which(unique_combos_locs$coord_status == 'Zero'))

# This is what we run for shape file
unique_combos_locs <- locs %>%
  filter(!LATITUDE %in% c(0, "0", ""), !LONGITUD %in% c(0, "0", "")) %>%
  distinct(CD_LOCAL, MUN_IBGE)
nrow(unique_combos_locs) # 16,000

# Find unique combinations in case data
case_data_unique_locs <- case_data_cases %>%
  filter(!is.na(LOC_INFE), !is.na(MUN_INFE)) %>%
  distinct(LOC_INFE, MUN_INFE)
nrow(case_data_unique_locs) # 50,000

## Subset case data localities to look only from 2020 onward and some threshold number of cases in the locality
threshold_cases <- 1
threshold_year <- 2020
case_data_unique_locs_recent <- case_data_cases %>%
  filter(!is.na(LOC_INFE), !is.na(MUN_INFE), year >= threshold_year) %>%
  count(LOC_INFE, MUN_INFE) %>%
  filter(n >= threshold_cases) %>%
  dplyr::select(LOC_INFE, MUN_INFE) # Keeps only the two location columns
nrow(case_data_unique_locs_recent) # 16,749

# How many localities in locality file not found in case data?
# ## Keeps those of the left table that do not exist in the right table
# unaccounted_locs <- unique_combos_locs %>%
#   anti_join(
#     case_data_unique_locs_recent,
#     by = c("CD_LOCAL"="LOC_INFE", "MUN_IBGE"="MUN_INFE")
#   )
# nrow(unaccounted_locs) # ~7,000

# for each element of case_data_unique_locs_recent, to show whether there is 
# a corresponding combo in unique_combos_locs, and then if there is, whether the 
# coord_status in unique_combos_locs is Valid, Zero, or Blank
# Start with the recent cases and join the master locality list to it
cases_with_loc_status <- case_data_unique_locs_recent %>%
  left_join(
    unique_combos_locs, 
    by = c("LOC_INFE" = "CD_LOCAL", "MUN_INFE" = "MUN_IBGE")
  ) %>%
  # Replace the NAs created by non-matches with a clear label
  mutate(
    coord_status = ifelse(is.na(coord_status), "Not Found in Locality Data", coord_status)
  )

# 1. Check the total row count (it should perfectly match nrow(case_data_unique_locs_recent))
nrow(cases_with_loc_status)
nrow(case_data_unique_locs_recent)

# 2. See the breakdown of how many cases have valid coordinates, 0s, blanks, or are totally missing
table(cases_with_loc_status$coord_status)

# 3. Create subsets if you want to inspect them
cases_valid <- cases_with_loc_status %>% filter(coord_status == "Valid")
cases_zeros <- cases_with_loc_status %>% filter(coord_status == "Zero")
cases_blanks_missing <- cases_with_loc_status %>% filter(coord_status == "Blank" | coord_status == "Not Found in Locality Data")

write.csv(cases_zeros, '~/Desktop/Prediction/unaccounted_locs/zeros.csv', row.names=F)
write.csv(cases_blanks_missing, '~/Desktop/Prediction/unaccounted_locs/blanks.csv', row.names=F)

# Create a subset for Amazonas
cases_zeros_amazonas <- cases_zeros %>%
  filter(substr(as.character(MUN_INFE), 1, 2) == "13")
cases_blanks_amazonas <- cases_blanks_missing %>%
  filter(substr(as.character(MUN_INFE), 1, 2) == "13")
write.csv(cases_zeros_amazonas, '~/Desktop/Prediction/unaccounted_locs/zeros_amazonas.csv', row.names=F)
write.csv(cases_blanks_amazonas, '~/Desktop/Prediction/unaccounted_locs/blanks_amazonas.csv', row.names=F)

# Look at accounted
# accounted_locs <- unique_combos_locs %>%
#   semi_join(
#     case_data_unique_locs_recent, 
#     by = c("CD_LOCAL" = "LOC_INFE", "MUN_IBGE" = "MUN_INFE")
#   )
# nrow(accounted_locs) # 8,429

# Fixed down to here -----------------------------------------------------------

# How many of the combinations in cases captured in localities
matches <- case_data_unique_locs %>%
  semi_join(
    unique_combos_locs, 
    by = c("LOC_INFE" = "CD_LOCAL", "MUN_INFE" = "MUN_IBGE")
  ) %>%
  nrow()
matches
matches / nrow(case_data_unique_locs)

matches_recent <- case_data_unique_locs_recent %>%
  semi_join(
    unique_combos_locs, 
    by = c("LOC_INFE" = "CD_LOCAL", "MUN_INFE" = "MUN_IBGE")
  )
nrow(matches_recent)
nrow(matches_recent) / nrow(case_data_unique_locs_recent)

# Make a map of the municipalities that contain localities found in cases but not in locality
all_muni <- st_read("~/secVegDefo/data/muni_mun_exp/muni_mun_exp.shp")
unaccounted_cases <- case_data_unique_locs_recent %>%
  anti_join(
    unique_combos_locs, 
    by = c("LOC_INFE" = "CD_LOCAL", "MUN_INFE" = "MUN_IBGE")
  )
muni_counts <- unaccounted_cases %>%
  group_by(MUN_INFE) %>%
  summarize(unaccounted_count = n())
legal_amazon_prefixes <- c("11", "12", "13", "14", "15", "16", "17", "21", "51")
muni_counts$MUN_INFE <- as.character(muni_counts$MUN_INFE)
muni_map_data <- all_muni %>%
  # Filter shapefile for Legal Amazon municipalities (adjust 'code_muni' to your shapefile's column name)
  filter(substr(as.character(mun_exp), 1, 2) %in% legal_amazon_prefixes) %>%
  # Join the unaccounted counts
  left_join(muni_counts, by = c("mun_exp" = "MUN_INFE"))
unaccounted_map <- ggplot(muni_map_data) +
  geom_sf(aes(fill = unaccounted_count), color = "white", linewidth = 0.1) +
  scale_fill_viridis_c(
    option = "plasma", 
    na.value = "grey90", 
    trans = "log10",
    name = "Unaccounted\nLocalities"
  ) +
  theme_minimal() +
  labs(
    title = "Unaccounted localities, with at least 1 case, by municipality (2020-2026)",
    #subtitle = "Legal Amazon, Brazil",
    caption = "Grey areas indicate 0 unaccounted localities or never had case"
  ) +
  theme(
    plot.title = element_text(face = "bold", size = 14),
    axis.text = element_blank(),
    axis.ticks = element_blank()
  )
unaccounted_map

# Look at percentage of cases retaind and lost
n_missing_cases <- case_data_cases[which(case_data_cases$year >= 2020),] %>%
  semi_join(
    unaccounted_cases, 
    by = c("LOC_INFE", "MUN_INFE")
  ) %>%
  nrow()
n_missing_cases
1 - (n_missing_cases / nrow(case_data_cases[which(case_data_cases$year >= 2020),]))
# Roughly 79% of cases are accounted for with these 8,429 localities

# Save plot
ggsave(filename = "~/Desktop/Prediction/unaccounted_locs_map.pdf", 
       plot = unaccounted_map, 
       width = 15, 
       height = 15, 
       bg = "white")

# Plot which municipalities are missing cases ----------------------------------
# Filter raw cases and keep only those belonging to unaccounted locations
case_data_cases %>%
  filter(!is.na(LOC_INFE), !is.na(MUN_INFE), year >= 2020) %>%
  nrow()
lost_cases_df <- case_data_cases %>%
  filter(!is.na(LOC_INFE), !is.na(MUN_INFE), year >= 2020) %>%
  semi_join(unaccounted_cases, by = c("LOC_INFE", "MUN_INFE"))
muni_lost_counts <- lost_cases_df %>%
  group_by(MUN_INFE) %>%
  summarize(lost_case_count = n())
legal_amazon_prefixes <- c("11", "12", "13", "14", "15", "16", "17", "21", "51")
muni_lost_counts$MUN_INFE <- as.character(muni_lost_counts$MUN_INFE)
muni_map_lost <- all_muni %>%
  filter(substr(as.character(mun_exp), 1, 2) %in% legal_amazon_prefixes) %>%
  left_join(muni_lost_counts, by = c("mun_exp" = "MUN_INFE"))
unaccounted_cases_map <- ggplot(muni_map_lost) +
  geom_sf(aes(fill = lost_case_count), color = "white", linewidth = 0.1) +
  scale_fill_viridis_c(
    option = "rocket",       # A distinct color palette for lost/missing counts
    trans = "log10",    # Handles 0 cases smoothly without turning them to NA
    na.value = "grey90", 
    name = "Lost Cases\n(Count)"
  ) +
  theme_minimal() +
  labs(
    title = "Number of unaccounted cases by municipality (2020-2026)",
    #subtitle = "Legal Amazon, Brazil (Municipal Level)",
    caption = "Grey areas indicate 0 cases or never had case"
  ) +
  theme(
    plot.title = element_text(face = "bold", size = 13),
    axis.text = element_blank(),
    axis.ticks = element_blank()
  )

ggsave(filename = "~/Desktop/Prediction/unaccounted_cases_map.pdf", 
       plot = unaccounted_cases_map, 
       width = 15, 
       height = 15, 
       bg = "white")

# Perform a tesselation of the locality points so far --------------------------
library(ggplot2)
library(sf)
library(rnaturalearth)

# 1. Fetch the spatial data for Brazil
brazil_states <- ne_states(country = "Brazil", returnclass = "sf")

# 2. Convert your dataframe 'locs' into a spatial object
# crs = 4326 is the standard coordinate reference system for GPS Long/Lat data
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

# 3. Plot the map using geom_sf() for BOTH layers
ggplot() +
  # Draw the Brazil map with state boundaries
  geom_sf(data = brazil_states, fill = "gray95", color = "gray50") +

  # Overlay your new spatial points layer
  geom_sf(data = locs_sf, color = "red", size = 0.001, alpha = 0.7) +

  # Make the map look clean
  theme_minimal() +
  labs(title = "Locations in Brazil",
       x = "Longitude",
       y = "Latitude")

# Perform tesselation
# Install geobr if you haven't yet: install.packages("geobr")

all_muni <- st_read("~/secVegDefo/data/muni_mun_exp/muni_mun_exp.shp")

library(ggplot2)
library(sf)
library(geobr)
library(rnaturalearth)

# 1. GET & PROJECT BOUNDARIES
# Fetch Brazil states via rnaturalearth and project to meters (EPSG: 5880)
brazil_states <- ne_states(country = "Brazil", returnclass = "sf")
states_proj <- st_transform(brazil_states, crs = 5880)

# Fetch the Amazon boundary
amazon_proj <- st_transform(read_amazon(year = 2012, showProgress = FALSE), crs = 5880)

# Project your existing municipality object
all_muni_proj <- st_transform(all_muni, crs = 5880)

# 2. CLIP BOUNDARIES TO THE LEGAL AMAZON
amazon_states <- st_intersection(states_proj, amazon_proj)
amazon_munis  <- st_intersection(all_muni_proj, amazon_proj)

# 3. FILTER POINTS TO THE AMAZON
locs_proj   <- st_transform(locs_sf, crs = 5880)
locs_amazon <- st_intersection(locs_proj, amazon_proj)

# 4. PERFORM TESSELLATION
voronoi_geom    <- st_voronoi(st_union(locs_amazon))
voronoi_sf      <- st_as_sf(st_cast(voronoi_geom))
voronoi_clipped <- st_intersection(voronoi_sf, amazon_proj)

# 5. PLOT EVERYTHING
# 1. BUILD THE PLOT AND SAVE IT TO AN OBJECT
my_map <- ggplot() +
  # Layer 1: Clipped Voronoi polygons
  geom_sf(data = voronoi_clipped, fill = "lightblue", color = "gray80",
          alpha = 0.4, linewidth = 0.2) +

  # Layer 2: Municipalities
  geom_sf(data = amazon_munis, fill = NA, color = "gray40",
          linewidth = 0.3) +

  # Layer 3: State lines from rnaturalearth (Bold black lines)
  geom_sf(data = amazon_states, fill = NA, color = "black",
          linewidth = 0.8) +

  # Layer 4: Points
  geom_sf(data = locs_amazon, color = "red", size = 0.3, alpha = 0.7) +

  theme_minimal() +
  theme(panel.grid.major = element_blank(),
        panel.grid.minor = element_blank()) +
  labs(title = "Voronoi Tessellation of the Legal Amazon",
       #subtitle = "Overlaid with Municipal and State Boundaries",
       x = "", y = "")
my_map

# 2. EXPORT THE PLOT AS A PDF
# The .pdf extension automatically tells R to use the vector PDF engine
ggsave(filename = "~/Desktop/Prediction/amazon_tessellation.pdf",
       plot = my_map,
       width = 15,       # Width in inches (make it large for dense data)
       height = 15,      # Height in inches
       bg = "white")     # Ensures the background is white, not transparent

# Each point has a unique polygon and it is such that each point is closer to
# that polygon's seed point than to any other polygon's seed point


# Here it is with a buffer -----------------------------------------------------
library(ggplot2)
library(sf)
library(geobr)
library(rnaturalearth)

# 1. GET & PROJECT BOUNDARIES (EPSG: 5880 for meters)
library(geobr)
library(sf)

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

# 2. PROJECT POINTS & CREATE 5KM BUFFERS
# dist = 5000 means a 5,000 meter (5 km) radius circle around each point
locs_proj <- st_transform(locs_sf, crs = 5880)
locs_amazon <- st_intersection(locs_proj, amazon_proj)
locs_buffers <- st_buffer(locs_amazon, dist = 7000)

# 3. BUILD THE MAP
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
  geom_sf(data = locs_amazon, color = "red", size = 0.3, alpha = 0.6) +
  
  # Clean styling
  theme_minimal() +
  theme(panel.grid.major = element_blank(),
        panel.grid.minor = element_blank()) +
  labs(title = "10-Kilometer Buffers (approx. 90 football fields length)",
       #subtitle = "Legal Amazon Region with State Boundaries",
       x = "", y = "")

# 4. VIEW OR SAVE AS A VECTOR PDF
# print(buffer_map) # Run this to view it in RStudio

ggsave(filename = "~/Desktop/Prediction/amazon_buffers.pdf", 
       plot = buffer_map, 
       width = 15, 
       height = 15, 
       bg = "white")


# See what average size is of locality shape file
loc_shp_with_shapes <- st_read('~/malaria/weekly/code/loc/loc_data/Localidade_29072025/Localidade_29072025.shp')
library(sf)
library(dplyr)

# 1. Ensure your locality shapefile is in the same meter projection (EPSG: 5880)
loc_shp_proj <- st_transform(loc_shp_with_shapes, crs = 5880)

# 2. Calculate the area of each polygon in square meters
# st_area() automatically computes the true planar area because it's projected in meters
loc_shp_proj$area_m2 <- as.numeric(st_area(loc_shp_proj))

# 3. Calculate the "Equivalent Circular Radius" (in kilometers)
# Formula: r = sqrt(Area / pi)
loc_shp_proj$equiv_radius_km <- sqrt(loc_shp_proj$area_m2 / pi) / 1000

# 4. View summary statistics of your actual localities' radii
summary(loc_shp_proj$equiv_radius_km)

# So the buffer should be very good at encapsulating the locality itself, as well
# as the deforestation happening surrounding that locality.

# Can also inform by how local malaria prediction is from the literature.

# Population and deforestation layers ------------------------------------------
# --- Add this code after your existing "See what average size is..." section ---

# 1. Install and load necessary libraries for raster handling and ggplot integration
# If you haven't installed 'terra' and 'tidyterra', uncomment and run:
# install.packages(c("terra", "tidyterra", "ggnewscale")) 
library(terra)
library(tidyterra) # Connects terra objects to ggplot2

# Ensure your required vector data objects from the previous script sections are available:
# amazon_proj (The Legal Amazon boundary shapefile, projected to EPSG: 5880)
# locs_amazon (The locality points within the Amazon, projected to EPSG: 5880)
# locs_buffers (The 10km radius buffers around the points, projected to EPSG: 5880)
# amazon_munis (Municipalities within the Amazon boundary, projected to EPSG: 5880)

# Path configurations for your local files (UPDATE THESE PATHS TO YOUR ACTUAL TIF LOCATIONS!)
pop_tif_path <- "~/Desktop/Prediction/pop.tif"     # Replace with your actual WorldPop TIF path
prodes_tif_path <- "~/Desktop/Prediction/prodes.tif" # Replace with your actual PRODES TIF path

# 2. RASTER PROCESSING FUNCTION 
# This standardizes the loading, cropping/masking to the Legal Amazon, 
# and projecting the raster data to match your vector CRS (EPSG: 5880).
process_raster_to_amazon <- function(raster_path, target_boundary_5880) {
  message(paste("Loading and processing raster:", basename(raster_path)))
  
  # Load raster
  r <- rast(raster_path)
  
  # Step A: Transform the Amazon boundary (EPSG:5880) to the raster's native 
  # coordinate system (likely WGS84 - EPSG:4326 for WorldPop) so we can crop accurately.
  boundary_native <- st_transform(target_boundary_5880, crs(r))
  
  # Step B: Crop the raster to the bounding box of the Amazon and mask 
  # the values outside the Amazon boundary to NA. This keeps file sizes manageable.
  r_cropped <- crop(r, vect(boundary_native), mask = TRUE)
  
  # Step C: Project the cropped raster data to your study area CRS (EPSG:5880) 
  # so it overlays perfectly with your other layers.
  message(paste("Projecting raster to EPSG:5880... (this might take a few minutes)"))
  r_projected <- project(r_cropped, "EPSG:5880")
  
  return(r_projected)
}

process_raster_native <- function(raster_path, target_boundary_5880, is_prodes = FALSE) {
  message(paste("Loading raster:", basename(raster_path)))
  r <- rast(raster_path)
  
  # Transform vector to the raster's native CRS (Takes 0.01 seconds)
  boundary_native <- st_transform(target_boundary_5880, crs(r))
  
  message("Cropping to bounding box...")
  r_cropped <- crop(r, vect(boundary_native))
  
  if (is_prodes) {
    message("Aggregating PRODES 30m to ~1km...")
    r_cropped <- aggregate(r_cropped, fact = 33, fun = "max", 
                           cores = parallel::detectCores() - 1) 
  }
  
  message("Masking exact Amazon boundaries...")
  r_final <- mask(r_cropped, vect(boundary_native))
  
  # Return WITHOUT projecting
  return(r_final)
}

# 3. Process the rasters
# Assuming the TIF files exist. Use file.exists check for safety.
message("\n--- Preparing Map 1: Population Heatmap ---")
if (file.exists(pop_tif_path)) {
  pop_amazon_proj <- process_raster_to_amazon(pop_tif_path, amazon_proj)
  # Rename the layer for the legend
  names(pop_amazon_proj) <- "population" 
} else {
  stop(paste("Error: pop.tif not found at path:", pop_tif_path))
}

# Write the processed pop raster
processed_pop_path <- "~/Desktop/Prediction/pop_amazon_processed.tif"
writeRaster(pop_amazon_proj, filename = processed_pop_path, overwrite = TRUE)
message(paste("Saved processed raster to:", processed_pop_path))

# 4. PLOT 1: AMAZON BUFFERS + POPULATION HEATMAP
# Variation of the original buffer_map, moving population as the base layer.
message("\nCreating Population Map with Buffers...")
map_pop_with_buffers <- ggplot() +
  
  # Layer 1 (Base): Pixel-level Population Heatmap
  # geom_spatraster natively handles terra SpatRasters in ggplot
  geom_spatraster(data = pop_amazon_proj, aes(fill = population)) +
  # Apply log10 transform for population density (highly skewed data)
  # and use a distinct color palette (like magma).
  scale_fill_viridis_c(
    option = "magma", 
    na.value = "transparent",
    trans = "log10", 
    name = "Population\n(log10 density)"
  ) +
  
  # Layer 2: Legal Amazon base boundary
  # We change fill to NA (no fill) so the population map shows through, 
  # acting as a main border.
  geom_sf(data = amazon_proj, fill = NA, color = "white", linewidth = 0.5) +
  
  # Layer 3: Circular 10km Buffers (Outlines only)
  # Changed fill to NA and keep thin outlines to overlay on the heatmap.
  #geom_sf(data = locs_buffers, fill = NA, color = "blue", linewidth = 0.3) +
  
  # Layer 4: Municipalities (Outlines)
  geom_sf(data = amazon_munis, fill = NA, color = "gray40", linewidth = 0.3) +
  
  # Layer 5: Original locality points
  geom_sf(data = locs_amazon, color = "blue", size = 0.5, alpha = 0.7) +
  
  # Standard styling from your previous maps
  theme_minimal() +
  theme(panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", size = 14)) +
  labs(title = "Pixel-Level Population Density with 10km Locality Buffers",
       x = "", y = "")

# SAVE PLOT 1 (as PNG recommended for rasters, high DPI)
ggsave(filename = "~/Desktop/Prediction/amazon_pop_map_with_buffers.png", 
       plot = map_pop_with_buffers, 
       width = 15, height = 15, dpi = 300, bg = "white")

message("\n--- Preparing Map 2: Deforestation Heatmap ---")
if (file.exists(prodes_tif_path)) {
  prodes_amazon_native <- process_raster_native(prodes_tif_path, amazon_proj)
  # Rename the layer for the legend
  names(prodes_amazon_native) <- "deforestation" 
} else {
  stop(paste("Error: prodes.tif not found at path:", prodes_tif_path))
}
# Process the raster (this will now be extremely fast)
prodes_amazon_native <- process_raster_native(prodes_tif_path, amazon_proj, is_prodes = TRUE)
names(prodes_amazon_native) <- "deforestation"

# Write the processed defo raster
processed_defo_path <- "~/Desktop/Prediction/defo_amazon_processed.tif"
writeRaster(prodes_amazon_native, filename = processed_defo_path, overwrite = TRUE)
message(paste("Saved processed raster to:", processed_defo_path))

# Build the map in EPSG:4326 (WGS84)
map_defo_fast <- ggplot() +
  
  # Base Layer: Native Raster
  geom_spatraster(data = prodes_amazon_native, aes(fill = deforestation)) +
  scale_fill_gradient(low = "transparent", high = "red", na.value = "transparent") +
  
  # Vector Layers: Project them to 4326 on the fly
  geom_sf(data = st_transform(amazon_proj, 4326), 
          fill = NA, color = "white", linewidth = 0.5) +
  
  geom_sf(data = st_transform(locs_buffers, 4326), 
          fill = NA, color = "blue", linewidth = 0.3) +
  
  geom_sf(data = st_transform(amazon_munis, 4326), 
          fill = NA, color = "gray40", linewidth = 0.3) +
  
  #geom_sf(data = st_transform(locs_amazon, 4326), 
  #        color = "red", size = 0.5, alpha = 0.7) +
  
  theme_minimal() +
  theme(panel.grid.major = element_blank(), panel.grid.minor = element_blank()) +
  labs(title = "Deforestation Layer with 10km Locality Buffers", x = "", y = "")

# Save the plot
ggsave(filename = "~/Desktop/Prediction/amazon_deforestation_fast.png", 
       plot = map_defo_fast, width = 15, height = 15, dpi = 300, bg = "white")


# 3) Vivax API -----------------------------------------------------------------
# 1. Load the manually downloaded TIF
# Update this path to wherever you saved the downloaded file!
api_tif_path <- "~/Desktop/Prediction/vivax2019.tiff"
api_terra <- rast(api_tif_path)

# 2. Transform the Amazon boundary to perfectly match the MAP CRS
amazon_native_crs <- st_transform(amazon_proj, crs(api_terra))

# 3. Crop and Mask locally
message("Cropping MAP data to the Legal Amazon...")
api_amazon <- crop(api_terra, vect(amazon_native_crs))
api_amazon <- mask(api_amazon, vect(amazon_native_crs))

api_amazon <- api_amazon[[1]]

# 1. Create a blank spatial grid matching the full Legal Amazon bounding box
amazon_blank <- rast(ext(vect(amazon_native_crs)), 
                     resolution = res(api_amazon), 
                     crs = crs(api_amazon))

# 2. "Rasterize" the Amazon polygon by filling its exact shape with 0s
amazon_zeros <- rasterize(vect(amazon_native_crs), amazon_blank, field = 0)

# 3. Merge the MAP data ON TOP of the zeros. 
# (Where MAP has data, it keeps it. Where MAP is missing/NA, it takes the 0).
api_amazon_merged <- merge(api_amazon, amazon_zeros)

# 4. Mask it to perfectly snap the outer edges to the Amazon boundary
api_amazon_final <- mask(api_amazon_merged, vect(amazon_native_crs))

# 5. Rename for ggplot
names(api_amazon_final) <- "incidence"



# 5. Build the Plot (Exactly as before!)
map_api_fast <- ggplot() +
  
  # Layer 1: MAP Incidence Raster
  geom_spatraster(data = api_amazon, aes(fill = incidence)) +
  # Using 'inferno' palette. Yellow/White = High incidence, Black/Dark Purple = Low
  scale_fill_viridis_c(
    option = "inferno", 
    na.value = "transparent",
    trans = "log1p", # Handles the heavy skew of malaria cases smoothly
    name = "P. vivax Incidence\n(Cases per 1000\nLog Scale)"
  ) +
  
  # Layer 2: Legal Amazon boundary
  geom_sf(data = amazon_native_crs, 
          fill = NA, color = "white", linewidth = 0.5) +
  
  # Layer 3: 10km Locality Buffers 
  #geom_sf(data = st_transform(locs_buffers, crs(api_terra)), 
  #        fill = NA, color = "deepskyblue", linewidth = 0.3) +
  
  # Layer 4: Municipalities
  geom_sf(data = st_transform(amazon_munis, crs(api_terra)), 
          fill = NA, color = "gray40", linewidth = 0.3) +
  
  # Layer 5: Locality points
  geom_sf(data = st_transform(locs_amazon, crs(api_terra)), 
          color = "green", size = 0.5, alpha = 0.8) +
  
  theme_minimal() +
  theme(
    panel.grid.major = element_blank(), 
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold", size = 14)
  ) +
  labs(title = "Malaria (P. vivax) Incidence with 10km Locality Buffers",
       caption = "Data Source: Malaria Atlas Project (MAP)",
       x = "", y = "")

# Save the plot
ggsave(filename = "~/Desktop/Prediction/amazon_malaria_api_fast.png", 
       plot = map_api_fast, 
       width = 15, height = 15, 
       dpi = 300, bg = "white")
