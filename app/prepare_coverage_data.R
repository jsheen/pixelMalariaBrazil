# =================================================================
# Builds app/data/coverage.js for the "Coverage" tab of app/index.html:
# what share of a year's SIVEP-Malaria cases fall in the localities the models cover, why the rest don't,
# and how large the localities are (inhabitants and buildings, from the SIVEP locality registry).
#
#   Rscript app/prepare_coverage_data.R [year]          (default: the hold-out year in app_data.js)
#
# Cases as in pipeline/build_cases.R: positive exams, no cure-verification slides, month of notification,
# locality of infection. Only summaries go to the page (by category, state and size bin), no locality rows,
# so the same file is used by the public page.
# =================================================================
suppressPackageStartupMessages({ library(data.table); library(jsonlite); library(sf) })
root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))), ".."))
sec <- path.expand("~/pixelMalariaBrazil_secrets")
args <- commandArgs(trailingOnly = TRUE)
ad_txt <- readLines(file.path(root, "app/data/app_data.js"), warn = FALSE)
yr <- if (length(args)) as.integer(args[1]) else
  as.integer(regmatches(paste(ad_txt, collapse = ""), regexpr('(?<="years":\\{")[0-9]{4}', paste(ad_txt, collapse = ""), perl = TRUE)))
f <- file.path(sec, "sivep", sprintf("NOTI%02d_SIVEP.csv", yr %% 100))
if (!file.exists(f)) stop("Missing ", f)

# ---- cases ------------------------------------------------------------------------------------------
x <- fread(f, colClasses = "character", select = c("DT_NOTIF", "MUN_INFE", "LOC_INFE", "PAIS_INF", "RES_EXAM", "ID_LVC "))
setnames(x, trimws(names(x)))
x <- x[RES_EXAM != "1" & trimws(ID_LVC) != "1" & year(as.IDate(DT_NOTIF, format = "%d/%m/%Y")) == yr]
x[, uid := fifelse(MUN_INFE != "" & LOC_INFE != "", paste0(MUN_INFE, "_", suppressWarnings(as.integer(LOC_INFE))), NA_character_)]

app_ids <- fread(file.path(sec, "app_locality_codes.csv"), colClasses = list(character = "unique_id"))$unique_id
model_ids <- unique(fread(file.path(sec, "twokm/merged.csv"), select = "unique_id", colClasses = "character")$unique_id)
reg <- fread(file.path(sec, "shapefile/LOCAINF.csv"), colClasses = "character", encoding = "Latin-1")
reg[, uid := paste0(MUN_IBGE, "_", as.integer(CD_LOCAL))]
reg <- unique(reg, by = "uid")
pts <- as.data.table(st_drop_geometry(st_read(file.path(sec, "shapefile/locs_sf/locs_sf.shp"), quiet = TRUE)))
no_xy <- function(v) is.na(v) | trimws(v) %in% c("", "0")

x[, cat := fcase(
  !(PAIS_INF %in% c("1", "")), "abroad",
  is.na(uid), "no_locality",
  uid %in% app_ids, "app",
  uid %in% model_ids, "model_not_app",
  uid %in% reg[no_xy(LONGITUD) | no_xy(LATITUDE), uid], "no_coords",
  uid %in% pts$unique_id, "mapped_not_model",
  uid %in% reg$uid, "other_registry",
  default = "not_registered")]
labels <- c(app = "In the localities on this page", no_coords = "Locality registered but without coordinates",
            abroad = "Infected outside Brazil", model_not_app = "In the model data, not on this page",
            mapped_not_model = "Mapped, but not in the model data", other_registry = "Registered, other reasons",
            no_locality = "No locality of infection recorded", not_registered = "Locality not in the registry")
tot <- nrow(x)
cats <- x[, .(cases = .N, localities = uniqueN(uid, na.rm = TRUE)), by = cat][order(-cases)]
cats[, label := labels[cat]]

# ---- by state of infection ---------------------------------------------------------------------------
UF <- c("11" = "Rondônia", "12" = "Acre", "13" = "Amazonas", "14" = "Roraima", "15" = "Pará", "16" = "Amapá",
        "17" = "Tocantins", "21" = "Maranhão", "51" = "Mato Grosso")
br <- x[cat != "abroad" & !is.na(uid)][, uf := substr(MUN_INFE, 1, 2)]
br[!uf %in% names(UF), uf := "other"]
st <- br[, .(cases = .N, app = sum(cat == "app"), no_coords = sum(cat == "no_coords")), by = uf][order(-cases)]
st[, name := fifelse(uf == "other", "Other states", UF[uf])]

# ---- kind of place, from the registry name ---------------------------------------------------------
reg[, kind := fcase(grepl("^\\s*ALDEIA", NM_LOCAL), "Village (Aldeia)", grepl("GARIMPO", NM_LOCAL), "Mining camp (Garimpo)",
                    grepl("^\\s*BAIRRO", NM_LOCAL), "Town neighbourhood (Bairro)", default = "Other")]
x[, grp := fifelse(cat == "app", "app", fifelse(cat == "no_coords", "no_coords", NA_character_))]
xr <- merge(x[!is.na(grp), .(cases = .N), by = .(uid, grp)], reg[, .(uid, kind, NU_HABIT, NU_PREDI)], by = "uid", all.x = TRUE)
kinds <- xr[, .(localities = .N, cases = sum(cases)), by = .(grp, kind)]

# ---- size distribution --------------------------------------------------------------------------------
# app localities: every locality on the page (with or without cases this year); without coordinates: those with cases
num <- function(v) suppressWarnings(as.numeric(v))
appL <- merge(data.table(uid = app_ids), pts[, .(uid = unique_id, NU_HABIT, NU_PREDI)], by = "uid", all.x = TRUE)
appL <- merge(appL, x[cat == "app", .(cases = .N), by = uid], by = "uid", all.x = TRUE)[is.na(cases), cases := 0L]
appL <- merge(appL, reg[, .(uid, kind)], by = "uid", all.x = TRUE)
missL <- xr[grp == "no_coords"]
BINS <- list(inh = c(0, 1, 10, 25, 50, 100, 250, 500, 1000, 5000, Inf), bld = c(0, 1, 5, 10, 25, 50, 100, 250, 1000, Inf))
lab_bins <- function(b) vapply(seq_len(length(b) - 1), function(i) {
  lo <- b[i]; hi <- b[i + 1] - 1
  if (lo == 0) "0 / not recorded" else if (is.infinite(hi)) paste0(format(lo, big.mark = ","), "+") else
    if (lo == hi) format(lo) else paste0(format(lo, big.mark = ","), "–", format(hi, big.mark = ","))
}, "")
hist_of <- function(d, col, b) {
  v <- num(d[[col]]); v[is.na(v)] <- 0
  k <- findInterval(v, b, rightmost.closed = TRUE)
  list(localities = tabulate(k, length(b) - 1), cases = vapply(seq_len(length(b) - 1), function(i) sum(d$cases[k == i]), 0))
}
qs <- function(d, col) { v <- num(d[[col]]); v <- v[!is.na(v) & v > 0]
  list(n_recorded = length(v), median = unname(quantile(v, .5)), q10 = unname(quantile(v, .1)), q90 = unname(quantile(v, .9)),
       case_weighted_median = { w <- d$cases[!is.na(num(d[[col]])) & num(d[[col]]) > 0]; o <- order(v); v[o][which(cumsum(w[o]) >= sum(w) / 2)[1]] }) }
size <- lapply(c(inh = "NU_HABIT", bld = "NU_PREDI"), function(col) {
  b <- BINS[[if (col == "NU_HABIT") "inh" else "bld"]]
  list(bins = lab_bins(b),
       app = c(hist_of(appL, col, b), qs(appL, col)),
       app_with_cases = qs(appL[cases > 0], col),
       no_coords = c(hist_of(missL, col, b), qs(missL, col)))
})

# ---- mapped outlines (Localidade_29072025: localities delineated on satellite imagery) -----------------
# Linked by IBGE municipality (first 6 digits of geocodigo) and SIVEP locality code (cod_sivep); several outlines of
# one locality are merged. Area in an equal-area projection (EPSG:5880, as the 2 km circles).
outlines <- NULL
fo <- file.path(sec, "Localidade_29072025/Localidade_29072025.shp")
if (file.exists(fo)) {
  po <- st_make_valid(st_transform(st_read(fo, quiet = TRUE), 5880))
  po$uid <- ifelse(is.na(po$cod_sivep), NA_character_, paste0(substr(po$geocodigo, 1, 6), "_", as.integer(po$cod_sivep)))
  n_poly <- nrow(po); n_nocode <- sum(is.na(po$uid))
  pu <- do.call(rbind, lapply(split(po[!is.na(po$uid), ], po$uid[!is.na(po$uid)]), function(s)
    st_sf(uid = s$uid[1], geometry = st_union(st_geometry(s)))))
  pu$area_km2 <- as.numeric(st_area(pu)) / 1e6
  ou <- as.data.table(st_drop_geometry(pu))
  ou[, grp := fifelse(uid %in% app_ids, "app", fifelse(uid %in% x[cat == "no_coords", uid] | uid %in% reg[no_xy(LONGITUD) | no_xy(LATITUDE), uid], "no_coords", "other"))]
  ou <- merge(ou, x[, .(cases = .N), by = uid], by = "uid", all.x = TRUE)[is.na(cases), cases := 0L]
  # how much of each outline the locality's 2 km circle covers (localities on the page)
  pp <- pu[pu$uid %in% app_ids & pu$uid %in% pts$unique_id, ]
  cen <- st_transform(st_read(file.path(sec, "shapefile/locs_sf/locs_sf.shp"), quiet = TRUE), 5880)
  circ <- st_buffer(cen[match(pp$uid, cen$unique_id), ], 2000)
  inter <- mapply(function(a, b) { i <- st_intersection(a, b); if (length(i)) as.numeric(st_area(i)) else 0 },
                  st_geometry(pp), st_geometry(circ))
  ou[match(pp$uid, uid), in_circle := inter / 1e6 / area_km2]
  OB <- c(0, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 4 * pi, 25, 100, Inf)
  olab <- c("< 0.05", "0.05–0.1", "0.1–0.25", "0.25–0.5", "0.5–1", "1–2.5", "2.5–5", "5–12.6", "12.6–25", "25–100", "100+")
  oh <- function(d) { k <- findInterval(d$area_km2, OB); list(h_localities = tabulate(k, length(OB) - 1),
    h_cases = vapply(seq_len(length(OB) - 1), function(i) sum(d$cases[k == i]), 0)) }
  wmed <- function(v, w) { o <- order(v); if (!sum(w)) NA else v[o][which(cumsum(w[o]) >= sum(w) / 2)[1]] }
  osum <- function(d) list(localities = nrow(d), with_cases = d[cases > 0, .N], cases = sum(d$cases),
    median = median(d$area_km2), q10 = unname(quantile(d$area_km2, .1)), q90 = unname(quantile(d$area_km2, .9)),
    case_weighted_median = wmed(d$area_km2, d$cases), larger_than_circle = mean(d$area_km2 > 4 * pi),
    in_circle_median = if (any(!is.na(d$in_circle))) median(d$in_circle, na.rm = TRUE) else NA,
    in_circle_all = if (any(!is.na(d$in_circle))) mean(d$in_circle >= 0.999, na.rm = TRUE) else NA,
    in_circle_none = if (any(!is.na(d$in_circle))) mean(d$in_circle <= 0.001, na.rm = TRUE) else NA)
  outlines <- list(file = basename(dirname(fo)), polygons = n_poly, no_code = n_nocode, matched = nrow(ou), circle_km2 = 4 * pi,
                   bins = olab, app = c(oh(ou[grp == "app"]), osum(ou[grp == "app"])),
                   no_coords = c(oh(ou[grp == "no_coords"]), osum(ou[grp == "no_coords"])),
                   app_cases_share = sum(ou[grp == "app", cases]) / cats[cat == "app", cases],
                   by_state = ou[grp == "app", .(localities = .N, median = median(area_km2)), by = .(uf = substr(uid, 1, 2))][order(-localities)])
  outlines$by_state[, name := UF[uf]]
}

out <- list(created = format(Sys.time(), "%Y-%m-%d %H:%M"), year = yr, file = basename(f), total = tot,
            app_localities = length(app_ids), app_localities_with_cases = appL[cases > 0, .N],
            cats = cats, states = st, kinds = kinds, size = size, outlines = outlines)
dest <- file.path(root, "app/data/coverage.js")
writeLines(paste0("window.COVERAGE = ", toJSON(out, auto_unbox = TRUE, digits = NA, na = "null"), ";"), dest)
cat(sprintf("%d: %s cases, %.1f%% in the page's localities -> %s\n", yr, format(tot, big.mark = ","),
            100 * cats[cat == "app", cases] / tot, dest))
print(cats[, .(label, cases, pct = round(100 * cases / tot, 1))])
