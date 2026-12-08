/**
 * WEEKLY CLIMATE (ERA5-Land) - 2 KM POINT BUFFERS, BY BRAZILIAN EPI WEEK
 * Weekly copy of gee/monthly/climate_era5_monthly.js: same method, epi weeks for months.
 * Epi weeks run Sunday to Saturday; week 1 of epi year Y is the week holding 4 January (52 or 53 weeks).
 * temp_c_weekly_max      = hottest hour of the week (deg C), averaged over the buffer
 * precip_mm_weekly_total = total weekly rainfall depth (mm), averaged over the buffer
 * Uses the DAILY aggregated ERA5-Land collection:
 *   weekly max of daily maxima  = weekly max of hourly temperature
 *   weekly sum of daily totals  = weekly sum of hourly precipitation
 * One task per epi year; each year is one ~106-band image read in a single pass.
 * Output CSVs go to src/data/weekly/1_merge.R (put them in data/predict_twokm/predict_climate_weekly/).
 * 'table' = your POINT asset (localities) with a unique ID column
 */

// --- 1. SETUP ---
var startYear = 2003;           // one year before the weekly history (2004-2024) for lags
var endYear   = 2024;

var staticID     = 'unique_id'; // Your unique ID column
var bufferRadius = 2000;        // 2 km buffer radius in meters

// Buffer each point by 2 km (100 m tolerance is negligible next to ~11 km climate cells)
var buffered = table.map(function(f) {
  return f.buffer(bufferRadius, 100);
});

var era5Daily = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR')
  .select(['temperature_2m_max', 'total_precipitation_sum']);

// Native ERA5-Land grid (~0.1 degree), so values are not resampled
var era5Proj = ee.Image(era5Daily.first()).projection();

function pad2(m) { return (m < 10 ? '0' : '') + m; }

// Epi year Y starts on the Sunday on or before 4 January (client-side dates, UTC)
function epiYearStart(y) {
  var j4 = new Date(Date.UTC(y, 0, 4));
  return new Date(j4.getTime() - j4.getUTCDay() * 86400000);
}
function weeksInYear(y) {
  return Math.round((epiYearStart(y + 1) - epiYearStart(y)) / (7 * 86400000));
}
function weekList(y) {
  var out = [];
  for (var w = 1; w <= weeksInYear(y); w++) out.push(w);
  return out;
}

// --- 2. ONE IMAGE PER EPI YEAR (tmax_WW and precip_WW for each week) ---
function yearImage(year) {
  var y0 = epiYearStart(year);
  return ee.Image.cat(weekList(year).map(function(w) {
    var start = ee.Date(y0.getTime() + (w - 1) * 7 * 86400000);
    var weekCol = era5Daily.filterDate(start, start.advance(7, 'day'));
    var m = w;

    // Hottest day's maximum = hottest hour of the week, K -> C
    var tMax = weekCol.select('temperature_2m_max').max()
      .subtract(273.15)
      .rename('tmax_' + pad2(m));

    // Sum of daily totals, m -> mm. Daily values are clamped at 0 because the
    // dataset notes occasional small negative precipitation from data packing.
    var pTotal = weekCol.select('total_precipitation_sum')
      .map(function(img) { return img.max(0); })
      .sum()
      .multiply(1000)
      .rename('precip_' + pad2(m));

    return tMax.addBands(pTotal);
  })).setDefaultProjection(era5Proj);
}

// --- 3. YEARLY LOOP: one task per epi year ---
for (var year = startYear; year <= endYear; year++) {

  // One pass over all buffers for all weeks of the year (mean = average over the buffer,
  // with grid cells weighted by how much of them falls inside the buffer)
  var stats = yearImage(year).reduceRegions({
    collection: buffered,
    reducer: ee.Reducer.mean(),
    crs: era5Proj,
    tileScale: 1
  });

  // Reshape: one row per point per week
  var yearExportTable = (function(y) {
    return stats.map(function(f) {
      var id = f.get(staticID);
      return ee.FeatureCollection(weekList(y).map(function(m) {
        return ee.Feature(null, {
          'unique_id': id,
          'year': y,
          'week': m,
          'temp_c_weekly_max': f.get('tmax_' + pad2(m)),
          'precip_mm_weekly_total': f.get('precip_' + pad2(m))
        });
      }));
    }).flatten();
  })(year);

  // --- 4. EXPORT ---
  Export.table.toDrive({
    collection: yearExportTable,
    description: 'Climate_ERA5_Weekly_2km_' + year,
    folder: 'predict_climate_weekly',
    fileNamePrefix: 'Climate_ERA5_Weekly_2km_' + year,
    fileFormat: 'CSV',
    selectors: [
      'unique_id', 'year', 'week',
      'temp_c_weekly_max',
      'precip_mm_weekly_total'
    ]
  });
}

print('Created ' + (endYear - startYear + 1) + ' tasks. Run them from the "Tasks" tab.');

// --- 5. VISUAL CHECK ---
Map.centerObject(table, 6);
Map.addLayer(yearImage(endYear).select('precip_01'),
             {min: 0, max: 150, palette: ['white', 'blue']}, 'Precip epi week 1 of ' + endYear + ' (mm)');
Map.addLayer(buffered.limit(50), {color: 'red'}, '2 km buffers (first 50)');
Map.addLayer(table, {color: 'blue'}, 'Locality Points');
