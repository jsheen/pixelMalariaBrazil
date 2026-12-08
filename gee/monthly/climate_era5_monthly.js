/**
 * MONTHLY CLIMATE (ERA5-Land) - 7 KM POINT BUFFERS
 * temp_c_monthly_max      = hottest hour of the month (deg C), averaged over the buffer
 * precip_mm_monthly_total = total monthly rainfall depth (mm), averaged over the buffer
 * Uses the DAILY aggregated ERA5-Land collection (24x fewer images than hourly):
 *   monthly max of daily maxima  = monthly max of hourly temperature
 *   monthly sum of daily totals  = monthly sum of hourly precipitation
 * One task per year; each year is one 24-band image read in a single pass.
 * 'table' = your POINT asset (localities) with a unique ID column
 */

// --- 1. SETUP ---
var startYear = 2002;
var endYear   = 2024;

var staticID     = 'unique_id'; // Your unique ID column
var bufferRadius = 2000;        // 7 km buffer radius in meters

// Buffer each point by 7 km (100 m tolerance is negligible next to ~11 km climate cells)
var buffered = table.map(function(f) {
  return f.buffer(bufferRadius, 100);
});

var era5Daily = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR')
  .select(['temperature_2m_max', 'total_precipitation_sum']);

// Native ERA5-Land grid (~0.1 degree), so values are not resampled
var era5Proj = ee.Image(era5Daily.first()).projection();

var monthList = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

function pad2(m) { return (m < 10 ? '0' : '') + m; }

// --- 2. ONE 24-BAND IMAGE PER YEAR (tmax_MM and precip_MM for each month) ---
function yearImage(year) {
  return ee.Image.cat(monthList.map(function(m) {
    var start = ee.Date.fromYMD(year, m, 1);
    var monthCol = era5Daily.filterDate(start, start.advance(1, 'month'));

    // Hottest day's maximum = hottest hour of the month, K -> C
    var tMax = monthCol.select('temperature_2m_max').max()
      .subtract(273.15)
      .rename('tmax_' + pad2(m));

    // Sum of daily totals, m -> mm. Daily values are clamped at 0 because the
    // dataset notes occasional small negative precipitation from data packing.
    var pTotal = monthCol.select('total_precipitation_sum')
      .map(function(img) { return img.max(0); })
      .sum()
      .multiply(1000)
      .rename('precip_' + pad2(m));

    return tMax.addBands(pTotal);
  })).setDefaultProjection(era5Proj);
}

// --- 3. YEARLY LOOP: one task per year ---
for (var year = startYear; year <= endYear; year++) {

  // One pass over all buffers for all 12 months (mean = average over the buffer,
  // with grid cells weighted by how much of them falls inside the buffer)
  var stats = yearImage(year).reduceRegions({
    collection: buffered,
    reducer: ee.Reducer.mean(),
    crs: era5Proj,
    tileScale: 1
  });

  // Reshape: one row per point per month
  var yearExportTable = (function(y) {
    return stats.map(function(f) {
      var id = f.get(staticID);
      return ee.FeatureCollection(monthList.map(function(m) {
        return ee.Feature(null, {
          'unique_id': id,
          'year': y,
          'month': m,
          'temp_c_monthly_max': f.get('tmax_' + pad2(m)),
          'precip_mm_monthly_total': f.get('precip_' + pad2(m))
        });
      }));
    }).flatten();
  })(year);

  // --- 4. EXPORT ---
  Export.table.toDrive({
    collection: yearExportTable,
    description: 'Climate_ERA5_Monthly_7km_' + year,
    folder: 'predict_climate',
    fileNamePrefix: 'Climate_ERA5_Monthly_7km_' + year,
    fileFormat: 'CSV',
    selectors: [
      'unique_id', 'year', 'month',
      'temp_c_monthly_max',
      'precip_mm_monthly_total'
    ]
  });
}

print('Created ' + (endYear - startYear + 1) + ' tasks. Run them from the "Tasks" tab.');

// --- 5. VISUAL CHECK ---
Map.centerObject(table, 6);
Map.addLayer(yearImage(endYear).select('precip_01'),
             {min: 0, max: 500, palette: ['white', 'blue']}, 'Precip Jan ' + endYear + ' (mm)');
Map.addLayer(buffered.limit(50), {color: 'red'}, '7 km buffers (first 50)');
Map.addLayer(table, {color: 'blue'}, 'Locality Points');
