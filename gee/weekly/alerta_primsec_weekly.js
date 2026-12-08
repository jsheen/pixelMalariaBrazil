// =================================================================
// WEEKLY MAPBIOMAS ALERTA, PRIMARY / SECONDARY - 2 KM POINT BUFFERS, BY BRAZILIAN EPI WEEK
// Weekly copy of gee/monthly/alerta_primsec_monthly.js: same method, epi week of detection for month.
// Epi weeks run Sunday to Saturday; week 1 of epi year Y is the week holding 4 January.
// 'alerts' = the mb_alerta asset import; 'table' = the locality points.
// Output CSVs (Weekly_Alerta_PrimSec_2km_batch_*.csv) go to src/data/weekly/0_allocate.R
// (put them in data/predict_twokm/predict_defo_alerta_weekly/).
// =================================================================

// =================================================================
// 1. SETUP
// =================================================================
var staticID = 'unique_id';
var dateCol = 'DATADETEC';      // MapBiomas Alerta detection date (millis)
var nBatches = 10;
var bufferRadius = 2000;        // 2 km
var tileScale = 2;              // raise to 4 only if tasks fail with out-of-memory

var sv = ee.Image('projects/mapbiomas-public/assets/brazil/lulc/collection10/mapbiomas_brazil_collection10_deforestation_secondary_vegetation_v2')
  .unmask(0);
var lastSVYear = 2024;           // last classification_YYYY band in Collection 10
var firstAlertYear = 2019;       // MapBiomas Alerta starts in 2019
var lastAlertYear = 2024;

var alertYears = [];
for (var y = firstAlertYear; y <= lastAlertYear; y++) alertYears.push(y);

// 1 = primary, 2 = secondary, 3 = other
var typeNames = ee.List(['', 'primary', 'secondary', 'other']);

// Epi year Y starts on the Sunday on or before 4 January (client-side, UTC)
function epiYearStart(y) {
  var j4 = new Date(Date.UTC(y, 0, 4));
  return new Date(j4.getTime() - j4.getUTCDay() * 86400000);
}
var WEEK_MS = 7 * 86400000;
var baseMs = epiYearStart(firstAlertYear).getTime();      // week index 0 = epi week 1 of firstAlertYear

// Keep only alerts inside the epi-year range
var alertsInRange = alerts
  .filter(ee.Filter.gte(dateCol, baseMs))
  .filter(ee.Filter.lt(dateCol, epiYearStart(lastAlertYear + 1).getTime()));

// =================================================================
// 2. SPLIT TABLE INTO SPATIALLY COMPACT BATCHES (sorted by longitude)
// =================================================================
var n = table.size().getInfo();
var batchSize = Math.ceil(n / nBatches);

var tableSorted = table.map(function(f) {
  return f.set('lon', f.geometry().centroid(1).coordinates().get(0));
}).sort('lon');
var tableList = tableSorted.toList(n);

print('Total points:', n, 'Points per batch:', batchSize);

// =================================================================
// 3. PROCESS ONE BATCH
// =================================================================
function processBatch(batch, batchNum) {

  // 2 km buffers around each point
  var bufferedBatch = batch.map(function(f) {
    return f.buffer(bufferRadius);
  });

  // Alerts within this batch's (now narrow) bounding box
  var alertBatch = alertsInRange.filterBounds(bufferedBatch.geometry().bounds());

  // Week index: weeks since epi week 1 of firstAlertYear (earliest = smallest)
  var timeImg = alertBatch.map(function(f) {
    return f.set('timeCode', ee.Number(f.get(dateCol)).subtract(baseMs).divide(WEEK_MS).floor());
  }).reduceToImage({
    properties: ['timeCode'],
    reducer: ee.Reducer.min()   // earliest detection wins where alerts overlap
  }).int();

  // MapBiomas class in the year before each alert's epi year
  var priorClass = ee.Image(0);
  alertYears.forEach(function(yr) {
    var lo = Math.round((epiYearStart(yr).getTime() - baseMs) / WEEK_MS);
    var hi = Math.round((epiYearStart(yr + 1).getTime() - baseMs) / WEEK_MS);
    var band = 'classification_' + Math.min(yr - 1, lastSVYear);
    priorClass = priorClass.where(timeImg.gte(lo).and(timeImg.lt(hi)), sv.select(band));
  });

  // 2 = primary veg -> primary; 3/5 = secondary veg -> secondary; else other
  var vegType = ee.Image(3)
    .where(priorClass.eq(2), 1)
    .where(priorClass.eq(3).or(priorClass.eq(5)), 2);

  // Combined code: weekIndex*10 + type
  var codeImg = timeImg.multiply(10).add(vegType).int().rename('code');

  // Zonal stats: pixel counts per code within each buffer
  var stats = codeImg.reduceRegions({
    collection: bufferedBatch,
    reducer: ee.Reducer.frequencyHistogram(),
    scale: 30,
    tileScale: tileScale
  });

  // Decode histogram into one row per point / epi week / type
  var report = stats.map(function(feature) {
    var counts = ee.Dictionary(feature.get('histogram'));
    var id = feature.get(staticID);

    var rows = counts.keys().map(function(code) {
      var codeNum = ee.Number.parse(code);
      var type = codeNum.mod(10);
      var widx = codeNum.divide(10).floor();
      // the epi week's Wednesday fixes its epi year; week = its day of the year // 7 + 1
      var wed = ee.Date(ee.Number(baseMs).add(widx.multiply(WEEK_MS)).add(3 * 86400000));
      var year = wed.get('year');
      var week = wed.getRelative('day', 'year').divide(7).floor().add(1);

      return ee.Feature(null, {
        'static_id': id,
        'year': year,
        'week': week,
        'time_code': year.multiply(100).add(week),                     // epi year*100 + epi week
        'defo_type': typeNames.get(type),
        'deforestation_m2': ee.Number(counts.get(code)).multiply(900)  // 30m x 30m
      });
    });

    return ee.FeatureCollection(rows);
  }).flatten();

  Export.table.toDrive({
    collection: report,
    description: 'Weekly_Alerta_PrimSec_2km_batch_' + batchNum,
    folder: 'predict_defo_alerta_weekly',
    fileFormat: 'CSV',
    selectors: ['static_id', 'year', 'week', 'time_code',
                'defo_type', 'deforestation_m2']
  });
}

// =================================================================
// 4. CREATE ONE EXPORT TASK PER BATCH
// =================================================================
for (var i = 0; i < nBatches; i++) {
  var batch = ee.FeatureCollection(
    tableList.slice(i * batchSize, (i + 1) * batchSize)
  );
  processBatch(batch, i + 1);
}

print('Created ' + nBatches + ' tasks. Go to the "Tasks" tab and run each one.');
