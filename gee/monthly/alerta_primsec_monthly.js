// =================================================================
// 1. SETUP
// =================================================================
var staticID = 'unique_id';
var dateCol = 'DATADETEC';      // MapBiomas Alerta detection date (millis)
var nBatches = 10;
var bufferRadius = 2000;        // 7 km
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

// Keep only alerts inside the year range
var alertsInRange = alerts
  .filter(ee.Filter.gte(dateCol, ee.Date.fromYMD(firstAlertYear, 1, 1).millis()))
  .filter(ee.Filter.lt(dateCol, ee.Date.fromYMD(lastAlertYear + 1, 1, 1).millis()));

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

  // 7 km buffers around each point
  var bufferedBatch = batch.map(function(f) {
    return f.buffer(bufferRadius);
  });

  // Alerts within this batch's (now narrow) bounding box
  var alertBatch = alertsInRange.filterBounds(bufferedBatch.geometry().bounds());

  // Monthly time code: year*100 + month (e.g. 202107 = July 2021)
  var timeImg = alertBatch.map(function(f) {
    var date = ee.Date(f.get(dateCol));
    return f.set('timeCode', date.get('year').multiply(100).add(date.get('month')));
  }).reduceToImage({
    properties: ['timeCode'],
    reducer: ee.Reducer.min()   // earliest detection wins where alerts overlap
  }).int();

  // MapBiomas class in the year before each alert
  var alertYear = timeImg.divide(100).floor();
  var priorClass = ee.Image(0);
  alertYears.forEach(function(yr) {
    var band = 'classification_' + Math.min(yr - 1, lastSVYear);
    priorClass = priorClass.where(alertYear.eq(yr), sv.select(band));
  });

  // 2 = primary veg -> primary; 3/5 = secondary veg -> secondary; else other
  var vegType = ee.Image(3)
    .where(priorClass.eq(2), 1)
    .where(priorClass.eq(3).or(priorClass.eq(5)), 2);

  // Combined code: timeCode*10 + type (e.g. 2021072 = July 2021, secondary)
  var codeImg = timeImg.multiply(10).add(vegType).int().rename('code');

  // Zonal stats: pixel counts per code within each buffer
  var stats = codeImg.reduceRegions({
    collection: bufferedBatch,
    reducer: ee.Reducer.frequencyHistogram(),
    scale: 30,
    tileScale: tileScale
  });

  // Decode histogram into one row per point / month / type
  var report = stats.map(function(feature) {
    var counts = ee.Dictionary(feature.get('histogram'));
    var id = feature.get(staticID);

    var rows = counts.keys().map(function(code) {
      var codeNum = ee.Number.parse(code);
      var type = codeNum.mod(10);
      var timeCode = codeNum.divide(10).floor();

      return ee.Feature(null, {
        'static_id': id,
        'year': timeCode.divide(100).floor(),
        'month': timeCode.mod(100),
        'time_code': timeCode,                                         // year*100 + month
        'defo_type': typeNames.get(type),
        'deforestation_m2': ee.Number(counts.get(code)).multiply(900)  // 30m x 30m
      });
    });

    return ee.FeatureCollection(rows);
  }).flatten();

  Export.table.toDrive({
    collection: report,
    description: 'Monthly_Alerta_PrimSec_7km_batch_' + batchNum,
    folder: 'predict_defo_deter',
    fileFormat: 'CSV',
    selectors: ['static_id', 'year', 'month', 'time_code',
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
