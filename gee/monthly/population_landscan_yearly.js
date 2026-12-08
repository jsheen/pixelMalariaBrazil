/**
 * 7 KM POINT-BUFFER POPULATION (LandScan Global, ~1 km, 2002-2024)
 * One row per point per year: estimated number of people in the 7 km buffer
 * around each point.
 * 'table' = your POINT asset (localities) with a unique ID column
 */

// --- 1. SETUP ---
var staticID     = 'unique_id'; // Your unique ID column
var bufferRadius = 2000;        // 7 km buffer radius in meters
var nBatches     = 10;           // Raise (e.g. 5-10) if tasks time out

var startYear = 2002;
var endYear   = 2024;           // LandScan covers 2000-2024
var years = ee.List.sequence(startYear, endYear);

// LandScan Global, people per ~1 km cell, one image per year (band 'b1')
var landscan = ee.ImageCollection('projects/sat-io/open-datasets/ORNL/LANDSCAN_GLOBAL')
  .select('b1');

// Native LandScan grid, so each person is counted once
var lsProj = ee.Image(landscan.first()).projection();

// --- 2. BUFFER POINTS & SPLIT INTO BATCHES ---
var buffered = table.map(function(f) {
  return f.buffer(bufferRadius);
});

var n = table.size().getInfo();
var batchSize = Math.ceil(n / nBatches);
var bufferedList = buffered.toList(n);
print('Total points:', n, 'Points per batch:', batchSize);

// --- 3. POPULATION IMAGE FOR ONE YEAR ---
function popImage(year) {
  var start = ee.Date.fromYMD(ee.Number(year).int(), 1, 1);
  return ee.Image(landscan.filterDate(start, start.advance(1, 'year')).first())
    .setDefaultProjection(lsProj)
    .rename('population');
}

// --- 4. PROCESS ONE BATCH (all years -> one long-format CSV) ---
function processBatch(batchFC, batchNum) {
  var allYears = ee.FeatureCollection(years.map(function(y) {
    return popImage(y).reduceRegions({
      collection: batchFC,
      reducer: ee.Reducer.sum(),   // cells partly inside the buffer are weighted by overlap
      crs: lsProj,
      tileScale: 4
    }).map(function(f) {
      return f.set('year', ee.Number(y).int())
              .set('population', f.get('sum'))
              .setGeometry(null);
    });
  })).flatten();

  var suffix = nBatches > 1 ? '_B' + batchNum : '';
  Export.table.toDrive({
    collection: allYears,
    description: 'Buffer7km_LandScan_' + startYear + '_' + endYear + suffix,
    folder: 'predict_pop',
    fileFormat: 'CSV',
    selectors: [staticID, 'year', 'population']
  });
}

// --- 5. CREATE ONE EXPORT TASK PER BATCH ---
for (var i = 0; i < nBatches; i++) {
  var batch = ee.FeatureCollection(
    bufferedList.slice(i * batchSize, (i + 1) * batchSize)
  );
  processBatch(batch, i + 1);
}

print('LandScan images found:', landscan.size(), '(expect 25 for 2000-2024)');
print('Created ' + nBatches + ' task(s). Run them from the "Tasks" tab.');

// --- 6. VISUAL CHECK ---
Map.centerObject(table, 6);
Map.addLayer(popImage(endYear), {min: 0, max: 100, palette: ['white', 'orange', 'red']},
             'LandScan ' + endYear);
Map.addLayer(buffered.limit(50), {color: 'blue'}, '7 km buffers (first 50)');
Map.addLayer(table, {color: 'black'}, 'Locality Points');
