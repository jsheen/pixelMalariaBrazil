/**
 * MAPBIOMAS FOREST AREA (classes 3, 4, 5, 6, 49) - 7 KM POINT BUFFERS
 * All years stacked into ONE image, so each buffer is read once per batch.
 * Output: one row per point per year.
 * 'table' = your POINT asset (localities) with a unique ID column
 */

// --- 1. SETUP ---
var startYear = 2003;
var endYear   = 2024;

// var table = ee.FeatureCollection("projects/.../assets/...");
var staticID     = 'unique_id'; // Your unique ID column
var bufferRadius = 2000;        // 7 km buffer radius in meters
var nBatches     = 10;          // Number of batches to split your points into

// Collection 10 ImageCollection Path
var mapbiomas = ee.ImageCollection('projects/mapbiomas-public/assets/brazil/lulc/v1')
                  .filter(ee.Filter.eq('collection_id', 10.0)); // Locks to C10

// --- 2. ONE IMAGE WITH ALL YEARS (band 'forest_YYYY' per year, in hectares) ---
var yearList = [];
for (var y = startYear; y <= endYear; y++) { yearList.push(y); }

var pixelHa = ee.Image.pixelArea().divide(10000);

var allYearsImage = ee.Image.cat(yearList.map(function(year) {
  var classification = ee.Image(mapbiomas.filter(ee.Filter.eq('year', year)).first())
    .select('classification');

  // Forest classes
  var isForest = classification.eq(3)
                .or(classification.eq(4))
                .or(classification.eq(5))
                .or(classification.eq(6))
                .or(classification.eq(49));

  return isForest.multiply(pixelHa).rename('forest_' + year);
}));

// --- 3. SPLIT POINTS INTO BATCHES (points only; buffering happens per batch) ---
var n = table.size().getInfo();
var batchSize = Math.ceil(n / nBatches);
var tableList = table.toList(n);
print('Total points:', n, 'Points per batch:', batchSize);

// --- 4. PROCESS ONE BATCH ---
function processBatch(batch, batchNum) {

  // Buffer only this batch's points. maxError of 30 m (one pixel) keeps the
  // circles simple with a negligible effect on area.
  var bufferedBatch = batch.map(function(f) {
    return f.buffer(bufferRadius, 30);
  });

  // One zonal pass for all years at once
  var stats = allYearsImage.reduceRegions({
    collection: bufferedBatch,
    reducer: ee.Reducer.sum(),
    scale: 30, // MapBiomas native resolution is 30m
    tileScale: 4
  });

  // Reshape: one row per point per year
  var report = stats.map(function(feature) {
    var id = feature.get(staticID);
    var rows = ee.List(yearList).map(function(year) {
      var band = ee.String('forest_').cat(ee.Number(year).format('%d'));
      return ee.Feature(null, {
        'unique_id': id,
        'year': year,
        'forest_area_ha': feature.get(band)
      });
    });
    return ee.FeatureCollection(rows);
  }).flatten();

  // --- EXPORT ---
  Export.table.toDrive({
    collection: report,
    description: 'MapBiomas_Forest_Area_7km_' + startYear + '_' + endYear + '_B' + batchNum,
    folder: 'predict_forest',
    fileNamePrefix: 'MapBiomas_Forest_7km_' + startYear + '_' + endYear + '_B' + batchNum,
    fileFormat: 'CSV',
    selectors: ['unique_id', 'year', 'forest_area_ha']
  });
}

// --- 5. CREATE ONE EXPORT TASK PER BATCH ---
for (var i = 0; i < nBatches; i++) {
  var batch = ee.FeatureCollection(
    tableList.slice(i * batchSize, (i + 1) * batchSize)
  );
  processBatch(batch, i + 1);
}

print('Created ' + nBatches + ' tasks. Run them from the "Tasks" tab.');

// --- 6. VISUAL CHECK ---
Map.centerObject(table, 6);
Map.addLayer(table.limit(50).map(function(f) { return f.buffer(bufferRadius, 30); }),
             {color: 'red'}, '7 km buffers (first 50)');
Map.addLayer(table, {color: 'blue'}, 'Locality Points');
