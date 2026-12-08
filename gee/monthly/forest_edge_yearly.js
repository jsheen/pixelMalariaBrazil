/**
 * RASTER-BASED ANNUAL FOREST EDGE - 7 KM POINT BUFFERS
 * Edge = forest pixels (class 3) with non-forest within 90 m (3 pixels).
 * All years stacked into ONE image, so each buffer is read once per batch.
 * Output: one row per point per year, in hectares.
 * 'table' = your POINT asset (localities) with a unique ID column
 */

// --- 1. SETUP ---
var staticID     = 'unique_id'; // Your unique ID column
var bufferRadius = 2000;        // 7 km buffer radius in meters
var nBatches     = 10;          // Number of batches to split your points into

var startYear = 2002;
var endYear   = 2024;

// MapBiomas LULC, locked to Collection 10 so every year comes from the same collection
var mapbiomasCol = ee.ImageCollection('projects/mapbiomas-public/assets/brazil/lulc/v1')
                     .filter(ee.Filter.eq('collection_id', 10.0));

// --- 2. ONE IMAGE WITH ALL YEARS (band 'edge_YYYY' per year, in hectares) ---
var yearList = [];
for (var y = startYear; y <= endYear; y++) { yearList.push(y); }

var kernel  = ee.Kernel.circle({radius: 3, units: 'pixels'});
var pixelHa = ee.Image.pixelArea().divide(10000);

var allYearsImage = ee.Image.cat(yearList.map(function(year) {
  var lulc = ee.Image(mapbiomasCol.filter(ee.Filter.eq('year', year)).first())
    .select('classification');
  var forestMask = lulc.eq(3);

  // Edge = forest pixels with non-forest neighbors within 90 m
  var interiorForest = forestMask.focal_min({kernel: kernel, iterations: 1});
  var edgeMask = forestMask.subtract(interiorForest).gt(0);

  return edgeMask.multiply(pixelHa).rename('edge_' + year);
}));

// --- 3. SPLIT POINTS INTO BATCHES (points only; buffering happens per batch) ---
var n = table.size().getInfo();
var batchSize = Math.ceil(n / nBatches);
var tableList = table.toList(n);
print('Total points:', n, 'Points per batch:', batchSize);

// --- 4. PROCESS ONE BATCH ---
function processBatch(batch, batchNum) {

  // Buffer only this batch's points (30 m tolerance = one pixel)
  var bufferedBatch = batch.map(function(f) {
    return f.buffer(bufferRadius, 30);
  });

  // One zonal pass for all years at once
  var stats = allYearsImage.reduceRegions({
    collection: bufferedBatch,
    reducer: ee.Reducer.sum(),
    scale: 30,
    tileScale: 4   // raise to 8 if a task fails with a memory error
  });

  // Reshape: one row per point per year
  var report = stats.map(function(feature) {
    var id = feature.get(staticID);
    var rows = ee.List(yearList).map(function(year) {
      var band = ee.String('edge_').cat(ee.Number(year).format('%d'));
      return ee.Feature(null, {
        'unique_id': id,
        'year': year,
        'edge_ha': feature.get(band)
      });
    });
    return ee.FeatureCollection(rows);
  }).flatten();

  Export.table.toDrive({
    collection: report,
    description: 'Forest_Edge_7km_' + startYear + '_' + endYear + '_B' + batchNum,
    folder: 'predict_edge',
    fileNamePrefix: 'Forest_Edge_7km_' + startYear + '_' + endYear + '_B' + batchNum,
    fileFormat: 'CSV',
    selectors: ['unique_id', 'year', 'edge_ha']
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
Map.addLayer(allYearsImage.select('edge_' + endYear).selfMask(),
             {palette: ['orange']}, 'Forest edge ' + endYear);
Map.addLayer(table.limit(50).map(function(f) { return f.buffer(bufferRadius, 30); }),
             {color: 'red'}, '7 km buffers (first 50)');
Map.addLayer(table, {color: 'blue'}, 'Locality Points');
