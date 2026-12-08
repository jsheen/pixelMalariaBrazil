/**
 * 7 KM POINT-BUFFER DEFORESTATION & STANDING VEGETATION BREAKDOWN (NO AGE)
 * All years stacked into ONE image, so each buffer is read once per batch
 * (same structure as the DETER weekly script).
 * Output: one row per point per year.
 * 'table' = your POINT asset (localities) with a unique ID column
 */

// =================================================================
// 1. SETUP
// =================================================================
var staticID     = 'unique_id'; // Your unique ID column
var nBatches     = 10;          // Number of batches to split your points into
var bufferRadius = 2000;        // 7 km buffer radius in meters

var startYear = 2002;
var endYear   = 2024;

// MapBiomas Collection 10 deforestation / secondary vegetation
var dataset = ee.Image(
  'projects/mapbiomas-public/assets/brazil/lulc/collection10/mapbiomas_brazil_collection10_deforestation_secondary_vegetation_v2'
);

// =================================================================
// 2. BUILD ONE IMAGE WITH ALL YEARS (4 area bands per year)
// =================================================================
var yearList = [];
for (var y = startYear; y <= endYear; y++) { yearList.push(y); }

var pixelArea = ee.Image.pixelArea();

var yearImages = yearList.map(function(year) {
  var classBand = dataset.select('classification_' + year);
  return ee.Image.cat([
    pixelArea.updateMask(classBand.eq(2)).rename('sp_' + year),                    // ERROR DONT USE THIS standing primary
    pixelArea.updateMask(classBand.eq(3).or(classBand.eq(5))).rename('ss_' + year), // standing secondary
    pixelArea.updateMask(classBand.eq(4)).rename('pd_' + year),                    // primary deforestation
    pixelArea.updateMask(classBand.eq(6)).rename('sd_' + year)                     // secondary deforestation
  ]);
});

var allYearsImage = ee.Image.cat(yearImages);

// =================================================================
// 3. SPLIT TABLE INTO BATCHES
// =================================================================
var n = table.size().getInfo();
var batchSize = Math.ceil(n / nBatches);
var tableList = table.toList(n);
print('Total points:', n, 'Points per batch:', batchSize);

Map.centerObject(table, 6);
Map.addLayer(table, {color: 'blue'}, 'Locality Points');

// =================================================================
// 4. PROCESS ONE BATCH
// =================================================================
function processBatch(batch, batchNum) {

  // 1. Buffer each point in the batch by 7 km
  var bufferedBatch = batch.map(function(f) {
    return f.buffer(bufferRadius);
  });

  // 2. One zonal-statistics pass for all years at once
  var stats = allYearsImage.reduceRegions({
    collection: bufferedBatch,
    reducer: ee.Reducer.sum(),
    scale: 30,
    tileScale: 4
  });

  // 3. Reshape: one row per point per year
  var report = stats.map(function(feature) {
    var id = feature.get(staticID);

    var rows = ee.List(yearList).map(function(year) {
      var yStr = ee.Number(year).format('%d');
      return ee.Feature(null, {
        'unique_id': id,
        'year': year,
        'standing_primary_m2':   feature.get(ee.String('sp_').cat(yStr)),
        'standing_secondary_m2': feature.get(ee.String('ss_').cat(yStr)),
        'primary_deforest_m2':   feature.get(ee.String('pd_').cat(yStr)),
        'secondary_deforest_m2': feature.get(ee.String('sd_').cat(yStr))
      });
    });

    return ee.FeatureCollection(rows);
  }).flatten();

  Export.table.toDrive({
    collection: report,
    description: 'Buffer7km_Standing_and_Defo_' + startYear + '_' + endYear + '_batch_' + batchNum,
    folder: 'predict_defo_mb',
    fileFormat: 'CSV',
    selectors: ['unique_id', 'year',
                'standing_primary_m2', 'standing_secondary_m2',
                'primary_deforest_m2', 'secondary_deforest_m2']
  });
}

// =================================================================
// 5. CREATE ONE EXPORT TASK PER BATCH
// =================================================================
for (var i = 0; i < nBatches; i++) {
  var batch = ee.FeatureCollection(
    tableList.slice(i * batchSize, (i + 1) * batchSize)
  );
  processBatch(batch, i + 1);
}

print('Created ' + nBatches + ' tasks. Go to the "Tasks" tab and run each one.');
