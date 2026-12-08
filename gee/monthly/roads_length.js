/**
 * ROAD LENGTH BY SURFACE TYPE - 7 KM POINT BUFFERS (TWO STEPS)
 * Combines two road sources:
 *   A) Official roads (MapBiomas/IBGE layers) with recorded surface -> paved / unpaved / other
 *   B) A second road map (roads_all_utf8, incl. unofficial roads) with no surface field.
 *      Only the parts of B that are NOT already an official road are added,
 *      and they are counted as unpaved (extra_unpaved_km).
 * The road layers are snapshots (no year loop).
 *
 * HOW TO RUN
 *   STEP 1: set STEP = 1 and run. Start the 'Roads_Tagged_Asset' task (one time only).
 *           Skip if roads_tagged already exists.
 *   STEP 2: set STEP = 2 and run. Start the 'Road_Length_7km_B..' tasks.
 *
 * 'table' = your POINT asset (localities) with a unique ID column
 * federalRoads, stateRoads, otherRoads = your road imports (needed for STEP 1)
 */

// --- 1. SETUP ---
var STEP = 2;                   // 1 = build official road asset, 2 = buffer road lengths

var roadsAssetId    = 'projects/ee-justinksheen/assets/roads_tagged';   // official roads (step 1 output)
var extraRoadsAsset = 'projects/ee-justinksheen/assets/roads_all_utf8'; // second road map

var staticID      = 'unique_id'; // Your unique ID column
var bufferRadius  = 2000;        // 7 km buffer radius in meters
var nBatches      = 10;          // Number of batches to split your points into
var matchDistance = 150;         // m: parts of the second map closer than this to an
                                 // official road are treated as the same road

// =================================================================
// STEP 1: CLEAN, TAG AND SAVE THE OFFICIAL ROADS (run once)
// =================================================================
if (STEP === 1) {
  var allRoads = federalRoads.merge(stateRoads).merge(otherRoads);

  // Keep built roads and roads with unknown status; drop abandoned,
  // destroyed, under-construction and garbled segments.
  var existing = allRoads.filter(ee.Filter.or(
    ee.Filter.stringStartsWith('situacaofi', 'Constru'),   // Construída
    ee.Filter.stringStartsWith('situacaofi', 'Desconhec')  // Desconhecida
  ));

  var isPaved = ee.Filter.eq('revestimen', 'Pavimentado');
  var isUnpaved = ee.Filter.or(
    ee.Filter.stringStartsWith('revestimen', 'Revestimento'),     // gravel
    ee.Filter.stringStartsWith('revestimen', 'Sem revestimento')  // dirt
  );

  var tagged = existing.filter(isPaved)
      .map(function(f) { return f.set('surf', 'paved'); })
    .merge(existing.filter(isUnpaved)
      .map(function(f) { return f.set('surf', 'unpaved'); }))
    .merge(existing.filter(ee.Filter.or(isPaved, isUnpaved).not())
      .map(function(f) { return f.set('surf', 'other'); }))
    .select(['surf']);

  print('Road segments by category:', tagged.aggregate_histogram('surf'));

  Export.table.toAsset({
    collection: tagged,
    description: 'Roads_Tagged_Asset',
    assetId: roadsAssetId
  });

  print('STEP 1: run the "Roads_Tagged_Asset" task, then set STEP = 2.');
}

// =================================================================
// STEP 2: ROAD LENGTH PER 7 KM BUFFER
// =================================================================
if (STEP === 2) {
  var roads = ee.FeatureCollection(roadsAssetId);
  var extraRoads = ee.FeatureCollection(extraRoadsAsset).select([]); // geometry only

  // Spatial joins: attach every segment from each source that touches a buffer.
  // outer: true keeps buffers with no roads (they get 0 km).
  var touches = ee.Filter.intersects({leftField: '.geo', rightField: '.geo', maxError: 10});
  var joinOfficial = ee.Join.saveAll({matchesKey: 'roads', outer: true});
  var joinExtra    = ee.Join.saveAll({matchesKey: 'extra', outer: true});

  // Far-away placeholder used when a buffer has no official roads
  var nowhere = ee.Geometry.Point([0, -89]).buffer(1);

  var n = table.size().getInfo();
  var batchSize = Math.ceil(n / nBatches);
  var tableList = table.toList(n);
  print('Total points:', n, 'Points per batch:', batchSize);

  var asList = function(v) {
    return ee.List(ee.Algorithms.If(v, v, ee.List([])));
  };

  var processBatch = function(batch, batchNum) {

    var bufferedBatch = batch.map(function(f) {
      return f.buffer(bufferRadius, 30);
    });

    var joined = joinExtra.apply(
      joinOfficial.apply(bufferedBatch, roads, touches),
      extraRoads, touches);

    var report = joined.map(function(f) {
      var geom = f.geometry();
      var official = ee.FeatureCollection(asList(f.get('roads')));
      var extra    = ee.FeatureCollection(asList(f.get('extra')));

      // A) Official roads: clip to buffer, sum length by surface
      var clipped = official.map(function(r) {
        return r.set('len_km', r.geometry().intersection(geom, 10).length().divide(1000));
      });
      var groups = ee.List(ee.Dictionary(clipped.reduceColumns({
        reducer: ee.Reducer.sum().group({groupField: 1, groupName: 'surf'}),
        selectors: ['len_km', 'surf']
      })).get('groups'));
      var sums = ee.Dictionary(groups.iterate(function(g, acc) {
        g = ee.Dictionary(g);
        return ee.Dictionary(acc).set(g.get('surf'), g.get('sum'));
      }, ee.Dictionary({})));

      var paved   = ee.Number(sums.get('paved', 0));
      var unpaved = ee.Number(sums.get('unpaved', 0));
      var other   = ee.Number(sums.get('other', 0));

      // B) Second map: keep only parts farther than matchDistance from any official road
      var corridor = ee.Geometry(ee.Algorithms.If(
        official.size().gt(0),
        official.geometry().buffer(matchDistance, 10),
        nowhere
      ));
      var extraKm = ee.Number(extra.map(function(r) {
        var part = r.geometry().intersection(geom, 10).difference(corridor, 10);
        return r.set('len_km', part.length().divide(1000));
      }).aggregate_sum('len_km'));

      return ee.Feature(null, {
        'unique_id':          f.get(staticID),
        'paved_km':           paved,
        'unpaved_official_km': unpaved,
        'extra_unpaved_km':   extraKm,
        'unpaved_km':         unpaved.add(extraKm),
        'other_km':           other,
        'total_km':           paved.add(unpaved).add(extraKm).add(other)
      });
    });

    Export.table.toDrive({
      collection: report,
      description: 'Road_Length_7km_B' + batchNum,
      folder: 'predict_roads',
      fileNamePrefix: 'Road_Length_7km_B' + batchNum,
      fileFormat: 'CSV',
      selectors: ['unique_id', 'paved_km', 'unpaved_official_km', 'extra_unpaved_km',
                  'unpaved_km', 'other_km', 'total_km']
    });
  };

  for (var i = 0; i < nBatches; i++) {
    var batch = ee.FeatureCollection(
      tableList.slice(i * batchSize, (i + 1) * batchSize)
    );
    processBatch(batch, i + 1);
  }

  print('STEP 2: created ' + nBatches + ' tasks. Run them from the "Tasks" tab.');

  // --- VISUAL CHECK ---
  Map.centerObject(table, 6);
  Map.addLayer(extraRoads, {color: 'red'}, 'Second road map (extra = unpaved)');
  Map.addLayer(roads.filter(ee.Filter.eq('surf', 'unpaved')), {color: 'orange'}, 'Official unpaved');
  Map.addLayer(roads.filter(ee.Filter.eq('surf', 'other')), {color: 'grey'}, 'Official other');
  Map.addLayer(roads.filter(ee.Filter.eq('surf', 'paved')), {color: 'black'}, 'Official paved');
  Map.addLayer(table.limit(50).map(function(f) { return f.buffer(bufferRadius, 30); }),
               {color: 'blue'}, '7 km buffers (first 50)');
}
