/**
 * WellWatch Syria: the public web map (Earth Engine App).
 *
 * The app only displays layers the Python pipeline has already exported, so it
 * opens fast for every visitor and costs nothing to run. Two views:
 *
 *   Explore       one season at a time: crops, water-source groups, priority cells.
 *   Drought lens  the same fields in a wet year and in a drought year, side by side.
 *                 Rainfed wheat disappears in the drought; what stays green is watered.
 *
 * To publish: set ROOT, keep YEARS in step with configs/hasakeh.yaml, share the
 * asset folder as "Anyone can read", then Apps > New App.
 */

var ROOT = 'projects/zinc-hour-472919-b2/assets/wellwatch/';
// First release: the three years mapped so far. The full release adds 2017-2024 and
// sets PREVIEW to false.
var YEARS = ['2019', '2025', '2026'];
var PREVIEW = true;
var WET_YEAR = '2019';
var DROUGHT_YEAR = '2025';
var DROUGHT_YEARS = ['2021', '2025']; // from the rainfall step
var CLEAR = 0.6; // Cloud Score+ threshold, as in the pipeline

var COLOURS = {
  irrigated: '2a78d6',
  rainfed: 'eb6834',
  surface: '1baf7a',
  unknown: 'b5b3ab',
  groundwater: '6250d6',
  high: 'd03b3b',
  medium: 'fab219',
  ink: '0b0b0b',
  muted: '52514e'
};

var REASONS = {
  drought_share: 'groundwater irrigation stays high in drought years',
  summer_share: 'irrigated in summer, far from flowing water',
  persistence: 'irrigated almost every season',
  drought_gain: 'irrigation grows when the rain fails'
};

var MONTHS = ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep'];

var cells = ee.FeatureCollection(ROOT + 'hotspot_cells');
var cellOutlines = cells.map(function (cell) {
  var colour = ee.String(ee.Dictionary({ High: COLOURS.high, Medium: COLOURS.medium }).get(cell.get('priority')));
  var width = ee.Number(ee.Dictionary({ High: 2, Medium: 1 }).get(cell.get('priority')));
  return cell.set('style', { color: colour, fillColor: '00000000', width: width });
}).style({ styleProperty: 'style' });


// Layers ----------------------------------------------------------------------

function seasonMap(year) {
  return ee.Image(ROOT + 'map_' + year);
}

function cropLayer(year, season) {
  var map = seasonMap(year);
  if (season === 'Summer') {
    return map.select('summer_class').eq(1).selfMask().visualize({ palette: [COLOURS.irrigated] });
  }
  var crops = map.select('winter_class');
  return crops.updateMask(crops.gt(0)).visualize({ min: 1, max: 2, palette: [COLOURS.rainfed, COLOURS.irrigated] });
}

function waterGroupLayer(year, season) {
  var map = seasonMap(year);
  var irrigated = season === 'Summer' ? map.select('summer_class').eq(1) : map.select('winter_class').eq(2);
  return ee.Image(ROOT + 'wgroup_' + season.toLowerCase() + '_' + year)
    .updateMask(irrigated)
    .visualize({ min: 1, max: 3, palette: [COLOURS.surface, COLOURS.unknown, COLOURS.groundwater] });
}

function confidenceLayer(year) {
  return seasonMap(year).select('winter_conf').visualize({ min: 40, max: 100, palette: ['cde2fb', '184f95'] });
}


// Greenness of one field through two years (display only) ------------------------

var CLOUD_SCORE = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var NO_SCENE = ee.ImageCollection([ee.Image.constant(0).rename('ndvi').toFloat().updateMask(0)]);

function clearNdvi(region, start, end) {
  var sr = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(start, end);
  var toa = ee.ImageCollection('COPERNICUS/S2_HARMONIZED').filterBounds(region).filterDate(start, end);
  return ee.ImageCollection(ee.Algorithms.If(sr.size().gt(0), sr, toa))
    .linkCollection(CLOUD_SCORE, ['cs_cdf'])
    .map(function (img) {
      return img.updateMask(img.select('cs_cdf').gte(CLEAR)).normalizedDifference(['B8', 'B4']).rename('ndvi');
    });
}

function monthlyNdvi(point, year) {
  var area = point.buffer(20);
  var first = ee.Date.fromYMD(year - 1, 10, 1);
  return ee.List.sequence(0, 11).map(function (i) {
    var start = first.advance(i, 'month');
    var median = clearNdvi(area, start, start.advance(1, 'month')).merge(NO_SCENE).median();
    return median.reduceRegion(ee.Reducer.mean(), area, 10).get('ndvi');
  });
}

function ndviChart(point, yearA, yearB) {
  var a = monthlyNdvi(point, parseInt(yearA, 10));
  var b = monthlyNdvi(point, parseInt(yearB, 10));
  var rows = ee.FeatureCollection(ee.List.sequence(0, 11).map(function (i) {
    return ee.Feature(null, { month: ee.List(MONTHS).get(i), a: a.get(i), b: b.get(i) });
  }));
  return ui.Chart.feature.byFeature(rows, 'month', ['a', 'b'])
    .setSeriesNames([label(yearA), label(yearB)])
    .setChartType('LineChart')
    .setOptions({
      title: 'Greenness (NDVI) of this spot, October to September',
      colors: ['#' + COLOURS.muted, '#' + COLOURS.irrigated],
      vAxis: { viewWindow: { min: -0.1, max: 0.9 }, gridlines: { color: 'e1e0d9' } },
      lineWidth: 2,
      pointSize: 3,
      legend: { position: 'bottom' }
    });
}

function label(year) {
  if (year === WET_YEAR) return year + ' (wet year)';
  if (DROUGHT_YEARS.indexOf(year) >= 0) return year + ' (drought)';
  return year;
}


// Interface --------------------------------------------------------------------

var sidebar = ui.Panel({ style: { width: '360px', padding: '10px 14px' } });
var info = ui.Panel();
var yearSelect = ui.Select({ items: YEARS, value: DROUGHT_YEAR, onChange: showExplore });
var seasonSelect = ui.Select({ items: ['Winter', 'Summer'], value: 'Winter', onChange: showExplore });
var exploreControls = ui.Panel([
  ui.Label('Year', { margin: '6px 8px 0 0' }), yearSelect,
  ui.Label('Season', { margin: '6px 8px 0 12px' }), seasonSelect
], ui.Panel.Layout.flow('horizontal'));

function heading(text) {
  return ui.Label(text, { fontWeight: 'bold', fontSize: '14px', margin: '14px 0 4px 0' });
}

function swatch(colour, text, outline) {
  var box = outline
    ? { border: '2px solid #' + colour, padding: '6px', margin: '3px 8px 3px 0' }
    : { backgroundColor: '#' + colour, padding: '8px', margin: '3px 8px 3px 0' };
  return ui.Panel([ui.Label('', box), ui.Label(text, { margin: '4px 0' })], ui.Panel.Layout.flow('horizontal'));
}

sidebar.add(ui.Label('WellWatch Syria', { fontSize: '22px', fontWeight: 'bold', margin: '0 0 2px 0' }));
sidebar.add(ui.Label('Where groundwater is most likely under pressure', { color: '#' + COLOURS.muted, margin: '0 0 8px 0' }));
sidebar.add(ui.Label(
  'Wells cannot be seen from space, but watered crops can. A field that stays green in a drought ' +
  'spring or in the rainless summer is being irrigated, and far from flowing water that usually means a well. ' +
  'WellWatch maps that irrigation for every season since 2017 and ranks 1 km cells where it stays high ' +
  'or grows when the rain fails.', { fontSize: '12px' }));
sidebar.add(ui.Label('هذه الخريطة تحدد مناطق للتحقق الميداني، وليست قياساً لمستوى المياه الجوفية.', { fontSize: '12px' }));
if (PREVIEW) {
  sidebar.add(ui.Label(
    'First version (temporary): 3 years so far (2019 wet, 2025 drought, 2026). Priority cells are preliminary, ' +
    'ranked from these 3 years only. The full version with every year 2017-2026 is coming mid-December 2026.',
    { fontSize: '12px', color: '#8a5a00', backgroundColor: '#fff4d6', padding: '6px', margin: '6px 0' }));
}
sidebar.add(ui.Panel([
  ui.Button('Explore', showExplore),
  ui.Button('Drought lens', showLens)
], ui.Panel.Layout.flow('horizontal')));
sidebar.add(exploreControls);
sidebar.add(heading('Legend'));
sidebar.add(swatch(COLOURS.irrigated, 'Irrigated crop'));
sidebar.add(swatch(COLOURS.rainfed, 'Rainfed crop (winter)'));
sidebar.add(swatch(COLOURS.high, 'High-priority 1 km cell', true));
sidebar.add(swatch(COLOURS.medium, 'Medium-priority 1 km cell', true));
sidebar.add(ui.Label('Water source of irrigated fields (layer off by default):', { fontSize: '11px', margin: '8px 0 0 0' }));
sidebar.add(swatch(COLOURS.groundwater, 'Likely groundwater'));
sidebar.add(swatch(COLOURS.surface, 'Likely surface water'));
sidebar.add(swatch(COLOURS.unknown, 'Source to be checked'));
sidebar.add(heading('Selected place'));
sidebar.add(info);
info.add(ui.Label('Click the map to see why a cell ranks where it does, and how green that spot was.', { fontSize: '12px' }));

function newMap() {
  var map = ui.Map();
  map.setOptions('HYBRID');
  map.setControlVisibility({ layerList: true, zoomControl: true, mapTypeControl: false, fullscreenControl: false });
  map.style().set('cursor', 'crosshair');
  return map;
}

var exploreMap = newMap();
exploreMap.onClick(function (coords) { describe(coords, WET_YEAR, yearSelect.getValue()); });

var wetMap = newMap();
var droughtMap = newMap();
ui.Map.Linker([wetMap, droughtMap]);
wetMap.add(ui.Label(WET_YEAR + ' · wet year: almost every field is green', { position: 'top-left', fontWeight: 'bold' }));
droughtMap.add(ui.Label(DROUGHT_YEAR + ' · drought: only watered fields stay green', { position: 'top-right', fontWeight: 'bold' }));
[wetMap, droughtMap].forEach(function (map) {
  map.onClick(function (coords) { describe(coords, WET_YEAR, DROUGHT_YEAR); });
});
var lens = ui.SplitPanel({ firstPanel: wetMap, secondPanel: droughtMap, wipe: true, style: { stretch: 'both' } });

function showExplore() {
  var year = yearSelect.getValue();
  var season = seasonSelect.getValue();
  exploreControls.style().set('shown', true);
  exploreMap.layers().reset([
    ui.Map.Layer(cropLayer(year, season), {}, season + ' crops ' + year),
    ui.Map.Layer(waterGroupLayer(year, season), {}, 'Water source of irrigated fields', false),
    ui.Map.Layer(confidenceLayer(year), {}, 'Model confidence (winter)', false),
    ui.Map.Layer(cellOutlines, {}, 'Priority cells')
  ]);
  ui.root.widgets().reset([sidebar, exploreMap]);
}

function showLens() {
  exploreControls.style().set('shown', false);
  wetMap.layers().reset([ui.Map.Layer(cropLayer(WET_YEAR, 'Winter'), {}, 'Winter crops ' + WET_YEAR)]);
  droughtMap.layers().reset([
    ui.Map.Layer(cropLayer(DROUGHT_YEAR, 'Winter'), {}, 'Winter crops ' + DROUGHT_YEAR),
    ui.Map.Layer(cellOutlines, {}, 'Priority cells')
  ]);
  ui.root.widgets().reset([sidebar, lens]);
}

function describe(coords, yearA, yearB) {
  var point = ee.Geometry.Point([coords.lon, coords.lat]);
  info.clear();
  info.add(ui.Label('Loading…', { color: '#' + COLOURS.muted }));
  cells.filterBounds(point).limit(1).evaluate(function (found) {
    info.clear();
    if (found && found.features.length) {
      var p = found.features[0].properties;
      info.add(ui.Label(p.priority + ' priority' + (p.district ? ' · ' + p.district : ''), { fontWeight: 'bold', fontSize: '15px' }));
      info.add(ui.Label('Why: ' + REASONS[p.reason_1] + '; ' + REASONS[p.reason_2] + '.'));
      if (p.possible_well_failure) {
        info.add(ui.Label('Groundwater irrigation collapsed compared with similar seasons (' + p.failure_basis +
          '): wells here may have failed.', { color: '#' + COLOURS.high }));
      }
      if (p.source_to_check) info.add(ui.Label('Part of the irrigation here has an unclear water source.'));
      info.add(ui.Label('Model confidence: ' + Math.round(p.confidence) + '%', { color: '#' + COLOURS.muted }));
    } else {
      info.add(ui.Label('Not a priority cell.', { color: '#' + COLOURS.muted }));
    }
    info.add(ndviChart(point, yearA, yearB === yearA ? DROUGHT_YEAR : yearB));
    info.add(ui.Label('Open this spot in Google Maps', {}, 'https://www.google.com/maps?q=' + coords.lat + ',' + coords.lon));
  });
}

// setCenter, not centerObject: these maps are not on screen yet, and centerObject is
// ignored for a map that has not been drawn.
[exploreMap, wetMap, droughtMap].forEach(function (map) { map.setCenter(41.0, 36.95, 9); });
showExplore();
