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
var YEARS = ['2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025', '2026'];
var PREVIEW = false; // true shows the 'first version' notice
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
  return cell.set('style', { color: colour, fillColor: colour.cat('22'), width: width });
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
      // Cast: normalizedDifference gives Float<-1, 1>, NO_SCENE is a plain Float, and
      // Earth Engine refuses to merge images whose band types differ.
      return img.updateMask(img.select('cs_cdf').gte(CLEAR)).normalizedDifference(['B8', 'B4']).rename('ndvi').toFloat();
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
// Written for people who have never used a satellite map: plain words first, the
// technical layers only in the Layers menu.

var PLAIN_REASONS = {
  drought_share: 'a lot of land here is watered from wells even when the rain fails',
  summer_share: 'crops are watered here in summer, when there is no rain, far from rivers',
  persistence: 'land here is watered almost every year',
  drought_gain: 'more land is watered in dry years than in wet ones'
};

function prettyDistrict(name) {
  return name ? String(name).replace(/_/g, ' ') : '';
}

function pct(share) {
  return Math.round(100 * share) + '%';
}

var droughtYearsShown = DROUGHT_YEARS.filter(function (y) { return YEARS.indexOf(y) >= 0; });

var sidebar = ui.Panel({ style: { width: '380px', padding: '10px 14px' } });
var info = ui.Panel();
var yearSelect = ui.Select({
  items: YEARS.map(function (y) { return { label: label(y), value: y }; }),
  value: DROUGHT_YEAR,
  onChange: showExplore
});
var seasonSelect = ui.Select({
  items: [{ label: 'Winter (Nov-May)', value: 'Winter' }, { label: 'Summer (Jun-Sep)', value: 'Summer' }],
  value: 'Winter',
  onChange: showExplore
});
var exploreControls = ui.Panel([
  ui.Label('Year', { margin: '6px 8px 0 0' }), yearSelect,
  ui.Label('Season', { margin: '6px 8px 0 10px' }), seasonSelect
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

function step(number, text) {
  return ui.Panel([
    ui.Label(number, { fontWeight: 'bold', fontSize: '14px', color: '#' + COLOURS.irrigated, margin: '2px 8px 2px 0' }),
    ui.Label(text, { fontSize: '12px', margin: '2px 0', width: '300px' })
  ], ui.Panel.Layout.flow('horizontal'));
}

sidebar.add(ui.Label('WellWatch Syria', { fontSize: '22px', fontWeight: 'bold', margin: '0 0 2px 0' }));
sidebar.add(ui.Label('Where are wells most likely draining the groundwater?', { color: '#' + COLOURS.muted, margin: '0 0 8px 0' }));
if (PREVIEW) {
  sidebar.add(ui.Label(
    'First version: 3 years so far (2019, 2025, 2026). The full version with every year since 2017 is coming in December 2026.',
    { fontSize: '11px', color: '#8a5a00', backgroundColor: '#fff4d6', padding: '6px', margin: '4px 0' }));
}

sidebar.add(heading('How to read this map'));
sidebar.add(step('1', 'Red squares are the places to check first. Yellow squares come next. Each square is 1 km by 1 km.'));
sidebar.add(step('2', 'Blue fields were watered. In a drought year the rain is not enough, so a field that stays green is being irrigated, and far from rivers that water usually comes from a well.'));
sidebar.add(step('3', 'Click any square to see, in plain words, why it was chosen.'));
sidebar.add(ui.Label('هذه الخريطة تحدد أماكن يُنصح بالتحقق منها ميدانياً أولاً، وليست قياساً لمستوى المياه الجوفية.',
  { fontSize: '12px', margin: '6px 0 0 0' }));

sidebar.add(ui.Panel([
  ui.Button('Map', showExplore),
  ui.Button('Compare a wet and a dry year', showLens)
], ui.Panel.Layout.flow('horizontal')));
sidebar.add(exploreControls);

sidebar.add(heading('Colours'));
sidebar.add(swatch(COLOURS.high, 'Check first (top 10% of squares)', true));
sidebar.add(swatch(COLOURS.medium, 'Check next (the following 20%)', true));
sidebar.add(swatch(COLOURS.irrigated, 'Watered (irrigated) field'));
sidebar.add(swatch(COLOURS.rainfed, 'Field growing on rain alone (winter)'));
sidebar.add(ui.Label('More layers (water source, model certainty) are in the Layers menu at the top right of the map.',
  { fontSize: '11px', color: '#' + COLOURS.muted }));

sidebar.add(heading('Selected place'));
sidebar.add(info);
info.add(ui.Label('Click a red or yellow square on the map.', { fontSize: '12px' }));

sidebar.add(ui.Label(
  'What this map is not: it does not measure water levels or count wells. It shows where to look first. ' +
  'Built from free Sentinel satellite images and checked against fields labeled by our team.',
  { fontSize: '11px', color: '#' + COLOURS.muted, margin: '14px 0 0 0' }));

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
wetMap.add(ui.Label(WET_YEAR + ', a wet year: almost every field is green from rain', { position: 'top-left', fontWeight: 'bold' }));
droughtMap.add(ui.Label(DROUGHT_YEAR + ', a drought: only watered fields stay green', { position: 'top-right', fontWeight: 'bold' }));
[wetMap, droughtMap].forEach(function (map) {
  map.onClick(function (coords) { describe(coords, WET_YEAR, DROUGHT_YEAR); });
});
var lens = ui.SplitPanel({ firstPanel: wetMap, secondPanel: droughtMap, wipe: true, style: { stretch: 'both' } });
var lensHint = ui.Label('Drag the white bar left and right to compare the two years.',
  { position: 'bottom-right', fontSize: '12px' });
droughtMap.add(lensHint);

function showExplore() {
  var year = yearSelect.getValue();
  var season = seasonSelect.getValue();
  exploreControls.style().set('shown', true);
  exploreMap.layers().reset([
    ui.Map.Layer(cropLayer(year, season), {}, 'Fields, ' + season.toLowerCase() + ' ' + year),
    ui.Map.Layer(waterGroupLayer(year, season), {}, 'Water source of watered fields', false),
    ui.Map.Layer(confidenceLayer(year), {}, 'Model certainty (winter)', false),
    ui.Map.Layer(cellOutlines, {}, 'Squares to check')
  ]);
  ui.root.widgets().reset([sidebar, exploreMap]);
}

function showLens() {
  exploreControls.style().set('shown', false);
  wetMap.layers().reset([ui.Map.Layer(cropLayer(WET_YEAR, 'Winter'), {}, 'Fields, winter ' + WET_YEAR)]);
  droughtMap.layers().reset([
    ui.Map.Layer(cropLayer(DROUGHT_YEAR, 'Winter'), {}, 'Fields, winter ' + DROUGHT_YEAR),
    ui.Map.Layer(cellOutlines, {}, 'Squares to check')
  ]);
  ui.root.widgets().reset([sidebar, lens]);
  // The two maps only take a position once they are on screen: open them where the
  // main map was (the linker keeps them together from then on).
  var c = exploreMap.getCenter().coordinates().getInfo();
  wetMap.setCenter(c[0], c[1], exploreMap.getZoom());
}

function describe(coords, yearA, yearB) {
  var point = ee.Geometry.Point([coords.lon, coords.lat]);
  info.clear();
  info.add(ui.Label('Loading…', { color: '#' + COLOURS.muted }));
  cells.filterBounds(point).limit(1).evaluate(function (found) {
    info.clear();
    if (found && found.features.length) {
      var p = found.features[0].properties;
      var high = p.priority === 'High';
      info.add(ui.Label((high ? 'Check first' : 'Check next') + (p.district ? ' · ' + prettyDistrict(p.district) : ''),
        { fontWeight: 'bold', fontSize: '15px', color: '#' + (high ? COLOURS.high : '9a6a00') }));
      info.add(ui.Label('Main reason: ' + PLAIN_REASONS[p.reason_1] + '.', { fontSize: '12px' }));
      info.add(ui.Label('In the droughts (' + droughtYearsShown.join(', ') + '), about ' + pct(p.drought_share) +
        ' of this square was watered, most likely from wells.', { fontSize: '12px' }));
      info.add(ui.Label('In summer, when it does not rain, about ' + pct(p.summer_share) + ' of it was watered, most likely from wells.',
        { fontSize: '12px' }));
      info.add(ui.Label('More than a tenth of this square was watered in ' + Math.round(p.persistence * YEARS.length) +
        ' of the ' + YEARS.length + ' years shown.', { fontSize: '12px' }));
      if (p.possible_well_failure) {
        info.add(ui.Label('Watering here dropped sharply compared with similar seasons (' + p.failure_basis +
          '): wells here may have dried up.', { color: '#' + COLOURS.high, fontSize: '12px' }));
      }
      if (p.source_to_check) info.add(ui.Label('Part of the water here may come from a river or canal: check the source.', { fontSize: '12px' }));
      info.add(ui.Label('Model certainty: ' + Math.round(p.confidence) + '%', { color: '#' + COLOURS.muted, fontSize: '11px' }));
    } else {
      info.add(ui.Label('This spot is not a square to check. Click a red or yellow square.', { color: '#' + COLOURS.muted, fontSize: '12px' }));
    }
    info.add(ndviChart(point, yearA, yearB === yearA ? DROUGHT_YEAR : yearB));
    info.add(ui.Label('How to read the chart: the higher the line, the greener the spot. If the drought-year line stays high ' +
      'in March-May while the rain was failing, someone watered this field.', { fontSize: '11px', color: '#' + COLOURS.muted }));
    info.add(ui.Label('Open this spot in Google Maps', {}, 'https://www.google.com/maps?q=' + coords.lat + ',' + coords.lon));
  });
}

// setCenter, not centerObject: these maps are not on screen yet, and centerObject is
// ignored for a map that has not been drawn.
[exploreMap, wetMap, droughtMap].forEach(function (map) { map.setCenter(41.0, 36.95, 9); });
showExplore();
