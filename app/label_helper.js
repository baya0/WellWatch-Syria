/**
 * WellWatch labeling helper (Code Editor script, for the team only).
 *
 * Type a site id or step with Previous/Next. The chart shows the spot's monthly
 * greenness in the chart years together, which is what the labeling rules ask you
 * to compare. Layers show the season you are
 * labeling. Display only: the features the model uses are built in Python.
 *
 * Needs a site asset made by `wellwatch push-sites`. For the training labels keep
 * the settings below. For a blind spot check of the 2026 map, set
 * SITES_ASSET = 'spotcheck_2026' and CHART_YEARS = [2025, 2026], and keep the
 * WellWatch map layers closed while you label.
 */

var ROOT = 'projects/zinc-hour-472919-b2/assets/wellwatch/';
var SITES_ASSET = 'sites';
var CHART_YEARS = [2019, 2021, 2025];
// Rain of each season, from `wellwatch drought`; add the spot-check year when you use one.
var YEAR_NOTES = {2019: 'wet', 2021: 'drought', 2025: 'drought'};
var SERIES_COLOURS = ['#898781', '#eb6834', '#2a78d6', '#1baf7a'];
var CLEAR = 0.6;
var MONTHS = ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep'];
var NDVI_VIS = {min: 0, max: 0.8, palette: ['8c510a', 'f6e8c3', 'c7e9c0', '1a9850', '00441b']};

var sites = ee.FeatureCollection(ROOT + SITES_ASSET);
var CLOUD_SCORE = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var NO_SCENE = ee.ImageCollection([ee.Image.constant(0).rename('ndvi').toFloat().updateMask(0)]);

function clearScenes(region, start, end) {
  var sr = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(start, end);
  var toa = ee.ImageCollection('COPERNICUS/S2_HARMONIZED').filterBounds(region).filterDate(start, end);
  return ee.ImageCollection(ee.Algorithms.If(sr.size().gt(0), sr, toa))
    .linkCollection(CLOUD_SCORE, ['cs_cdf'])
    .map(function (img) {
      var clear = img.updateMask(img.select('cs_cdf').gte(CLEAR));
      return clear.addBands(clear.normalizedDifference(['B8', 'B4']).rename('ndvi'));
    });
}

function monthlyNdvi(point, year) {
  var area = point.buffer(20);
  var first = ee.Date.fromYMD(year - 1, 10, 1);
  return ee.List.sequence(0, 11).map(function (i) {
    var start = first.advance(i, 'month');
    // Cast first: normalizedDifference gives Float<-1, 1>, NO_SCENE is a plain Float, and
    // Earth Engine refuses to merge images whose band types differ.
    var scenes = clearScenes(area, start, start.advance(1, 'month')).select('ndvi')
      .map(function (img) { return img.toFloat(); });
    var median = scenes.merge(NO_SCENE).median();
    return median.reduceRegion(ee.Reducer.mean(), area, 10).get('ndvi');
  });
}

function seriesName(year) {
  return YEAR_NOTES[year] ? year + ' (' + YEAR_NOTES[year] + ')' : String(year);
}

// The numbers the labeling rules use, read from the same monthly series as the chart.
// It shows values only and never suggests a class: the label stays the labeler's call.
var MONTH_INDEX = {nov: 1, may: 7, apr: 6, jul: 9, aug: 10};

function round2(v) { return v === null || v === undefined ? null : Math.round(v * 100) / 100; }

function numbersRow(values) {
  var winter = values.slice(MONTH_INDEX.nov, MONTH_INDEX.may + 1).filter(function (v) { return v !== null; });
  var summer = [values[MONTH_INDEX.jul], values[MONTH_INDEX.aug]].filter(function (v) { return v !== null; });
  return {
    peak: winter.length ? round2(Math.max.apply(null, winter)) : null,
    apr: round2(values[MONTH_INDEX.apr]),
    may: round2(values[MONTH_INDEX.may]),
    summer: summer.length ? round2(summer.reduce(function (a, b) { return a + b; }, 0) / summer.length) : null
  };
}

function cell(text, bold) {
  return ui.Label(text, {width: '72px', margin: '2px 4px', fontSize: '12px', fontWeight: bold ? 'bold' : 'normal'});
}

function numbersTable(seriesValues) {
  var table = ui.Panel();
  table.add(ui.Panel([cell('Year', true), cell('Winter peak', true), cell('April', true), cell('May', true), cell('Jul-Aug', true)],
    ui.Panel.Layout.flow('horizontal')));
  CHART_YEARS.forEach(function (y, k) {
    var r = numbersRow(seriesValues[k]);
    var show = function (v) { return v === null ? '-' : v.toFixed(2); };
    table.add(ui.Panel([cell(seriesName(y), true), cell(show(r.peak)), cell(show(r.apr)), cell(show(r.may)), cell(show(r.summer))],
      ui.Panel.Layout.flow('horizontal')));
  });
  table.add(ui.Label('"-" = no clear image that month. Values are monthly NDVI; the decision is yours.',
    {fontSize: '10px', color: '#52514e'}));
  return table;
}

// April true colour of each chart year around the site, side by side, with the site circled.
function aprilThumbs(point) {
  var region = point.buffer(600).bounds();
  var ring = ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(point.buffer(40))]), 1, 2)
    .visualize({palette: ['ff0000']});
  var row = ui.Panel([], ui.Panel.Layout.flow('horizontal'));
  CHART_YEARS.forEach(function (y) {
    var april = clearScenes(point.buffer(1000), ee.Date.fromYMD(y, 4, 1), ee.Date.fromYMD(y, 5, 1))
      .select(['B4', 'B3', 'B2']).median().visualize({min: 0, max: 3000});
    row.add(ui.Panel([
      ui.Thumbnail({image: april.blend(ring), params: {region: region, dimensions: 128, format: 'png'},
        style: {margin: '2px'}}),
      ui.Label('April ' + y, {fontSize: '11px', margin: '0 2px', textAlign: 'center'})
    ]));
  });
  return row;
}

function yearsChart(series) {
  var rows = ee.FeatureCollection(ee.List.sequence(0, 11).map(function (i) {
    var props = {month: ee.List(MONTHS).get(i)};
    CHART_YEARS.forEach(function (y, k) { props['y' + y] = ee.List(series[k]).get(i); });
    return ee.Feature(null, props);
  }));
  return ui.Chart.feature.byFeature(rows, 'month', CHART_YEARS.map(function (y) { return 'y' + y; }))
    .setSeriesNames(CHART_YEARS.map(seriesName))
    .setOptions({
      title: 'Monthly NDVI at this site',
      colors: SERIES_COLOURS.slice(0, CHART_YEARS.length),
      vAxis: {viewWindow: {min: -0.1, max: 0.9}},
      lineWidth: 2,
      pointSize: 3
    });
}

var panel = ui.Panel({style: {width: '440px', padding: '8px 12px'}});
var idBox = ui.Textbox({placeholder: 'site_id', style: {width: '90px'}});
var yearSelect = ui.Select({items: CHART_YEARS.map(String), value: String(CHART_YEARS[CHART_YEARS.length - 1]), onChange: show});
var status = ui.Label('');
var chartBox = ui.Panel();
var numbersBox = ui.Panel();
var thumbsBox = ui.Panel();
var links = ui.Panel();
var request = 0;  // only the latest Show may write its results into the panel

panel.add(ui.Label('WellWatch labeling helper', {fontWeight: 'bold', fontSize: '16px'}));
panel.add(ui.Panel([
  idBox,
  yearSelect,
  ui.Button('Show', show),
  ui.Button('◀', function () { step(-1); }),
  ui.Button('▶', function () { step(1); })
], ui.Panel.Layout.flow('horizontal')));
panel.add(status).add(chartBox).add(numbersBox).add(thumbsBox).add(links);
panel.add(ui.Label(
  'Winter: fallow if it never greens; in a drought year a crop still green in April and early May is irrigated. ' +
  'Summer: green in July-August means irrigated. Mark low confidence when unsure.', {fontSize: '11px', color: '#52514e'}));
ui.root.insert(0, panel);
Map.setOptions('SATELLITE');

function step(delta) {
  var current = parseInt(idBox.getValue(), 10) || 0;
  idBox.setValue(String(Math.max(1, current + delta)));
  show();
}

function show() {
  var id = parseInt(idBox.getValue(), 10);
  if (!id) return;
  var year = parseInt(yearSelect.getValue(), 10);
  var site = ee.Feature(sites.filter(ee.Filter.eq('site_id', id)).first());
  var point = site.geometry();
  var area = point.buffer(2500);
  var month = function (m) { return ee.Date.fromYMD(year, m, 1); };

  Map.layers().reset();
  Map.centerObject(point, 16);
  Map.addLayer(clearScenes(area, month(4), month(5)).select(['B4', 'B3', 'B2']).median(), {min: 0, max: 3000}, 'True colour, April', false);
  Map.addLayer(clearScenes(area, month(7), month(9)).select(['B4', 'B3', 'B2']).median(), {min: 0, max: 3000}, 'True colour, July-August', false);
  Map.addLayer(clearScenes(area, month(4), month(5)).select('ndvi').median(), NDVI_VIS, 'NDVI April');
  Map.addLayer(clearScenes(area, month(5), month(6)).select('ndvi').median(), NDVI_VIS, 'NDVI May', false);
  Map.addLayer(clearScenes(area, month(7), month(9)).select('ndvi').median(), NDVI_VIS, 'NDVI July-August', false);
  Map.addLayer(ee.FeatureCollection([site]).style({color: 'ff0000', pointSize: 6, fillColor: '00000000'}), {}, 'Site ' + id);

  status.setValue('Site ' + id + ', labeling ' + year + ': winter Nov ' + (year - 1) + ' - May ' + year + ', summer Jun-Sep ' + year);
  var mine = ++request;
  var series = CHART_YEARS.map(function (y) { return monthlyNdvi(point, y); });
  chartBox.clear();
  chartBox.add(yearsChart(series));
  numbersBox.clear();
  numbersBox.add(ui.Label('Computing the numbers...', {fontSize: '11px', color: '#52514e'}));
  ee.List(series).evaluate(function (values, error) {
    if (mine !== request) return;
    numbersBox.clear();
    numbersBox.add(error ? ui.Label('Numbers failed: ' + error, {color: 'b00020'}) : numbersTable(values));
  });
  thumbsBox.clear();
  thumbsBox.add(aprilThumbs(point));
  links.clear();
  point.coordinates().evaluate(function (xy) {
    if (mine !== request) return;
    links.add(ui.Label('Google Maps satellite view', {}, 'https://www.google.com/maps?q=' + xy[1] + ',' + xy[0] + '&t=k'));
    links.add(ui.Label(xy[1].toFixed(5) + ', ' + xy[0].toFixed(5) + ' (paste into Google Earth Pro, then use historical imagery)',
      {fontSize: '11px', color: '#52514e'}));
  });
}
