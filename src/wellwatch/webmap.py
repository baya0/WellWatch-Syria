"""The backup web map: static pages that Python builds and any browser opens.

No server runs and no key is needed to open it. Crop maps are fetched from Earth
Engine once, as transparent PNG overlays; the places to check come from
``hotspots.rank``. Two pages:

    index.html   places to check, the reasons for each, crop maps by season
    lens.html    the drought lens: the same fields in a wet and a drought year, side by side
"""

from __future__ import annotations

import json
import math
import shutil
import urllib.request
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .deliver import REASONS

PRIORITY_COLOURS = {"High": "#d03b3b", "Medium": "#fab219"}
IRRIGATED, RAINFED = "2a78d6", "eb6834"
NORMAL_BAR, DROUGHT_BAR = "#2a78d6", "#eb6834"
SATELLITE = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    "Imagery: Esri, Maxar, Earthstar Geographics",
)
LIGHT = ("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", "© OpenStreetMap contributors © CARTO")
LAYERS_INDEX = "layers/layers.json"


# Crop maps from Earth Engine ------------------------------------------------------


def crop_images(season_map) -> dict:
    """Winter (rainfed orange, irrigated blue) and summer (irrigated blue) as RGB images."""
    winter = season_map.select("winter_class")
    return {
        "winter": winter.updateMask(winter.gt(0)).visualize(min=1, max=2, palette=[RAINFED, IRRIGATED]),
        "summer": season_map.select("summer_class").eq(1).selfMask().visualize(palette=[IRRIGATED]),
    }


def download_layers(years, region, cfg: Config, site: Path, *, width: int = 3000, prefix: str = "") -> list[dict]:
    """Save each season's crop map as a transparent PNG next to the pages, once."""
    import ee

    from .mapping import map_name

    ring = region.bounds().coordinates().getInfo()[0]
    lons, lats = [p[0] for p in ring], [p[1] for p in ring]
    bounds = [[min(lats), min(lons)], [max(lats), max(lons)]]
    folder = site / "layers"
    folder.mkdir(parents=True, exist_ok=True)
    layers = []
    for year in years:
        for season, image in crop_images(ee.Image(cfg.asset(map_name(year)))).items():
            name = f"{prefix}{season}_{year}.png"
            # Web Mercator, so the picture lines up exactly with the basemap tiles.
            url = image.getThumbURL(
                {"region": region.bounds(), "dimensions": width, "format": "png", "crs": "EPSG:3857"}
            )
            urllib.request.urlretrieve(url, folder / name)
            layers.append({"file": f"layers/{name}", "bounds": bounds, "year": int(year), "season": season})
    index = site / LAYERS_INDEX
    known = json.loads(index.read_text()) if index.exists() else []
    merged = {layer["file"]: layer for layer in known + layers}
    index.write_text(json.dumps(list(merged.values()), indent=1))
    return layers


# The places to check -----------------------------------------------------------------


def cells_geojson(ranked: pd.DataFrame, years, drought_years) -> dict:
    """High and Medium cells as 1 km squares, each with a popup that explains its rank."""
    years, droughts = sorted(years), set(drought_years)
    features = []
    for rank, r in enumerate(ranked.itertuples(index=False), start=1):
        if r.priority == "Low":
            continue
        district = r.district if isinstance(getattr(r, "district", None), str) else ""
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [_square(r.lon, r.lat)]},
                "properties": {
                    "rank": rank,
                    "priority": r.priority,
                    "district": district,
                    "label": f"#{rank} · {r.priority}" + (f" · {district}" if district else ""),
                    "popup": _popup(r, rank, district, years, droughts),
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _square(lon: float, lat: float, km: float = 1.0) -> list[list[float]]:
    dy = km / 2 / 110.574
    dx = km / 2 / (111.320 * math.cos(math.radians(lat)))
    corners = [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy), (-dx, -dy)]
    return [[round(lon + x, 5), round(lat + y, 5)] for x, y in corners]


def _popup(r, rank: int, district: str, years, droughts) -> str:
    why_en = f"{REASONS['en'][r.reason_1]}; {REASONS['en'][r.reason_2]}"
    why_ar = f"{REASONS['ar'][r.reason_1]}؛ {REASONS['ar'][r.reason_2]}"
    flags = ""
    if r.possible_well_failure:
        flags += (
            '<div style="color:#a61b1b">Groundwater irrigation collapsed compared with similar seasons '
            f"({escape(r.failure_basis)}): wells may have failed.</div>"
        )
    if r.source_to_check:
        flags += "<div>Part of the irrigation here has an unclear water source.</div>"
    values = [float(getattr(r, f"gw_w{y}")) for y in years]
    link = f"https://www.google.com/maps?q={r.lat:.5f},{r.lon:.5f}&t=k"
    place = f" · {escape(district)}" if district else ""
    return (
        '<div style="font:12px/1.4 system-ui,sans-serif;max-width:320px">'
        f'<div style="font-size:14px;font-weight:600">#{rank} · {r.priority} priority{place}</div>'
        f"<div>Why: {escape(why_en)}.</div>"
        f'<div dir="rtl" style="color:#52514e">{escape(why_ar)}</div>{flags}'
        f'<div style="margin-top:6px">{_bars(values, years, droughts)}</div>'
        '<div style="color:#52514e;font-size:11px">Share of the cell irrigated from likely groundwater each winter; '
        "orange bars are drought years.</div>"
        f'<div style="margin-top:4px">Model confidence {r.confidence:.0f}% · '
        f'<a href="{link}" target="_blank" rel="noopener">satellite view</a></div></div>'
    )


def _bars(values, years, droughts) -> str:
    """A tiny SVG bar chart; hovering a bar shows its year and value."""
    top = max(max(values), 0.05)
    bar, gap, head, height = 12, 4, 12, 44
    marks = []
    for i, (value, year) in enumerate(zip(values, years, strict=True)):
        h = max(1, round(height * value / top))
        colour = DROUGHT_BAR if year in droughts else NORMAL_BAR
        marks.append(
            f'<rect x="{i * (bar + gap)}" y="{head + height - h}" width="{bar}" height="{h}" rx="2" fill="{colour}">'
            f"<title>{year}: {value:.0%}</title></rect>"
        )
    width = len(years) * (bar + gap) - gap
    bottom = head + height + 12
    axis = (
        f'<text x="0" y="{bottom}" font-size="9" fill="#52514e">{years[0]}</text>'
        f'<text x="{width}" y="{bottom}" font-size="9" fill="#52514e" text-anchor="end">{years[-1]}</text>'
        f'<text x="0" y="9" font-size="9" fill="#52514e">highest {top:.0%}</text>'
    )
    return f'<svg width="{width}" height="{bottom + 2}" role="img">{"".join(marks)}{axis}</svg>'


# Pages -------------------------------------------------------------------------------


def build_site(
    ranked: pd.DataFrame,
    years,
    drought_years,
    cfg: Config,
    site: Path,
    *,
    wet_year: int | None = None,
    downloads=(),
) -> list[Path]:
    """Write index.html (and lens.html when crop maps are there) into ``site``."""
    site.mkdir(parents=True, exist_ok=True)
    cells = cells_geojson(ranked, years, drought_years)
    (site / "hotspots.geojson").write_text(json.dumps(cells), encoding="utf-8")
    files = site / "files"
    files.mkdir(exist_ok=True)
    links = []
    for path in map(Path, downloads):
        shutil.copy(path, files / path.name)
        links.append(f"files/{path.name}")

    index = site / LAYERS_INDEX
    layers = json.loads(index.read_text()) if index.exists() else []
    written = [site / "hotspots.geojson"]
    pilot = [layer for layer in layers if layer["file"].startswith("layers/pilot_")]
    drought = max(drought_years) if drought_years else None
    has_lens = wet_year is not None and {wet_year, drought} <= {layer["year"] for layer in pilot}

    main = _main_page(cells, [layer for layer in layers if layer not in pilot], cfg, links, has_lens)
    main.save(site / "index.html")
    written.append(site / "index.html")
    if has_lens:
        _lens_page(pilot, wet_year, drought, cfg).save(site / "lens.html")
        written.append(site / "lens.html")
    return written


def _linked_overlay(layer: dict, **kwargs):
    """An image overlay that links its PNG instead of copying it into the page."""
    import folium

    overlay = folium.raster_layers.ImageOverlay(image=np.zeros((1, 1, 4)), bounds=layer["bounds"], **kwargs)
    overlay.url = layer["file"]
    return overlay


def _satellite(target) -> None:
    import folium

    folium.TileLayer(SATELLITE[0], attr=SATELLITE[1], name="Satellite").add_to(target)


def _main_page(cells: dict, layers: list[dict], cfg: Config, links: list[str], has_lens: bool):
    import folium

    west, south, east, north = cfg.region.study_bbox
    m = folium.Map(location=[(south + north) / 2, (west + east) / 2], zoom_start=9, tiles=None, control_scale=True)
    _satellite(m)
    folium.TileLayer(LIGHT[0], attr=LIGHT[1], name="Light map").add_to(m)
    newest = max((layer["year"] for layer in layers), default=None)
    for layer in sorted(layers, key=lambda x: (x["year"], x["season"])):
        _linked_overlay(
            layer,
            name=f"{layer['season'].capitalize()} crops {layer['year']}",
            opacity=0.85,
            show=layer["year"] == newest and layer["season"] == "winter",
        ).add_to(m)
    folium.GeoJson(
        cells,
        name="Places to check (1 km cells)",
        style_function=lambda f: {
            "color": PRIORITY_COLOURS[f["properties"]["priority"]],
            "weight": 2 if f["properties"]["priority"] == "High" else 1,
            "fillColor": PRIORITY_COLOURS[f["properties"]["priority"]],
            "fillOpacity": 0.08,
        },
        highlight_function=lambda f: {"weight": 3, "fillOpacity": 0.3},
        tooltip=folium.GeoJsonTooltip(fields=["label"], labels=False),
        popup=folium.GeoJsonPopup(fields=["popup"], labels=False, max_width=340),
    ).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    m.get_root().header.add_child(folium.Element(f"<title>WellWatch Syria · {escape(cfg.region.name)}</title>"))
    m.get_root().html.add_child(folium.Element(_panel(cfg, links, has_lens)))
    return m


def _panel(cfg: Config, links: list[str], has_lens: bool) -> str:
    items = ['<a href="lens.html">Drought lens</a>'] if has_lens else []
    names = {".xlsx": "Excel list", ".kml": "Google Earth", ".csv": "CSV"}
    items += [f'<a href="{href}">{names.get(Path(href).suffix, Path(href).name)}</a>' for href in links]
    items.append('<a href="hotspots.geojson">GeoJSON</a>')
    if cfg.publish.repository:  # leave it empty in the config when the code is not online
        items.append(f'<a href="{cfg.publish.repository}">Code</a>')
    swatch = '<span style="display:inline-block;width:12px;height:12px;margin:0 6px -2px 0;{}"></span>'
    legend = "".join(
        f"<div>{swatch.format(style)}{text}</div>"
        for style, text in [
            (f"border:2px solid {PRIORITY_COLOURS['High']}", "High priority 1 km cell"),
            (f"border:1px solid {PRIORITY_COLOURS['Medium']}", "Medium priority 1 km cell"),
            (f"background:#{IRRIGATED}", "Irrigated crop (season layers)"),
            (f"background:#{RAINFED}", "Rainfed crop (winter layers)"),
        ]
    )
    return f"""
<style>
  .ww-panel {{ position: fixed; left: 12px; bottom: 48px; z-index: 1000; max-width: 340px; background: #fcfcfb;
    color: #1b2430; border-radius: 8px; box-shadow: 0 1px 6px rgba(0,0,0,.25); padding: 10px 14px;
    font: 12.5px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }}
  .ww-panel summary {{ font-size: 17px; font-weight: 700; cursor: pointer; }}
  .ww-panel p {{ margin: 6px 0; }}
  .ww-panel a {{ color: #1c5cab; }}
  .ww-muted {{ color: #52514e; }}
  @media (max-width: 600px) {{ .ww-panel {{ max-width: calc(100% - 48px); }} }}
</style>
<details class="ww-panel" open>
  <summary>WellWatch Syria</summary>
  <p class="ww-muted">Places to check first for groundwater pressure · {escape(cfg.region.name)}</p>
  <p>Wells cannot be seen from space, but watered crops can. Fields that stay green in drought springs or in the
  rainless summer, far from flowing water, are most likely irrigated from wells. Cells rank high where that
  irrigation stays high, persists, or grows when the rain fails. Click a cell to see why.</p>
  <p dir="rtl">هذه الخريطة تحدد مناطق للتحقق الميداني، وليست قياساً لمستوى المياه الجوفية.</p>
  {legend}
  <p>{" · ".join(items)}</p>
  <p class="ww-muted">1 km cells only, never individual farms.</p>
</details>"""


def _lens_page(pilot_layers: list[dict], wet_year: int, drought_year: int, cfg: Config):
    import folium
    from folium.plugins import DualMap

    west, south, east, north = cfg.region.pilot_bbox
    lens = DualMap(location=[(south + north) / 2, (west + east) / 2], zoom_start=11, tiles=None, layout="horizontal")
    for side, year in ((lens.m1, wet_year), (lens.m2, drought_year)):
        _satellite(side)
        for layer in pilot_layers:
            if layer["year"] == year and layer["season"] == "winter":
                _linked_overlay(layer, name=f"Winter crops {year}", opacity=0.85).add_to(side)
    label = (
        '<div style="position:fixed;top:10px;{side}:60px;z-index:1000;background:#fcfcfb;padding:6px 10px;'
        'border-radius:6px;font:600 13px system-ui,sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.25)">{text}</div>'
    )
    root = lens.get_root()
    root.header.add_child(folium.Element("<title>WellWatch Syria · drought lens</title>"))
    root.html.add_child(
        folium.Element(label.format(side="left", text=f"{wet_year}: wet year, almost every field is green"))
    )
    root.html.add_child(
        folium.Element(label.format(side="right", text=f"{drought_year}: drought, only watered fields stay green"))
    )
    root.html.add_child(
        folium.Element(
            '<a href="index.html" style="position:fixed;bottom:24px;left:12px;z-index:1000;background:#fcfcfb;'
            'padding:6px 10px;border-radius:6px;font:13px system-ui,sans-serif">← Places to check</a>'
        )
    )
    return lens
