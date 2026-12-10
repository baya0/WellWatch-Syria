"""The feature image: one definition used for training, mapping and checks.

Sampling the training table and classifying the whole region both call
``feature_image``, so the model always sees features computed the same way. The
names below are the contract between Earth Engine, the CSV tables and the models.
"""

from __future__ import annotations

import ee
import numpy as np
import pandas as pd

from . import catalog, imagery
from .config import Config
from .seasons import MONTHS, WINTER_MONTHS, month_start, rain_season

SPECTRAL = tuple(f"{index}_{m}" for index in ("ndvi", "ndmi") for m in MONTHS)
PHENOLOGY = (
    "ndvi_peak",  # highest winter NDVI
    "ndvi_peak_month",  # 0 = November ... 6 = May
    "green_months",  # months above the green threshold
    "ndvi_summer",  # July-August mean: high means an irrigated summer crop
    "ndvi_drop",  # April minus June: rainfed wheat dries earlier
    "ndvi_late",  # May-June mean: irrigated wheat stays green longer
)
RADAR_PERIODS = {"win": (2, 5), "spr": (5, 8), "sum": (8, 11)}  # Dec-Feb, Mar-May, Jun-Aug
RADAR = tuple(f"{band}_{p}" for p in RADAR_PERIODS for band in ("vv", "vh", "cr"))
CONTEXT = ("rain_anom",)  # this season's rain as a fraction of normal

SENTINEL = SPECTRAL + PHENOLOGY + RADAR + CONTEXT
EMBEDDING = tuple(f"A{i:02d}" for i in range(64))
QUALITY = ("n_clear_winter",)

# Year-relative greenness: a value minus that year's median at the training sites. A wet
# year lifts every field, so "green in April" means rainfed in 2019 and irrigated in 2025;
# "greener than this year's typical site" means the same thing in both.
RELATIVE_BASE = (*(f"ndvi_{m}" for m in MONTHS), "ndvi_peak", "ndvi_late", "ndvi_summer", "ndvi_drop")
RELATIVE = tuple(f"rel_{name}" for name in RELATIVE_BASE)
# The models' inputs. ``rain_anom`` is left out: with relative greenness it adds nothing,
# and alone it lets a model learn the year instead of the field.
MODEL_INPUTS = tuple(f for f in SENTINEL if f not in CONTEXT) + RELATIVE


def year_medians(table: pd.DataFrame, missing: float = -99) -> pd.DataFrame:
    """Median of each ``RELATIVE_BASE`` feature per year over the training sites (no labels used)."""
    rows = table[table["test_area"] == 0] if "test_area" in table else table
    return rows[["year", *RELATIVE_BASE]].replace(missing, np.nan).groupby("year").median()


def add_relative(table: pd.DataFrame, medians: pd.DataFrame | None = None, missing: float = -99) -> pd.DataFrame:
    """``table`` with the ``rel_*`` columns. Medians default to the table's own training sites."""
    medians = year_medians(table, missing) if medians is None else medians
    offsets = medians.reindex(table["year"].to_numpy())
    rel = pd.DataFrame(
        table[list(RELATIVE_BASE)].to_numpy() - offsets[list(RELATIVE_BASE)].to_numpy(),
        columns=list(RELATIVE),
        index=table.index,
    )
    rel = rel.where(table[list(RELATIVE_BASE)].ne(missing).to_numpy(), missing)
    out = pd.concat([table.drop(columns=list(RELATIVE), errors="ignore"), rel], axis=1)
    out.attrs = dict(table.attrs)
    return out


def site_medians(image: ee.Image, sites: ee.FeatureCollection, missing: float) -> ee.Dictionary:
    """Per-band median of ``RELATIVE_BASE`` at the training-site points, missing values ignored."""
    base = image.select(list(RELATIVE_BASE))
    return base.updateMask(base.neq(missing)).reduceRegion(
        reducer=ee.Reducer.median(), geometry=sites.geometry(), scale=10, maxPixels=1e8, tileScale=4
    )


def with_relative(image: ee.Image, medians: ee.Dictionary, missing: float) -> ee.Image:
    """``image`` plus the ``rel_*`` bands, computed with ``medians`` from ``site_medians``."""
    base = image.select(list(RELATIVE_BASE))
    offsets = ee.Image.constant(medians.values(list(RELATIVE_BASE))).rename(list(RELATIVE_BASE))
    rel = base.subtract(offsets).where(base.eq(missing), missing).rename(list(RELATIVE))
    return image.addBands(rel.toFloat())


def feature_image(year: int, region: ee.Geometry, cfg: Config, *, embeddings: bool = False) -> ee.Image:
    """All features for agricultural year ``year``, gaps filled, masked outside ``region``."""
    monthly, counts = _monthly_composites(year, region, cfg)
    ndvi = _fill_gaps(monthly, "ndvi")
    ndmi = _fill_gaps(monthly, "ndmi")
    image = ee.Image.cat(
        [
            ndvi,
            ndmi,
            _phenology(ndvi, cfg.imagery.green_ndvi),
            _radar(year, region, cfg.imagery.s1_orbit_pass),
            rain_anomaly(year, cfg.rainfall.baseline),
            counts.select([f"n_{m}" for m in WINTER_MONTHS]).reduce(ee.Reducer.sum()).rename("n_clear_winter"),
        ]
    ).toFloat()
    if embeddings:
        image = image.addBands(embedding_image(year, region))
    # Trees handle a sentinel value well; a masked pixel would silently drop out of the map.
    return image.unmask(cfg.imagery.missing_value).clip(region)


def embedding_image(year: int, region: ee.Geometry) -> ee.Image:
    """AlphaEarth embedding for calendar year ``year``: it covers that spring and summer."""
    return (
        ee.ImageCollection(catalog.ALPHAEARTH)
        .filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .mosaic()
        .select(list(EMBEDDING))
        .toFloat()
    )


def embedding_years(region: ee.Geometry) -> list[int]:
    """Calendar years with AlphaEarth coverage over ``region`` (one server call)."""
    times = ee.ImageCollection(catalog.ALPHAEARTH).filterBounds(region).aggregate_array("system:time_start")
    years = times.map(lambda t: ee.Date(t).get("year")).distinct().sort()
    return [int(y) for y in years.getInfo()]


def rain_anomaly(year: int, baseline: tuple[int, int]) -> ee.Image:
    """October-May rain divided by its baseline mean, per CHIRPS pixel."""
    chirps = ee.ImageCollection(catalog.CHIRPS).select("precipitation")

    def season_total(y: int) -> ee.Image:
        start, end = rain_season(y)
        return chirps.filterDate(start.isoformat(), end.isoformat()).sum()

    normal = ee.ImageCollection([season_total(y) for y in range(baseline[0], baseline[1] + 1)]).mean()
    # Force the arithmetic onto the 5.5 km CHIRPS grid; without this, Earth Engine would
    # sum thirty years of daily rain again for every 10 m pixel of the map.
    return season_total(year).divide(normal).rename("rain_anom").reproject(crs="EPSG:4326", scale=5566)


def _monthly_composites(year: int, region: ee.Geometry, cfg: Config) -> tuple[ee.Image, ee.Image]:
    medians, counts = [], []
    for i, month in enumerate(MONTHS):
        scenes = imagery.sentinel2(
            region,
            month_start(year, i),
            month_start(year, i + 1),
            cloud_score_min=cfg.imagery.cloud_score_min,
            max_cloudy_pct=cfg.imagery.max_cloudy_pct,
        ).select(["ndvi", "ndmi"])
        # An empty, fully masked image keeps the bands alive in months without a clear scene.
        # Cast first: normalizedDifference gives Float<-1, 1>, and Earth Engine refuses to
        # reduce a collection whose images disagree on a band's type.
        padded = scenes.map(lambda img: ee.Image(img).toFloat()).merge(
            ee.ImageCollection([imagery.no_data(["ndvi", "ndmi"])])
        )
        medians.append(padded.median().rename([f"ndvi_{month}", f"ndmi_{month}"]))
        counts.append(padded.select("ndvi").count().rename(f"n_{month}"))
    return ee.Image.cat(medians), ee.Image.cat(counts)


def _fill_gaps(monthly: ee.Image, index: str) -> ee.Image:
    """Fill a missing month with the mean of its neighbours, or with either neighbour."""
    names = [f"{index}_{m}" for m in MONTHS]
    filled = []
    for i, name in enumerate(names):
        before = monthly.select(names[max(i - 1, 0)])
        after = monthly.select(names[min(i + 1, len(names) - 1)])
        filled.append(
            monthly.select(name).unmask(before.add(after).divide(2)).unmask(before).unmask(after).rename(name)
        )
    return ee.Image.cat(filled)


def _phenology(ndvi: ee.Image, green: float) -> ee.Image:
    winter = ndvi.select([f"ndvi_{m}" for m in WINTER_MONTHS])
    return ee.Image.cat(
        [
            winter.reduce(ee.Reducer.max()).rename("ndvi_peak"),
            winter.unmask(-1).toArray().arrayArgmax().arrayGet([0]).toFloat().rename("ndvi_peak_month"),
            ndvi.gt(green).reduce(ee.Reducer.sum()).toFloat().rename("green_months"),
            ndvi.select(["ndvi_jul", "ndvi_aug"]).reduce(ee.Reducer.mean()).rename("ndvi_summer"),
            ndvi.select("ndvi_apr").subtract(ndvi.select("ndvi_jun")).rename("ndvi_drop"),
            ndvi.select(["ndvi_may", "ndvi_jun"]).reduce(ee.Reducer.mean()).rename("ndvi_late"),
        ]
    )


def _radar(year: int, region: ee.Geometry, orbit_pass: str) -> ee.Image:
    bands = []
    for period, (first, last) in RADAR_PERIODS.items():
        scenes = imagery.sentinel1(region, month_start(year, first), month_start(year, last), orbit_pass=orbit_pass)
        mean = (
            scenes.map(lambda img: ee.Image(img).toFloat())
            .merge(ee.ImageCollection([imagery.no_data(["VV", "VH"])]))
            .mean()
        )
        vv, vh = mean.select("VV"), mean.select("VH")
        bands += [vv.rename(f"vv_{period}"), vh.rename(f"vh_{period}"), vh.subtract(vv).rename(f"cr_{period}")]
    return ee.Image.cat(bands)
