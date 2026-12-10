"""Where does an irrigated field get its water?

Satellites show that a field is watered, not where the water comes from, and REACH
found that even farmers along the Khabur mostly pump from wells. So no land is
masked out. Each pixel gets one of three groups instead:

    1  likely surface water   next to a river reach that actually held water that season
    2  unknown                in between, or near a canal we cannot check from space
    3  likely groundwater     far from any water that flowed that season

Only group 3 counts towards groundwater pressure.
"""

from __future__ import annotations

import ee

from . import catalog, imagery
from .config import Config
from .seasons import Season

SURFACE, UNKNOWN, GROUNDWATER = 1, 2, 3
DISTANCE_SCALE_M = 30


def flowing_water(season: Season, region: ee.Geometry, cfg: Config) -> ee.Image:
    """Pixels on a mapped river or historic water body that showed water that season.

    Requiring water in a good share of clear images keeps briefly flooded fields
    (basin irrigation looks like a lake for a few days) out of the river mask.
    """
    scenes = imagery.sentinel2(
        region,
        season.start,
        season.end,
        cloud_score_min=cfg.imagery.cloud_score_min,
        max_cloudy_pct=cfg.imagery.max_cloudy_pct,
    )
    frequency = scenes.select("mndwi").map(lambda img: ee.Image(img).gt(0).toFloat()).mean()
    rivers = ee.FeatureCollection(cfg.asset(cfg.water_groups.osm_asset)).filter(
        ee.Filter.inList("fclass", ["river", "stream"])
    )
    channels = (
        ee.Image(0)
        .paint(rivers, 1, 3)
        .focalMax(100, "circle", "meters")
        .Or(ee.Image(catalog.JRC_WATER).select("occurrence").unmask(0).gt(0))
    )
    return frequency.gte(cfg.water_groups.min_water_frequency).And(channels).selfMask().rename("water")


def distance_m(mask: ee.Image, utm_epsg: int, max_km: float = 15) -> ee.Image:
    """Distance in metres to the nearest non-zero pixel of ``mask``, capped at ``max_km``."""
    pixels = int(max_km * 1000 / DISTANCE_SCALE_M)
    return (
        mask.unmask(0)
        .gt(0)
        .fastDistanceTransform(pixels, "pixels", "squared_euclidean")
        .sqrt()
        .multiply(DISTANCE_SCALE_M)
        .reproject(crs=f"EPSG:{utm_epsg}", scale=DISTANCE_SCALE_M)
        .unmask(max_km * 1000)
        .rename("distance_m")
    )


def water_group(season: Season, region: ee.Geometry, cfg: Config) -> ee.Image:
    wg = cfg.water_groups
    canals = ee.FeatureCollection(cfg.asset(wg.osm_asset)).filter(ee.Filter.eq("fclass", "canal"))
    to_water = distance_m(flowing_water(season, region, cfg), cfg.region.utm_epsg)
    to_canal = distance_m(ee.Image(0).paint(canals, 1, 2), cfg.region.utm_epsg)
    return (
        ee.Image(UNKNOWN)
        .where(to_water.lte(wg.near_m), SURFACE)
        .where(to_water.gt(wg.far_m).And(to_canal.gt(wg.canal_buffer_m)), GROUNDWATER)
        .rename("water_group")
        .toByte()
        .clip(region)
    )


def asset_name(season: Season, suffix: str = "") -> str:
    return f"wgroup_{season.kind}_{season.year}{suffix}"
