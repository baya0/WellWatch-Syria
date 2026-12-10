"""Where to label, and how to split the work.

Candidate sites are drawn at random inside twelve strata (distance to a river x
rainfall zone x cropland or open land), so the labels cover the whole range of
conditions the model will meet. Tal Tamer sites are drawn separately and only ever
used as the final test.
"""

from __future__ import annotations

import math

import ee
import numpy as np
import pandas as pd

from . import catalog
from .config import Config
from .gee import Areas
from .water import distance_m

SHEET_COLUMNS = [
    "site_id",
    "lon",
    "lat",
    "stratum",
    "test_area",
    "block_id",
    "year",
    "labeler",
    "second_labeler",
    "winter_class",
    "winter_conf",
    "summer_class",
    "summer_conf",
    "evidence",
    "drop",
    "notes",
]


def strata(areas: Areas, cfg: Config) -> ee.Image:
    """Stratum codes 0-11: 4 x river band + 2 x wetter zone + (1 if open land, 0 if cropland)."""
    land_cover = ee.ImageCollection(catalog.WORLDCOVER).first()
    open_land = land_cover.eq(catalog.WORLDCOVER_OPEN[0]).Or(land_cover.eq(catalog.WORLDCOVER_OPEN[1]))
    land = ee.Image(-1).where(land_cover.eq(catalog.WORLDCOVER_CROPLAND), 0).where(open_land, 1)

    rivers = ee.FeatureCollection(cfg.asset(cfg.water_groups.osm_asset)).filter(ee.Filter.eq("fclass", "river"))
    to_river = distance_m(ee.Image(0).paint(rivers, 1, 2), cfg.region.utm_epsg)
    river_band = ee.Image(0).where(to_river.gt(1000), 1).where(to_river.gt(5000), 2)

    rain = ee.ImageCollection(catalog.CHIRPS).filterDate("1991-01-01", "2021-01-01").sum().divide(30)
    median_rain = rain.reduceRegion(ee.Reducer.median(), areas.study, 5566).get("precipitation")
    wetter = rain.gt(ee.Number(median_rain))

    return river_band.multiply(4).add(wetter.multiply(2)).add(land).updateMask(land.gte(0)).rename("stratum").toInt()


def candidate_sites(areas: Areas, cfg: Config) -> ee.FeatureCollection:
    s = cfg.sampling
    codes = list(range(12))
    per_stratum = [s.crop_points_per_stratum if c % 2 == 0 else s.open_points_per_stratum for c in codes]
    stratum = strata(areas, cfg)
    train = stratum.stratifiedSample(
        numPoints=0,
        classBand="stratum",
        region=areas.train,
        scale=30,
        seed=s.seed,
        classValues=codes,
        classPoints=per_stratum,
        geometries=True,
        tileScale=8,
    ).map(lambda f: ee.Feature(f).set("test_area", 0))
    cropland_in_test = stratum.updateMask(stratum.mod(2).eq(0)).gte(0).rename("cropland")
    test = cropland_in_test.stratifiedSample(
        numPoints=s.test_points,
        classBand="cropland",
        region=areas.test,
        scale=30,
        seed=s.seed + 1,
        geometries=True,
        tileScale=8,
    ).map(lambda f: ee.Feature(f).set({"test_area": 1, "stratum": -1}))
    return train.merge(test).map(_with_coordinates)


def _with_coordinates(feature) -> ee.Feature:
    feature = ee.Feature(feature)
    xy = feature.geometry().coordinates()
    return feature.set({"lon": xy.get(0), "lat": xy.get(1)})


def block_id(lon: float, lat: float, km: float, ref_lat: float) -> str:
    """Id of the ~``km`` x ``km`` block containing a point; neighbours share a block."""
    x = lon * 111.32 * math.cos(math.radians(ref_lat))
    y = lat * 110.57
    return f"{math.floor(x / km)}_{math.floor(y / km)}"


def reference_latitude(cfg: Config) -> float:
    """Latitude at which block widths are measured (the middle of the study area)."""
    _, south, _, north = cfg.region.study_bbox
    return (south + north) / 2


def add_blocks(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    ref = reference_latitude(cfg)
    out = df.copy()
    out["block_id"] = [block_id(x, y, cfg.sampling.block_km, ref) for x, y in zip(out.lon, out.lat, strict=True)]
    return out


def share_out(n: int, team: list[str], shares: tuple[float, ...]) -> list[str]:
    """Owner of each of ``n`` items: one contiguous run per person, sized by ``shares``."""
    bounds = np.rint(np.cumsum(shares) / sum(shares) * n).astype(int)
    return [team[int(np.searchsorted(bounds, i, side="right"))] for i in range(n)]


def label_sheet(candidates: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Turn exported candidate points into the shared labeling sheet.

    Sites are shuffled, numbered and split into one contiguous range per labeler.
    Every ``double_label_every``-th site also gets a second labeler, who labels it blind
    in a separate sheet. Each site appears once per labeled year.
    """
    s = cfg.sampling
    sites = (
        candidates[["lon", "lat", "stratum", "test_area"]].sample(frac=1, random_state=s.seed).reset_index(drop=True)
    )
    sites.insert(0, "site_id", np.arange(1, len(sites) + 1))
    sites = add_blocks(sites, cfg)

    team = list(s.labelers)
    owners = share_out(len(sites), team, s.labeler_shares)
    doubled = (sites.site_id % s.double_label_every == 0).to_numpy()
    sites["labeler"] = owners
    # Second labels rotate through everyone except the owner, so the blind sheet stays even
    # when one person owns a bigger range.
    seconds, turn = [], 0
    for owner, twice in zip(owners, doubled, strict=True):
        if twice:
            others = [p for p in team if p != owner]
            seconds.append(others[turn % len(others)])
            turn += 1
        else:
            seconds.append("")
    sites["second_labeler"] = seconds

    sheet = sites.merge(pd.DataFrame({"year": cfg.years.labeled}), how="cross")
    for col in ("winter_class", "winter_conf", "summer_class", "summer_conf", "evidence", "drop", "notes"):
        sheet[col] = ""
    return sheet[SHEET_COLUMNS].sort_values(["site_id", "year"]).reset_index(drop=True)


def blind_sheet(sheet: pd.DataFrame) -> pd.DataFrame:
    """Rows for the second labelers, without the first labeler's answers."""
    rows = sheet[sheet.second_labeler != ""].copy()
    rows["labeler"] = rows.pop("second_labeler")
    for col in ("winter_class", "winter_conf", "summer_class", "summer_conf", "evidence", "drop", "notes"):
        rows[col] = ""
    return rows.reset_index(drop=True)


def sites_collection(sheet: pd.DataFrame) -> ee.FeatureCollection:
    """One point per site, for the labeling helper in the Code Editor."""
    sites = sheet.drop_duplicates("site_id")
    return ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]), {"site_id": int(r.site_id)})
            for r in sites.itertuples()
        ]
    )
