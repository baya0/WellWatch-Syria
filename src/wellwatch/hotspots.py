"""From season maps to a ranked list of places to check.

Maps are summarised on a 1 km grid. A cell ranks high when irrigation that most
likely draws on groundwater stays high in drought winters and in summer, persists
season after season, or grows when the rain fails. The score is a weighted sum of
percentile ranks. Because it is additive, each part's contribution relative to an
average cell is exact (it equals the part's SHAP value), and the two largest
contributions become the cell's stated reasons.
"""

from __future__ import annotations

import json

import ee
import numpy as np
import pandas as pd

from . import catalog, gee, water
from .config import Config
from .mapping import map_name
from .seasons import Season

COMPONENTS = ("drought_share", "summer_share", "persistence", "drought_gain")
GRID = "grid_1km"
CELLS = "cell_stats"
PUBLISHED = "hotspot_cells"


# Earth Engine side ---------------------------------------------------------------


def grid(region: ee.Geometry, cfg: Config) -> ee.FeatureCollection:
    """1 km cells with a stable id built from their UTM position, and their district."""
    utm = ee.Projection(f"EPSG:{cfg.region.utm_epsg}")
    size = cfg.hotspots.cell_m
    districts = ee.FeatureCollection(catalog.GAUL_DISTRICTS).filterBounds(region)

    def describe(cell) -> ee.Feature:
        cell = ee.Feature(cell)
        xy = cell.geometry().centroid(1, utm).coordinates()
        centre = cell.geometry().centroid(1)
        column = ee.Number(xy.get(0)).divide(size).floor()
        row = ee.Number(xy.get(1)).divide(size).floor()
        return cell.set(
            {
                "cell_id": column.multiply(100_000).add(row),
                "lon": centre.coordinates().get(0),
                "lat": centre.coordinates().get(1),
                "district": districts.filterBounds(centre).aggregate_first("ADM2_NAME"),
            }
        )

    return region.coveringGrid(utm.atScale(size)).map(describe)


def layer_names(years) -> list[str]:
    names = ["crop_frac"]
    for y in years:
        names += [f"gw_w{y}", f"gw_s{y}", f"unk_w{y}", f"sw_w{y}", f"irr_w{y}", f"conf_w{y}"]
    return names


def cell_layers(years, cfg: Config, suffix: str = "") -> ee.Image:
    """0/1 layers whose 1 km mean is the share of the cell in each state."""
    crop = ee.ImageCollection(catalog.WORLDCOVER).first().eq(catalog.WORLDCOVER_CROPLAND)
    bands = [crop.rename("crop_frac")]
    for y in years:
        season_map = ee.Image(cfg.asset(map_name(y, suffix)))
        winter_group = ee.Image(cfg.asset(water.asset_name(Season(y, "winter"), suffix)))
        summer_group = ee.Image(cfg.asset(water.asset_name(Season(y, "summer"), suffix)))
        winter = season_map.select("winter_class").eq(2)
        summer = season_map.select("summer_class").eq(1)
        bands += [
            winter.And(winter_group.eq(water.GROUNDWATER)).rename(f"gw_w{y}"),
            summer.And(summer_group.eq(water.GROUNDWATER)).rename(f"gw_s{y}"),
            winter.And(winter_group.eq(water.UNKNOWN)).rename(f"unk_w{y}"),
            winter.And(winter_group.eq(water.SURFACE)).rename(f"sw_w{y}"),
            winter.rename(f"irr_w{y}"),
            season_map.select("winter_conf").rename(f"conf_w{y}"),
        ]
    return ee.Image.cat(bands).toFloat()


def cell_table(region: ee.Geometry, years, cfg: Config, suffix: str = "") -> ee.FeatureCollection:
    return cell_layers(years, cfg, suffix).reduceRegions(
        collection=grid(region, cfg), reducer=ee.Reducer.mean(), scale=20, tileScale=8
    )


def export_cells(region: ee.Geometry, years, cfg: Config, suffix: str = "") -> list[ee.batch.Task]:
    columns = ["cell_id", "lon", "lat", "district", *layer_names(years)]
    return [
        gee.table_to_drive(cell_table(region, years, cfg, suffix), CELLS + suffix, cfg, selectors=columns),
        gee.table_to_asset(grid(region, cfg), GRID + suffix, cfg),
    ]


# Ranking (pandas) -------------------------------------------------------------------


def rank(cells: pd.DataFrame, years, drought_years, cfg: Config) -> pd.DataFrame:
    """Score, priority, reasons and flags for every cell with enough farmland."""
    h = cfg.hotspots
    years = sorted(years)
    drought_years = sorted(set(drought_years) & set(years))
    normal_years = [y for y in years if y not in drought_years]
    if not drought_years or not normal_years:
        raise ValueError("ranking needs at least one drought year and one normal year among the mapped years")

    df = cells[cells["crop_frac"] >= h.min_crop_fraction].copy()
    winter = df[[f"gw_w{y}" for y in years]].to_numpy()
    summer = df[[f"gw_s{y}" for y in years]].to_numpy()

    df["drought_share"] = df[[f"gw_w{y}" for y in drought_years]].mean(axis=1)
    df["normal_share"] = df[[f"gw_w{y}" for y in normal_years]].mean(axis=1)
    df["drought_gain"] = df["drought_share"] - df["normal_share"]
    df["summer_share"] = summer.mean(axis=1)
    df["persistence"] = ((winter > h.irrigated_cell_share) | (summer > h.irrigated_cell_share)).mean(axis=1)

    weights = pd.Series(h.weights)[list(COMPONENTS)]
    pct = df[list(COMPONENTS)].rank(pct=True)
    df["score"] = (pct * weights).sum(axis=1)
    high, medium = df["score"].quantile([h.high_quantile, h.medium_quantile])
    df["priority"] = np.select([df["score"] >= high, df["score"] >= medium], ["High", "Medium"], "Low")

    contribution = ((pct - 0.5) * weights).to_numpy()
    order = np.argsort(-contribution, axis=1)
    names = np.array(COMPONENTS)
    df["reason_1"], df["reason_2"] = names[order[:, 0]], names[order[:, 1]]

    df["failure_basis"] = failure_basis(df, years, drought_years, h.failure_min_share, h.failure_drop_ratio)
    df["possible_well_failure"] = df["failure_basis"] != ""
    df["source_to_check"] = df[[f"unk_w{y}" for y in years]].mean(axis=1) >= h.irrigated_cell_share
    df["confidence"] = df[[f"conf_w{y}" for y in years]].mean(axis=1).round()
    return df.sort_values("score", ascending=False, ignore_index=True)


def failure_basis(df: pd.DataFrame, years, drought_years, min_share: float, drop_ratio: float) -> pd.Series:
    """Where groundwater irrigation collapsed, compared like with like.

    Winter irrigation follows the rain: farmers pump less in a wet winter, so a wet last
    winter would look like failed wells everywhere. The latest drought winter is therefore
    compared only with earlier drought winters. Summer crops need irrigation every year,
    so the last summer is compared with the three summers before it. A cell is flagged
    when the earlier seasons had at least ``min_share`` and the recent one fell below
    ``drop_ratio`` of that. The result names the comparison that fired, or is empty.
    """
    years, droughts = sorted(years), sorted(set(drought_years) & set(years))

    def collapsed(column: str, earlier: list[int], recent: int) -> pd.Series:
        if not earlier:
            return pd.Series(False, index=df.index)
        before = df[[f"{column}{y}" for y in earlier]].mean(axis=1)
        return (before >= min_share) & (df[f"{column}{recent}"] < drop_ratio * before)

    summer = collapsed("gw_s", years[-4:-1], years[-1])
    winter = collapsed("gw_w", droughts[:-1], droughts[-1]) if droughts else pd.Series(False, index=df.index)
    names = ["last summer and latest drought winter", "last summer", "latest drought winter"]
    return pd.Series(np.select([summer & winter, summer, winter], names, ""), index=df.index)


def by_district(ranked: pd.DataFrame) -> pd.DataFrame:
    """How many High and Medium cells each district holds."""
    counts = pd.crosstab(ranked["district"].fillna("outside Syria"), ranked["priority"])
    counts = counts.reindex(columns=["High", "Medium", "Low"], fill_value=0)
    counts["cells"] = counts.sum(axis=1)
    counts["groundwater_drought_share"] = ranked.groupby(ranked["district"].fillna("outside Syria"))[
        "drought_share"
    ].mean()
    return counts.sort_values(["High", "Medium"], ascending=False).round(3)


ALTERNATIVE_WEIGHTS = {
    "equal": dict.fromkeys(COMPONENTS, 0.25),
    "drought first": {"drought_share": 0.5, "summer_share": 0.2, "persistence": 0.15, "drought_gain": 0.15},
    "summer first": {"drought_share": 0.25, "summer_share": 0.4, "persistence": 0.2, "drought_gain": 0.15},
}


def sensitivity(ranked: pd.DataFrame, quantile: float, alternatives=None) -> pd.DataFrame:
    """Overlap (Jaccard) between the top cells under the chosen and alternative weights."""
    alternatives = alternatives or ALTERNATIVE_WEIGHTS
    pct = ranked[list(COMPONENTS)].rank(pct=True)

    def top(score: pd.Series) -> set:
        return set(ranked.index[score >= score.quantile(quantile)])

    base = top(ranked["score"])
    rows = []
    for name, weights in alternatives.items():
        other = top((pct * pd.Series(weights)[list(COMPONENTS)]).sum(axis=1))
        rows.append({"weights": name, "jaccard": round(len(base & other) / len(base | other), 3)})
    return pd.DataFrame(rows)


def robust_top(ranked: pd.DataFrame, quantile: float, alternatives=None) -> pd.Series:
    """True for cells that stay in the top group whichever weights are used."""
    alternatives = alternatives or ALTERNATIVE_WEIGHTS
    pct = ranked[list(COMPONENTS)].rank(pct=True)
    keep = ranked["score"] >= ranked["score"].quantile(quantile)
    for weights in alternatives.values():
        score = (pct * pd.Series(weights)[list(COMPONENTS)]).sum(axis=1)
        keep &= score >= score.quantile(quantile)
    return keep


# Back to Earth Engine, for the web map ------------------------------------------------

PUBLISHED_COLUMNS = [
    "cell_id",
    "district",
    "priority",
    "score",
    "reason_1",
    "reason_2",
    "drought_share",
    "summer_share",
    "persistence",
    "possible_well_failure",
    "failure_basis",
    "source_to_check",
    "confidence",
]


def publish(ranked: pd.DataFrame, cfg: Config, max_cells: int = 8000) -> list[ee.batch.Task]:
    """Join High and Medium cells to the grid and save them for the app and for download."""
    shown = ranked[ranked["priority"] != "Low"]
    if len(shown) > max_cells:
        raise ValueError(f"{len(shown)} cells is too many to send in one request; raise medium_quantile")
    if "failure_basis" not in shown:  # a ranked file from before the like-with-like rule
        shown = shown.assign(failure_basis=np.where(shown["possible_well_failure"], "last season", ""))
    shown = shown.fillna({"failure_basis": ""})  # empty cells come back from CSV as NaN
    records = json.loads(shown[PUBLISHED_COLUMNS].round(4).to_json(orient="records"))
    rows = ee.FeatureCollection([ee.Feature(None, r) for r in records])
    joined = ee.Join.saveFirst("rank").apply(
        ee.FeatureCollection(cfg.asset(GRID)), rows, ee.Filter.equals(leftField="cell_id", rightField="cell_id")
    )
    cells = ee.FeatureCollection(joined).map(
        lambda f: ee.Feature(ee.Feature(f).geometry(), ee.Feature(ee.Feature(f).get("rank")).toDictionary())
    )
    tasks = [gee.table_to_asset(cells, PUBLISHED, cfg)]
    for fmt in ("GeoJSON", "KML"):
        tasks.append(
            ee.batch.Export.table.toDrive(
                collection=cells,
                description=gee.task_name(f"{PUBLISHED}_{fmt.lower()}"),
                folder=cfg.earth_engine.drive_folder,
                fileNamePrefix=PUBLISHED,
                fileFormat=fmt,
            )
        )
    return tasks
