"""Checks for the years nobody labeled.

Labels exist for three seasons; the maps cover ten. Two checks speak for the rest.

Areas follow the rain. Rain-fed cropland should shrink in a drought and grow in a wet
year, while irrigated cropland changes much less. This needs only the maps and the
rain, and a map that breaks it in some year is wrong in that year.

A blind spot check. Fresh points are drawn at random inside each mapped winter class
of one unlabeled year, labeled from imagery by people who cannot see the map, and
scored with the stratified estimators of Olofsson et al. (2014, Remote Sensing of
Environment 148: 42-57). That gives accuracy, and the area of each class, with 95%
confidence intervals for a year the model never saw.

Both look only at farmland: WorldCover cropland, grassland and bare land, the same
population the label sites were drawn from.

A third check asks whether three label years are enough. The model inputs are
sampled at every label site in every mapped year, and each unlabeled year is compared
with the labeled data in the model's own input space: the "area of applicability" of
Meyer and Pebesma (2021, Methods in Ecology and Evolution 12: 1620-1633). A year whose
conditions the label years do not cover is the year to label next.
"""

from __future__ import annotations

import math

import ee
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

from . import catalog, features
from .config import Config
from .labels import CLASSES
from .mapping import map_name
from .sites import share_out

AREAS = "class_areas"
SHORT = {0: "fallow", 1: "rainfed", 2: "irrigated"}  # winter classes, for column names
AREA_COLUMNS = ["year", "fallow_km2", "rainfed_km2", "irrigated_km2", "summer_irrigated_km2", "conf_km2"]
SAMPLE_COLUMNS = ["lon", "lat", "year", "map_class", "stratum_km2"]
FIRST_SPOT_ID = 9001  # spot-check ids never look like training site ids
SITE_FEATURES = "site_features"
SITE_COLUMNS = ["site_id", "year", "lon", "lat", *features.SENTINEL]
COVERED, PARTLY = 0.9, 0.75  # share of a year's site-years inside the area of applicability
INPUT_GROUPS = {
    "monthly NDVI": [f for f in features.SPECTRAL if f.startswith("ndvi_")],
    "monthly NDMI": [f for f in features.SPECTRAL if f.startswith("ndmi_")],
    "phenology": list(features.PHENOLOGY),
    "radar": list(features.RADAR),
    "relative NDVI": list(features.RELATIVE),
}
Z95 = 1.959964


# Earth Engine side ---------------------------------------------------------------


def farmland() -> ee.Image:
    """WorldCover cropland, grassland and bare land: where the label sites were drawn."""
    cover = ee.ImageCollection(catalog.WORLDCOVER).first()
    land = cover.eq(catalog.WORLDCOVER_CROPLAND)
    for code in catalog.WORLDCOVER_OPEN:
        land = land.Or(cover.eq(code))
    return land


def _sum(image: ee.Image, region: ee.Geometry, cfg: Config, reducer=None) -> ee.Dictionary:
    return image.reduceRegion(
        reducer=reducer or ee.Reducer.sum(),
        geometry=region,
        scale=10,
        crs=f"EPSG:{cfg.region.utm_epsg}",
        maxPixels=1e13,
        tileScale=8,
    )


def class_areas(years, region: ee.Geometry, cfg: Config, suffix: str = "") -> ee.FeatureCollection:
    """Mapped km2 of each class in each year, inside farmland.

    ``conf_km2`` is confidence (0-100) times area; divided by the winter total it gives
    the mean confidence of that year's winter map.
    """
    area = ee.Image.pixelArea().divide(1e6)
    rows = []
    for year in years:
        season_map = ee.Image(cfg.asset(map_name(year, suffix))).updateMask(farmland())
        winter, summer = season_map.select("winter_class"), season_map.select("summer_class")
        bands = [area.updateMask(winter.eq(code)).rename(f"{name}_km2") for code, name in SHORT.items()]
        bands.append(area.updateMask(summer.eq(1)).rename("summer_irrigated_km2"))
        bands.append(area.multiply(season_map.select("winter_conf")).rename("conf_km2"))
        rows.append(ee.Feature(None, _sum(ee.Image.cat(bands), region, cfg)).set("year", year))
    return ee.FeatureCollection(rows)


def spot_sample(year: int, region: ee.Geometry, cfg: Config, per_class: int = 50, seed: int = 7, suffix: str = ""):
    """``per_class`` random points inside each mapped winter class of ``year``.

    Each point carries its mapped class and the mapped area of that class (its stratum
    weight). Only the evaluator should see those two columns.
    """
    winter = ee.Image(cfg.asset(map_name(year, suffix))).select("winter_class").updateMask(farmland())
    winter = winter.rename("map_class")
    grouped = _sum(
        ee.Image.pixelArea().divide(1e6).addBands(winter),
        region,
        cfg,
        ee.Reducer.sum().group(groupField=1, groupName="map_class"),
    )
    groups = ee.List(grouped.get("groups"))
    stratum_km2 = ee.Dictionary.fromLists(
        groups.map(lambda g: ee.Number(ee.Dictionary(g).get("map_class")).toInt().format("%d")),
        groups.map(lambda g: ee.Dictionary(g).get("sum")),
    )
    points = winter.stratifiedSample(
        numPoints=per_class,
        classBand="map_class",
        region=region,
        scale=10,
        projection=ee.Projection(f"EPSG:{cfg.region.utm_epsg}"),
        seed=seed,
        tileScale=8,
        geometries=True,
    )

    def describe(point) -> ee.Feature:
        point = ee.Feature(point)
        xy = point.geometry().coordinates()
        code = ee.Number(point.get("map_class")).toInt()
        return point.set(
            {"lon": xy.get(0), "lat": xy.get(1), "year": year, "stratum_km2": stratum_km2.get(code.format("%d"))}
        )

    return points.map(describe)


def site_features(sheet: pd.DataFrame, years, region: ee.Geometry, cfg: Config) -> ee.FeatureCollection:
    """The model inputs at every label site in every year of ``years``, labeled or not."""
    sites = sheet.drop_duplicates("site_id")
    points = ee.FeatureCollection(
        [
            ee.Feature(
                ee.Geometry.Point([float(r.lon), float(r.lat)]),
                {"site_id": int(r.site_id), "lon": float(r.lon), "lat": float(r.lat)},
            )
            for r in sites.itertuples()
        ]
    )
    parts = []
    for year in years:
        image = features.feature_image(int(year), region, cfg)
        sampled = image.sampleRegions(collection=points, scale=10, tileScale=8)
        parts.append(sampled.map(lambda f, y=int(year): ee.Feature(f).set("year", y)))
    return ee.FeatureCollection(parts).flatten()


# Areas against the rain (pandas) -----------------------------------------------------


def areas_vs_rain(areas: pd.DataFrame, rain: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Class areas next to each season's rain, and the plausibility checks they pass or fail.

    ``rain`` is the output of ``rainfall.with_anomalies``. Returns the per-year table and
    a table of checks (check, value, expected, ok).
    """
    seasons = rain[["season_end", "pct_of_normal", "drought"]].rename(columns={"season_end": "year"})
    df = areas.merge(seasons, on="year", how="left").sort_values("year").reset_index(drop=True)
    if df["pct_of_normal"].isna().any():
        missing = df.loc[df["pct_of_normal"].isna(), "year"].tolist()
        raise ValueError(f"no rain for {missing}: export rainfall up to the last mapped year")
    winter_total = df[[f"{name}_km2" for name in SHORT.values()]].sum(axis=1)
    df["pct_of_normal"] = df["pct_of_normal"].round(1)
    df["mean_conf"] = (df["conf_km2"] / winter_total).round(1)
    df["irrigated_vs_median"] = (df["irrigated_km2"] / df["irrigated_km2"].median()).round(2)
    df = df.drop(columns="conf_km2")

    dry, other = df[df["drought"]], df[~df["drought"]]

    def ratio(column: str) -> float:
        if dry.empty or other.empty:
            return float("nan")
        return float(dry[column].mean() / other[column].mean())

    rho_rainfed = float(stats.spearmanr(df["rainfed_km2"], df["pct_of_normal"]).statistic)
    rho_irrigated = float(stats.spearmanr(df["irrigated_km2"], df["pct_of_normal"]).statistic)
    rainfed_ratio, irrigated_ratio = ratio("rainfed_km2"), ratio("irrigated_km2")
    jumps = df.loc[~df["irrigated_vs_median"].between(0.5, 2.0), "year"].tolist()
    checks = pd.DataFrame(
        [
            ("rain-fed area rises and falls with the rain (Spearman)", rho_rainfed, "0.5 or more", rho_rainfed >= 0.5),
            ("rain-fed area in drought years / other years", rainfed_ratio, "below 0.8", rainfed_ratio < 0.8),
            (
                "irrigated area in drought years / other years",
                irrigated_ratio,
                "closer to 1 than the rain-fed ratio",
                abs(1 - irrigated_ratio) < abs(1 - rainfed_ratio),
            ),
            ("irrigated area and rain (Spearman), for the record", rho_irrigated, "weaker than rain-fed", None),
            ("years with irrigated area below half or above twice the median", len(jumps), "0", not jumps),
        ],
        columns=["check", "value", "expected", "ok"],
    )
    checks["value"] = checks["value"].astype(float).round(3)
    checks.attrs["jump_years"] = jumps
    return df, checks


# Blind spot check (pandas) ----------------------------------------------------------


def spot_sheet(sample: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split an exported spot sample into a blind labeling sheet and the evaluator's key.

    Points are shuffled so classes are mixed, numbered from 9001 and shared out between
    the labelers in equal runs. The sheet never shows the mapped class.
    """
    missing = [c for c in SAMPLE_COLUMNS if c not in sample]
    if missing:
        raise ValueError(f"the sample lacks {missing}; export it with `wellwatch spotcheck`")
    points = sample.sample(frac=1, random_state=cfg.sampling.seed).reset_index(drop=True)
    points.insert(0, "site_id", np.arange(FIRST_SPOT_ID, FIRST_SPOT_ID + len(points)))
    points["labeler"] = share_out(len(points), list(cfg.sampling.labelers), cfg.sampling.labeler_shares)
    sheet = points[["site_id", "lon", "lat", "year", "labeler"]].copy()
    sheet["lon"], sheet["lat"] = sheet["lon"].round(6), sheet["lat"].round(6)
    for column in ("winter_class", "winter_conf", "evidence", "notes"):
        sheet[column] = ""
    key = points[["site_id", "year", "map_class", "stratum_km2"]].copy()
    return sheet, key


def read_spot_labels(sheet: pd.DataFrame) -> pd.DataFrame:
    """The filled sheet's usable rows: a winter class of 0, 1 or 2."""
    cls = pd.to_numeric(sheet["winter_class"], errors="coerce")
    rows = sheet.assign(winter_class=cls)[cls.isin(list(CLASSES["winter"]))].copy()
    rows["winter_class"] = rows["winter_class"].astype(int)
    rows["winter_conf"] = rows["winter_conf"].astype("string").str.strip().str.lower().fillna("")
    return rows


def stratified_accuracy(mapped, reference, stratum_area: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Accuracy and area from a sample stratified by mapped class (Olofsson et al. 2014).

    ``mapped`` and ``reference`` hold one class per sample point; ``stratum_area`` maps
    each mapped class to its mapped area, in any unit. Returns the overall figures, a
    per-class table (user's and producer's accuracy, estimated area, each with a 95%
    confidence half-width, and F1) and the sample error matrix. Weighting by mapped area
    corrects for drawing the same number of points from a small class as from a big one.
    """
    mapped, reference = np.asarray(mapped), np.asarray(reference)
    classes = sorted(set(stratum_area) | set(mapped.tolist()) | set(reference.tolist()))
    counts = pd.crosstab(pd.Categorical(mapped, classes), pd.Categorical(reference, classes), dropna=False).to_numpy(
        dtype=float
    )
    n_row = counts.sum(axis=1)
    # A class Earth Engine found no pixels of comes back without an area: treat it as zero.
    area_row = np.nan_to_num(np.array([float(stratum_area.get(c, 0.0)) for c in classes]))
    if np.any((area_row > 0) & (n_row == 0)):
        empty = [c for c, a, n in zip(classes, area_row, n_row, strict=True) if a > 0 and n == 0]
        raise ValueError(f"mapped classes {empty} have no sample points")
    total = area_row.sum()
    weight = area_row / total
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(n_row[:, None] > 0, counts / n_row[:, None], 0.0)  # n_ij / n_i.
        shrink = np.where(n_row > 1, 1 / (n_row - 1), np.nan)  # 1 / (n_i. - 1)
        p = weight[:, None] * share  # estimated area proportions
        diag = np.diag(share)
        users = np.where(n_row > 0, diag, np.nan)
        users_var = users * (1 - users) * shrink
        overall = float(np.trace(p))
        overall_var = float(np.nansum(weight**2 * users * (1 - users) * shrink))
        column = p.sum(axis=0)  # estimated reference proportion of each class
        producers = np.where(column > 0, np.diag(p) / column, np.nan)
        est_ref = (area_row[:, None] * share).sum(axis=0)  # estimated reference area of each class
        producers_var = np.empty(len(classes))
        for j in range(len(classes)):
            others = sum(
                area_row[i] ** 2 * share[i, j] * (1 - share[i, j]) * shrink[i]
                for i in range(len(classes))
                if i != j and n_row[i] > 0
            )
            own = area_row[j] ** 2 * (1 - producers[j]) ** 2 * users[j] * (1 - users[j]) * shrink[j]
            producers_var[j] = (own + producers[j] ** 2 * others) / est_ref[j] ** 2
        area_se = total * np.sqrt(np.nansum(weight[:, None] ** 2 * share * (1 - share) * shrink[:, None], axis=0))

    # F1 as scikit-learn scores it: an undefined precision or recall counts as 0, and a class that
    # is neither mapped nor found (both undefined) is left out of the macro average.
    u, r = np.nan_to_num(users), np.nan_to_num(producers)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(u + r > 0, 2 * u * r / (u + r), 0.0)
    f1 = np.where(np.isnan(users) & np.isnan(producers), np.nan, f1)
    names = CLASSES["winter"] if set(classes) <= set(CLASSES["winter"]) else {c: c for c in classes}
    table = pd.DataFrame(
        {
            "class": [names[c] for c in classes],
            "sample_points": n_row.astype(int),
            "users_accuracy": users,
            "users_ci95": Z95 * np.sqrt(users_var),
            "producers_accuracy": producers,
            "producers_ci95": Z95 * np.sqrt(producers_var),
            "f1": f1,
            "mapped_area": area_row,
            "estimated_area": total * column,
            "area_ci95": Z95 * area_se,
        },
        index=pd.Index(classes, name="code"),
    )
    matrix = pd.DataFrame(counts.astype(int), index=pd.Index(classes, name="mapped"), columns=classes)
    matrix.columns.name = "labeled"
    summary = {
        "overall_accuracy": overall,
        "overall_ci95": Z95 * math.sqrt(overall_var),
        # F1 from the area-weighted user's (precision) and producer's (recall) accuracy, so it can
        # sit next to the spatial-block macro-F1. That one is not area-weighted: expect small gaps.
        "macro_f1": float(np.nanmean(f1)),
        "points": int(n_row.sum()),
    }
    return summary, table, matrix


def score_spotcheck(sheet: pd.DataFrame, key: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Join the filled blind sheet to the key and run the stratified estimators."""
    labels = read_spot_labels(sheet)
    joined = key.merge(labels[["site_id", "winter_class", "winter_conf"]], on="site_id", how="inner")
    if joined.empty:
        raise ValueError("no labeled points: fill winter_class in the sheet first")
    areas = key.groupby("map_class")["stratum_km2"].first().to_dict()
    summary, table, matrix = stratified_accuracy(joined["map_class"], joined["winter_class"], areas)
    summary.update(
        {
            "year": int(key["year"].iloc[0]),
            "points_in_key": len(key),
            "points_labeled": len(joined),
            "low_confidence": int((joined["winter_conf"] == "low").sum()),
        }
    )
    return summary, table, matrix


# Do the label years cover every year? (pandas) ---------------------------------------


def year_coverage(
    site_rows: pd.DataFrame, table: pd.DataFrame, cfg: Config, season="winter", n_splits: int = 5
) -> pd.DataFrame:
    """For each mapped year, the share of its site-years the label years cover.

    The labeled training rows and the Random Forest's inputs define a space; each input
    is standardised and weighted by its importance in the forest. A site-year's
    dissimilarity index (DI) is its distance to the nearest labeled row, divided by the
    mean distance between labeled rows. The threshold is the largest DI the labeled rows
    themselves reach under the same spatial-block cross-validation, outliers removed
    (Meyer and Pebesma 2021). Inside it, the cross-validated scores apply.

    Label years are scored with their own cross-validated DI, so they read as the
    reference. ``drivers`` names the two groups of inputs that set an unlabeled year
    apart most, with their share of its distance to the labeled data.
    """
    from . import evaluation, models

    forest = next(s for s in models.candidates(season, cfg, embeddings=False) if s.name == "Random Forest")
    X, y, rows = evaluation.training_data(table, season, forest)
    names = list(forest.features)
    missing = cfg.imagery.missing_value
    # Year-relative inputs for every mapped year, from that year's median at the training sites.
    train_ids = set(table.loc[table["test_area"] == 0, "site_id"]) if "test_area" in table else set(table["site_id"])
    at_train_sites = site_rows[site_rows["site_id"].isin(train_ids)]
    site_rows = features.add_relative(site_rows, features.year_medians(at_train_sites, missing), missing)
    clean = X.replace(missing, np.nan)
    median = clean.median()
    clean = clean.fillna(median)
    centre, spread = clean.mean(), clean.std()
    importance = clone(forest.estimator).fit(X, y).feature_importances_
    keep = (spread > 0).to_numpy()
    names_kept = [n for n, k in zip(names, keep, strict=True) if k]
    weight = importance[keep]

    def space(frame: pd.DataFrame) -> np.ndarray:
        values = frame[names].replace(missing, np.nan).fillna(median)
        return ((values - centre) / spread).to_numpy()[:, keep] * weight

    train = space(X)
    mean_distance = float(pdist(train).mean())
    train_di = np.empty(len(train))
    for fit, held in GroupKFold(n_splits=n_splits).split(train, y, rows["block_id"]):
        nearest = NearestNeighbors(n_neighbors=1).fit(train[fit])
        train_di[held] = nearest.kneighbors(train[held])[0][:, 0] / mean_distance
    q1, q3 = np.percentile(train_di, [25, 75])
    threshold = float(train_di[train_di <= q3 + 1.5 * (q3 - q1)].max())
    nearest = NearestNeighbors(n_neighbors=1).fit(train)

    labeled_years = set(rows["year"].astype(int))
    out = []
    for year in sorted(set(cfg.years.mapped) | labeled_years):
        drivers = ""
        source = rows if year in labeled_years else site_rows
        if year in labeled_years:
            in_year = (rows["year"] == year).to_numpy()
            di, values = train_di[in_year], X[in_year]
        else:
            values = site_rows.loc[site_rows["year"] == year, names]
            if values.empty:
                continue
            query = space(values)
            distance, index = nearest.kneighbors(query)
            di = distance[:, 0] / mean_distance
            gap = pd.Series(((query - train[index[:, 0]]) ** 2).mean(axis=0), index=names_kept)
            by_group = {g: gap.reindex(cols).sum() for g, cols in INPUT_GROUPS.items()}
            total = sum(by_group.values()) or 1.0
            top = sorted(by_group.items(), key=lambda kv: kv[1], reverse=True)[:2]
            drivers = ", ".join(f"{group} {value / total:.0%}" for group, value in top)
        inside = float((di <= threshold).mean())
        if year in labeled_years:
            verdict = "label year"
        elif inside >= COVERED:
            verdict = "covered"
        elif inside >= PARTLY:
            verdict = "partly covered: read with care"
        else:
            verdict = "new conditions: label part of this year"
        out.append(
            {
                "year": year,
                "labeled": year in labeled_years,
                "site_years": len(di),
                "inside": round(inside, 3),
                "median_di": round(float(np.median(di)), 3),
                "missing_share": round(float((values.to_numpy() == missing).mean()), 3),
                "ndvi_may": round(float(values["ndvi_may"].replace(missing, np.nan).median()), 3),
                "rain_anom": round(
                    float(source.loc[source["year"] == year, "rain_anom"].replace(missing, np.nan).median()), 2
                ),
                "verdict": verdict,
                "drivers": drivers,
            }
        )
    report = pd.DataFrame(out)
    report.attrs["threshold"] = round(threshold, 3)
    return report
