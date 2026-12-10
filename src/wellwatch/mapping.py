"""From labels to maps of every season.

Model selection happens in scikit-learn on the exported table. The chosen Random
Forest is then trained again inside Earth Engine on the very same table, because
only there can it be applied to 170 million pixels per season without downloading
imagery. ``holdout_check`` confirms the two agree before any map is exported.
"""

from __future__ import annotations

import ee
import pandas as pd

from . import features, gee
from .config import Config
from .evaluation import macro_f1_from_confusion
from .labels import CLASSES, NO_LABEL, TRUSTED, collection
from .seasons import SeasonKind

TABLE = "training_table"
INPUTS = list(features.MODEL_INPUTS)


def training_table(
    labels: pd.DataFrame, cfg: Config, region: ee.Geometry, embedding_years=None
) -> ee.FeatureCollection:
    """Feature values at every labeled site-year, one year at a time.

    AlphaEarth bands are added for the years that have them; pass ``embedding_years``
    to skip the server call that finds out.
    """
    points = collection(labels)
    if embedding_years is None:
        embedding_years = features.embedding_years(region)
    with_embeddings = set(embedding_years)
    parts = []
    for year in sorted(labels["year"].unique()):
        image = features.feature_image(int(year), region, cfg, embeddings=int(year) in with_embeddings)
        parts.append(
            image.sampleRegions(
                collection=points.filter(ee.Filter.eq("year", int(year))),
                scale=10,
                tileScale=8,
                geometries=True,
            )
        )
    return ee.FeatureCollection(parts).flatten()


def export_training_table(
    labels: pd.DataFrame, cfg: Config, region: ee.Geometry, embedding_years=None
) -> list[ee.batch.Task]:
    table = training_table(labels, cfg, region, embedding_years)
    return [gee.table_to_drive(table, TABLE, cfg), gee.table_to_asset(table, TABLE, cfg)]


def training_sites(table: ee.FeatureCollection) -> ee.FeatureCollection:
    """One point per training site (Tal Tamer excluded): where the year medians are taken."""
    first = table.aggregate_min("year")
    return table.filter(ee.Filter.eq("test_area", 0)).filter(ee.Filter.eq("year", first))


def with_relative_rows(table: ee.FeatureCollection, missing: float) -> ee.FeatureCollection:
    """The table with ``rel_*`` properties, from each year's median over the training sites.

    The same definition as ``features.add_relative`` on the CSV and ``features.with_relative``
    on the map image, so the forest sees one kind of input everywhere.
    """
    base = list(features.RELATIVE_BASE)
    rel = list(features.RELATIVE)

    def one_year(year):
        rows = table.filter(ee.Filter.eq("year", year))
        sites = rows.filter(ee.Filter.eq("test_area", 0))
        medians = ee.List(sites.reduceColumns(ee.Reducer.median().repeat(len(base)), base).get("median"))

        def add(f):
            f = ee.Feature(f)
            values = ee.List(base).map(lambda b: f.get(b))
            diffs = ee.List.sequence(0, len(base) - 1).map(
                lambda i: ee.Algorithms.If(
                    ee.Number(values.get(i)).eq(missing),
                    missing,
                    ee.Number(values.get(i)).subtract(ee.Number(medians.get(i))),
                )
            )
            return f.set(ee.Dictionary.fromLists(rel, diffs))

        return rows.map(add)

    years = table.aggregate_array("year").distinct()
    return ee.FeatureCollection(years.map(one_year)).flatten()


def trusted_rows(table: ee.FeatureCollection, season: SeasonKind, *, test: bool = False) -> ee.FeatureCollection:
    label = f"{season}_class"
    return (
        table.filter(ee.Filter.eq("test_area", int(test)))
        .filter(ee.Filter.inList(f"{season}_conf", list(TRUSTED)))
        .filter(ee.Filter.neq(label, NO_LABEL))
        .map(lambda f: ee.Feature(f).set(label, ee.Number(ee.Feature(f).get(label)).toInt()))
    )


def classifier(cfg: Config, *, probabilities: bool = False) -> ee.Classifier:
    m = cfg.model
    rf = ee.Classifier.smileRandomForest(
        numberOfTrees=m.n_trees,
        variablesPerSplit=m.variables_per_split,
        minLeafPopulation=m.min_leaf,
        bagFraction=m.bag_fraction,
        seed=m.seed,
    )
    return rf.setOutputMode("MULTIPROBABILITY") if probabilities else rf


def balanced(rows: ee.FeatureCollection, season: SeasonKind) -> ee.FeatureCollection:
    """Each class repeated about (largest class / its size) times.

    Earth Engine's forest takes no class weights. scikit-learn's ``class_weight="balanced"``
    is matched by repeating the rows of the rarer classes, so the rare irrigated class is
    not drowned out (the held-out-year check compares the two).
    """
    label = f"{season}_class"
    counts = ee.Dictionary(rows.aggregate_histogram(label))
    largest = ee.Number(counts.values().reduce(ee.Reducer.max()))

    def repeat(key):
        part = rows.filter(ee.Filter.eq(label, ee.Number.parse(key).toInt()))
        times = largest.divide(ee.Number(counts.get(key))).round().max(1)
        return ee.FeatureCollection(ee.List.sequence(1, times).map(lambda _: part)).flatten()

    return ee.FeatureCollection(counts.keys().map(repeat)).flatten()


def train(rows: ee.FeatureCollection, season: SeasonKind, cfg: Config, *, probabilities: bool = False) -> ee.Classifier:
    return classifier(cfg, probabilities=probabilities).train(
        features=balanced(rows, season), classProperty=f"{season}_class", inputProperties=INPUTS
    )


def holdout_check(cfg: Config, season: SeasonKind, year: int) -> dict:
    """Earth Engine's own held-out-year score, to compare with scikit-learn's."""
    table = with_relative_rows(ee.FeatureCollection(cfg.asset(TABLE)), cfg.imagery.missing_value)
    rows = trusted_rows(table, season)
    model = train(rows.filter(ee.Filter.neq("year", year)), season, cfg)
    matrix = (
        rows.filter(ee.Filter.eq("year", year))
        .classify(model)
        .errorMatrix(f"{season}_class", "classification", list(CLASSES[season]))
        .array()
        .getInfo()
    )
    return {"season": season, "held_out_year": year, "macro_f1": round(macro_f1_from_confusion(matrix), 3)}


def season_map(year: int, region: ee.Geometry, cfg: Config) -> ee.Image:
    """Winter class, summer class and winter confidence (0-100) for one agricultural year."""
    raw = ee.FeatureCollection(cfg.asset(TABLE))
    table = with_relative_rows(raw, cfg.imagery.missing_value)
    winter_rows, summer_rows = trusted_rows(table, "winter"), trusted_rows(table, "summer")
    image = features.feature_image(year, region, cfg)
    medians = features.site_medians(image, training_sites(raw), cfg.imagery.missing_value)
    image = features.with_relative(image, medians, cfg.imagery.missing_value).select(INPUTS)
    confidence = (
        image.classify(train(winter_rows, "winter", cfg, probabilities=True))
        .arrayReduce(ee.Reducer.max(), [0])
        .arrayGet([0])
        .multiply(100)
    )
    return ee.Image.cat(
        [
            image.classify(train(winter_rows, "winter", cfg)).rename("winter_class"),
            image.classify(train(summer_rows, "summer", cfg)).rename("summer_class"),
            confidence.rename("winter_conf"),
        ]
    ).toByte()


def map_name(year: int, suffix: str = "") -> str:
    return f"map_{year}{suffix}"


def export_maps(years, region: ee.Geometry, cfg: Config, suffix: str = "") -> list[ee.batch.Task]:
    """One export per year. A suffix (``_pilot``) keeps trial runs apart from the real maps."""
    pyramiding = {"winter_class": "mode", "summer_class": "mode", "winter_conf": "mean"}
    return [
        gee.image_to_asset(
            season_map(y, region, cfg), map_name(y, suffix), region, cfg, scale=10, pyramiding=pyramiding
        )
        for y in years
    ]


def export_classifiers(cfg: Config) -> list[ee.batch.Task]:
    """Save the trained forests as assets, so the maps can be reproduced exactly."""
    table = with_relative_rows(ee.FeatureCollection(cfg.asset(TABLE)), cfg.imagery.missing_value)
    tasks = []
    for season in ("winter", "summer"):
        model = train(trusted_rows(table, season), season, cfg)
        name = f"rf_{season}"
        tasks.append(
            ee.batch.Export.classifier.toAsset(
                classifier=model, description=gee.task_name(name), assetId=cfg.asset(name), overwrite=True
            )
        )
    return tasks
