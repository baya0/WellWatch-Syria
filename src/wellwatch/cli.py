"""Command line: one sub-command per pipeline step.

Steps marked (EE) talk to Earth Engine and start export tasks; the others are
offline and work on CSV files. Run ``wellwatch <step> -h`` for the options of a step.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import Config, load_config

log = logging.getLogger("wellwatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wellwatch", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/hasakeh.yaml", type=Path)
    parser.add_argument("-v", "--verbose", action="store_true")
    steps = parser.add_subparsers(dest="step", required=True, metavar="step")

    def step(name: str, summary: str, ee_step: bool = False, area: bool = False):
        sub = steps.add_parser(name, help=("(EE) " if ee_step else "") + summary)
        if area:
            sub.add_argument(
                "--area",
                default="study",
                choices=["study", "pilot", "test"],
                help="try a step on the pilot first; its assets get a _pilot suffix",
            )
        if ee_step:
            sub.add_argument("--wait", action="store_true", help="block until the exports finish")
            sub.add_argument("--overwrite", action="store_true", help="replace assets that already exist")
        return sub

    step("check", "quick health check of the data over an area", ee_step=True, area=True)
    step("rainfall", "export October-May rain totals per season", ee_step=True)
    s = step("drought", "judge each season's rain three ways (75%% rule, SPI, CHIRPS v2) and check CHIRPS against ERA5")
    s.add_argument("rainfall", type=Path)
    s.add_argument("--out", type=Path, default=Path("reports"))
    step("sites", "export stratified candidate sites to label", ee_step=True)
    s = step("sheet", "turn exported candidates into the labeling sheets")
    s.add_argument("candidates", type=Path)
    s.add_argument("-o", "--out", type=Path, default=Path("data/labels"))
    s = step("push-sites", "save site points for the labeling helper", ee_step=True)
    s.add_argument("sheet", type=Path)
    s.add_argument("--name", default="sites", help="asset name; spotcheck_<year> for a spot check")
    s = step("labels", "validate the labeling sheet; with --second, measure agreement")
    s.add_argument("sheet", type=Path)
    s.add_argument("--second", type=Path)
    s = step("water", "export water-source groups for each season", ee_step=True, area=True)
    s.add_argument("--years", type=int, nargs="+")
    s = step("table", "sample features at the labels and export the training table", ee_step=True)
    s.add_argument("labels", type=Path)
    s = step("evaluate", "compare models with spatial and held-out-year validation")
    s.add_argument("table", type=Path)
    s.add_argument("--season", choices=["winter", "summer"], default="winter")
    s.add_argument("--out", type=Path, default=Path("reports"))
    s.add_argument("--final-test", action="store_true", help="also score once on the Tal Tamer test sites")
    s = step("maps", "check Earth Engine against scikit-learn, then export season maps", ee_step=True, area=True)
    s.add_argument("--years", type=int, nargs="+")
    s.add_argument("--check-year", type=int, default=None)
    s = step("site-features", "export the model inputs at every label site in every mapped year", ee_step=True)
    s.add_argument("sheet", type=Path, help="the label sheet, for the site positions")
    s.add_argument("--years", type=int, nargs="+")
    s = step("years-check", "check that the label years cover the conditions of every mapped year")
    s.add_argument("site_features", type=Path)
    s.add_argument("table", type=Path)
    s.add_argument("--season", choices=["winter", "summer"], default="winter")
    s.add_argument("--out", type=Path, default=Path("reports"))
    s = step("areas", "export the mapped area of each class in each year", ee_step=True, area=True)
    s.add_argument("--years", type=int, nargs="+")
    s = step("areas-check", "check that mapped areas follow the rain in every year")
    s.add_argument("areas", type=Path)
    s.add_argument("rainfall", type=Path)
    s.add_argument("--out", type=Path, default=Path("reports"))
    s = step("spotcheck", "draw random points in each mapped class of an unlabeled year", ee_step=True, area=True)
    s.add_argument("--year", type=int, required=True)
    s.add_argument("--per-class", type=int, default=50)
    s.add_argument("--seed", type=int, default=7)
    s = step("spotcheck-sheet", "turn the exported spot sample into a blind sheet and a key")
    s.add_argument("sample", type=Path)
    s.add_argument("-o", "--out", type=Path, default=Path("data/spotcheck"))
    s = step("spotcheck-score", "score the filled blind sheet: accuracy and areas with 95%% intervals")
    s.add_argument("sheet", type=Path)
    s.add_argument("key", type=Path)
    s.add_argument("--out", type=Path, default=Path("reports"))
    s = step("cells", "export 1 km statistics of the maps", ee_step=True, area=True)
    s.add_argument("--years", type=int, nargs="+")
    s = step("rank", "rank cells and write the partner files")
    s.add_argument("cells", type=Path)
    s.add_argument("rainfall", type=Path)
    s.add_argument("--out", type=Path, default=Path("outputs"))
    s = step("publish", "send High and Medium cells to Earth Engine for the web map", ee_step=True)
    s.add_argument("ranked", type=Path)
    s = step("webmap", "build a static backup of the map that opens in any browser")
    s.add_argument("ranked", type=Path)
    s.add_argument("rainfall", type=Path)
    s.add_argument("--layers", action="store_true", help="also download the season crop maps from Earth Engine")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    handler = globals()["run_" + args.step.replace("-", "_")]
    return handler(args, cfg) or 0


# Earth Engine steps ------------------------------------------------------------


def _session(args, cfg: Config):
    """Connect, and return the area the step runs on (the study area unless --area says otherwise)."""
    from . import gee

    gee.connect(cfg)
    gee.ensure_folder(cfg)
    return gee.areas(cfg).get(getattr(args, "area", "study"))


def _suffix(args) -> str:
    area = getattr(args, "area", "study")
    return "" if area == "study" else f"_{area}"


def _launch(tasks, args, *, overwrite: bool | None = None) -> None:
    from . import gee

    started = gee.start_all(tasks, overwrite=args.overwrite if overwrite is None else overwrite)
    log.info("%d export task(s) started; follow them in the Tasks tab of the Code Editor", len(started))
    if args.wait:
        gee.wait(started)


def run_check(args, cfg: Config):
    from . import features, imagery
    from .seasons import Season

    region = _session(args, cfg)
    log.info("area: %.0f km2", region.area(100).divide(1e6).getInfo())
    probe = Season(cfg.years.labeled[-1], "winter")
    n = imagery.sentinel2(
        region,
        probe.start,
        probe.end,
        cloud_score_min=cfg.imagery.cloud_score_min,
        max_cloudy_pct=cfg.imagery.max_cloudy_pct,
    ).size()
    log.info("Sentinel-2 scenes with Cloud Score+ in %s: %d", probe, n.getInfo())
    passes = imagery.sentinel1(region, probe.start, probe.end, orbit_pass=cfg.imagery.s1_orbit_pass).size()
    log.info("Sentinel-1 %s scenes in %s: %d", cfg.imagery.s1_orbit_pass.lower(), probe, passes.getInfo())
    alpha_years = features.embedding_years(region)
    log.info("AlphaEarth years: %s", alpha_years)
    missing = sorted(set(cfg.years.labeled) - set(alpha_years))
    if missing:
        log.warning("AlphaEarth has no %s here: `evaluate` compares AlphaEarth on the other label years only", missing)
    _check_rain_record(cfg)
    bands = features.feature_image(probe.year, region, cfg).bandNames().getInfo()
    log.info("feature image: %d bands (expected %d)", len(bands), len(features.SENTINEL) + len(features.QUALITY))
    sample = (
        features.feature_image(probe.year, region, cfg)
        .select(["ndvi_apr", "ndvi_summer", "ndvi_peak", "vh_spr", "rain_anom"])
        .sample(region=region, scale=10, numPixels=200, seed=1, geometries=False)
    )
    stats = pd.DataFrame([f["properties"] for f in sample.getInfo()["features"]]).describe().round(2)
    log.info("feature values at 200 random pixels:\n%s", stats.loc[["mean", "min", "max"]].to_string())


def _check_rain_record(cfg: Config) -> None:
    """Warn if the rain record stops before the last mapped season ends."""
    import ee

    from . import catalog
    from .seasons import rain_season

    # A pentad's time_end is the first day after it, so compare it with the first day after the season.
    end = ee.Date(ee.ImageCollection(catalog.CHIRPS).aggregate_max("system:time_end"))
    end_day = end.format("YYYY-MM-dd").getInfo()
    last_day = end.advance(-1, "day").format("YYYY-MM-dd").getInfo()
    needed = rain_season(max(cfg.years.mapped))[1].isoformat()  # first day after the season
    if end_day < needed:
        log.warning("CHIRPS ends on %s, before the %d season is complete", last_day, max(cfg.years.mapped))
    else:
        log.info("CHIRPS runs to %s: every mapped season is complete", last_day)


def run_rainfall(args, cfg: Config):
    from . import gee, rainfall

    region = _session(args, cfg)
    totals = rainfall.season_totals(region, cfg.rainfall.baseline[0], max(cfg.years.mapped))
    _launch([gee.table_to_drive(totals, "rainfall_totals", cfg, selectors=list(rainfall.COLUMNS))], args)


def run_sites(args, cfg: Config):
    from . import gee, sites

    _session(args, cfg)
    candidates = sites.candidate_sites(gee.areas(cfg), cfg)
    _launch(
        [gee.table_to_drive(candidates, "sites_candidates", cfg, selectors=["lon", "lat", "stratum", "test_area"])],
        args,
    )


def run_water(args, cfg: Config):
    from . import gee, water
    from .seasons import seasons

    region = _session(args, cfg)
    tasks = [
        gee.image_to_asset(
            water.water_group(s, region, cfg),
            water.asset_name(s, _suffix(args)),
            region,
            cfg,
            scale=water.DISTANCE_SCALE_M,
            pyramiding={".default": "mode"},
        )
        for s in seasons(args.years or cfg.years.mapped)
    ]
    _launch(tasks, args)


def run_table(args, cfg: Config):
    from . import labels, mapping

    region = _session(args, cfg)
    clean = labels.clean(pd.read_csv(args.labels), cfg)
    log.info("%d labeled site-years accepted", len(clean))
    _launch(mapping.export_training_table(clean, cfg, region), args, overwrite=True)
    log.info("the training table changed: redraw existing maps with `wellwatch maps --overwrite`")


def run_maps(args, cfg: Config):
    from . import mapping

    region = _session(args, cfg)
    check_year = args.check_year or cfg.years.labeled[-1]
    for season in ("winter", "summer"):
        log.info("Earth Engine held-out-year check: %s", mapping.holdout_check(cfg, season, check_year))
    maps = mapping.export_maps(args.years or cfg.years.mapped, region, cfg, _suffix(args))
    _launch(maps + mapping.export_classifiers(cfg), args)


def run_site_features(args, cfg: Config):
    from . import gee, yearcheck

    region = _session(args, cfg)
    sheet = pd.read_csv(args.sheet)
    years = args.years or cfg.years.mapped
    table = yearcheck.site_features(sheet, years, region, cfg)
    _launch([gee.table_to_drive(table, yearcheck.SITE_FEATURES, cfg, selectors=yearcheck.SITE_COLUMNS)], args)
    log.info(
        "%d sites x %d years; next: `wellwatch years-check site_features.csv training_table.csv`",
        sheet.site_id.nunique(),
        len(years),
    )


def run_years_check(args, cfg: Config):
    from . import yearcheck

    report = yearcheck.year_coverage(pd.read_csv(args.site_features), pd.read_csv(args.table), cfg, args.season)
    log.info(
        "how well the label years cover each year (%s inputs; dissimilarity threshold %.3f):\n%s",
        args.season,
        report.attrs["threshold"],
        report.to_string(index=False),
    )
    flagged = report[report["verdict"].str.startswith(("new", "partly"))]
    for row in flagged.itertuples():
        log.warning("%d: %.0f%% of site-years inside; %s (%s)", row.year, 100 * row.inside, row.verdict, row.drivers)
    if flagged.empty:
        log.info("the label years cover every mapped year")
    args.out.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out / f"year_coverage_{args.season}.csv", index=False)
    try:
        from . import plots
    except ImportError:
        return 0
    plots.year_coverage(report).savefig(args.out / f"year_coverage_{args.season}.png")
    log.info("wrote %s", args.out / f"year_coverage_{args.season}.csv")
    return 1 if report["verdict"].str.startswith("new").any() else 0


def run_areas(args, cfg: Config):
    from . import gee, yearcheck

    region = _session(args, cfg)
    years = args.years or cfg.years.mapped
    table = yearcheck.class_areas(years, region, cfg, _suffix(args))
    name = yearcheck.AREAS + _suffix(args)
    _launch([gee.table_to_drive(table, name, cfg, selectors=yearcheck.AREA_COLUMNS)], args)


def run_spotcheck(args, cfg: Config):
    from . import gee, yearcheck

    if args.year in cfg.years.labeled:
        log.warning("%d is a label year: a spot check there repeats what the labels already test", args.year)
    region = _session(args, cfg)
    sample = yearcheck.spot_sample(args.year, region, cfg, args.per_class, args.seed, _suffix(args))
    name = f"spotcheck_{args.year}_sample{_suffix(args)}"
    _launch([gee.table_to_drive(sample, name, cfg, selectors=yearcheck.SAMPLE_COLUMNS)], args)
    log.info("next: `wellwatch spotcheck-sheet %s.csv` once the export is in Drive", name)


def run_cells(args, cfg: Config):
    from . import hotspots

    region = _session(args, cfg)
    _launch(hotspots.export_cells(region, args.years or cfg.years.mapped, cfg, _suffix(args)), args)


def run_push_sites(args, cfg: Config):
    from . import gee, sites

    _session(args, cfg)
    sheet = pd.read_csv(args.sheet)
    _launch([gee.table_to_asset(sites.sites_collection(sheet), args.name, cfg)], args, overwrite=True)


def run_publish(args, cfg: Config):
    from . import hotspots

    _session(args, cfg)
    _launch(hotspots.publish(pd.read_csv(args.ranked), cfg), args, overwrite=True)


def run_webmap(args, cfg: Config):
    from . import rainfall, webmap

    totals = rainfall.with_anomalies(pd.read_csv(args.rainfall), cfg.rainfall.baseline, cfg.rainfall.drought_below_pct)
    droughts = rainfall.drought_years(totals, cfg.years.mapped)
    labeled = totals[totals["season_end"].isin(cfg.years.labeled)]
    wet = int(labeled.loc[labeled["pct_of_normal"].idxmax(), "season_end"])
    site = Path(cfg.publish.site)
    if args.layers:
        from . import gee

        gee.connect(cfg)
        areas = gee.areas(cfg)
        webmap.download_layers(cfg.years.mapped, areas.study, cfg, site)
        webmap.download_layers([wet, max(droughts)], areas.pilot, cfg, site, prefix="pilot_")
    outputs = args.ranked.parent
    downloads = [p for p in (outputs / "hotspots.xlsx", outputs / "hotspots.kml") if p.exists()]
    written = webmap.build_site(
        pd.read_csv(args.ranked), cfg.years.mapped, droughts, cfg, site, wet_year=wet, downloads=downloads
    )
    log.info("wrote %s", ", ".join(str(p) for p in written))
    log.info("open %s in a browser; keep it ready in case the app is slow", site / "index.html")
    return 0


# Offline steps ----------------------------------------------------------------


def run_sheet(args, cfg: Config):
    from . import sites

    args.out.mkdir(parents=True, exist_ok=True)
    sheet = sites.label_sheet(pd.read_csv(args.candidates), cfg)
    blind = sites.blind_sheet(sheet)
    sheet.to_csv(args.out / "label_sheet.csv", index=False)
    blind.to_csv(args.out / "label_sheet_second.csv", index=False)
    per_person = sheet.drop_duplicates("site_id").groupby("labeler").size().to_dict()
    log.info("%d sites x %d years; per labeler: %s", sheet.site_id.nunique(), len(cfg.years.labeled), per_person)
    log.info("wrote %s and %s", args.out / "label_sheet.csv", args.out / "label_sheet_second.csv")


def run_drought(args, cfg: Config):
    from . import rainfall

    totals = pd.read_csv(args.rainfall)
    report = rainfall.drought_report(totals, cfg)
    log.info("seasons since %d:\n%s", min(cfg.years.mapped), report.to_string(index=False))
    era5 = rainfall.agreement(totals)
    log.info("CHIRPS v3 against ERA5-Land: r = %.2f over %d seasons", era5["r"], era5["seasons"])
    v2 = rainfall.agreement(totals, "chirps_v2_mm")
    if v2["seasons"]:
        log.info("CHIRPS v3 against v2.0: r = %.2f over %d seasons", v2["r"], v2["seasons"])
    for _, row in report[~report["agree"]].iterrows():
        log.warning("%d: the three drought tests disagree; call it borderline when you present it", row.season_end)
    labeled = report[report["labeled"]]
    log.info(
        "label years: %s",
        ", ".join(f"{r.season_end} {r.pct_of_normal:.0f}% of normal, SPI {r.spi:+.2f}" for r in labeled.itertuples()),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out / "drought_seasons.csv", index=False)
    summary = pd.DataFrame([{"compared_with": "ERA5-Land", **era5}, {"compared_with": "CHIRPS v2.0", **v2}]).rename(
        columns={"r": "pearson_r"}
    )
    summary.to_csv(args.out / "rain_agreement.csv", index=False)
    try:
        from . import plots
    except ImportError:
        return 0
    table = rainfall.with_anomalies(totals, cfg.rainfall.baseline, cfg.rainfall.drought_below_pct)
    plots.rainfall(table, cfg.rainfall.drought_below_pct, highlight=cfg.years.labeled).savefig(
        args.out / "rainfall.png"
    )
    log.info(
        "wrote %s, %s and %s",
        args.out / "drought_seasons.csv",
        args.out / "rain_agreement.csv",
        args.out / "rainfall.png",
    )
    return 0


def run_areas_check(args, cfg: Config):
    from . import rainfall, yearcheck

    rain = rainfall.with_anomalies(pd.read_csv(args.rainfall), cfg.rainfall.baseline, cfg.rainfall.drought_below_pct)
    table, checks = yearcheck.areas_vs_rain(pd.read_csv(args.areas), rain)
    log.info("mapped areas by year (km2, inside farmland):\n%s", table.to_string(index=False))
    log.info("plausibility checks:\n%s", checks.to_string(index=False))
    failed = checks[checks["ok"] == False]  # noqa: E712 (None marks a check that is only reported)
    for row in failed.itertuples():
        log.warning("failed: %s (%s, expected %s)", row.check, row.value, row.expected)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "areas_by_year.csv", index=False)
    checks.to_csv(args.out / "areas_checks.csv", index=False)
    try:
        from . import plots
    except ImportError:
        return 0
    plots.areas_by_year(table).savefig(args.out / "areas_by_year.png")
    log.info("wrote %s", args.out / "areas_by_year.png")
    return 1 if len(failed) else 0


def run_spotcheck_sheet(args, cfg: Config):
    from . import yearcheck

    sample = pd.read_csv(args.sample)
    sheet, key = yearcheck.spot_sheet(sample, cfg)
    year = int(sheet["year"].iloc[0])
    args.out.mkdir(parents=True, exist_ok=True)
    sheet_path, key_path = args.out / f"spotcheck_{year}_sheet.csv", args.out / f"spotcheck_{year}_key.csv"
    sheet.to_csv(sheet_path, index=False)
    key.to_csv(key_path, index=False)
    log.info("%d points; per labeler: %s", len(sheet), sheet.groupby("labeler").size().to_dict())
    log.info("share %s with the labelers; keep %s away from them until they finish", sheet_path, key_path)
    log.info("then: `wellwatch push-sites %s --name spotcheck_%d`", sheet_path, year)


def run_spotcheck_score(args, cfg: Config):
    from . import yearcheck

    summary, table, matrix = yearcheck.score_spotcheck(pd.read_csv(args.sheet), pd.read_csv(args.key))
    log.info(
        "%d spot check: overall accuracy %.2f ± %.2f, macro-F1 %.2f, on %d of %d points (%d marked low confidence)",
        summary["year"],
        summary["overall_accuracy"],
        summary["overall_ci95"],
        summary["macro_f1"],
        summary["points_labeled"],
        summary["points_in_key"],
        summary["low_confidence"],
    )
    log.info("by class (95%% intervals, areas in km2):\n%s", table.round(3).to_string())
    log.info("points, mapped against labeled:\n%s", matrix.to_string())
    args.out.mkdir(parents=True, exist_ok=True)
    year = summary["year"]
    table.round(4).to_csv(args.out / f"spotcheck_{year}_by_class.csv")
    pd.Series(summary).to_csv(args.out / f"spotcheck_{year}_summary.csv", header=["value"], index_label="metric")
    matrix.to_csv(args.out / f"spotcheck_{year}_matrix.csv")
    return 0


def run_labels(args, cfg: Config):
    from . import labels

    try:
        first = labels.clean(pd.read_csv(args.sheet), cfg)
    except labels.LabelError as err:
        log.error("%s", err)
        return 1
    for kind in ("winter", "summer"):
        counts = labels.usable(first, kind)[f"{kind}_class"].map(labels.CLASSES[kind]).value_counts()
        log.info("%s, usable for training:\n%s", kind, counts.to_string())
    if args.second:
        second = labels.clean(pd.read_csv(args.second), cfg)
        for kind in ("winter", "summer"):
            result = labels.agreement(first, second, kind)
            log.info(
                "%s agreement on %d site-years: kappa %.2f\n%s", kind, result["n"], result["kappa"], result["matrix"]
            )
    return 0


def run_evaluate(args, cfg: Config):
    from . import evaluation, models
    from .features import add_relative
    from .labels import CLASSES, IRRIGATED
    from .sites import reference_latitude

    table = add_relative(pd.read_csv(args.table))  # year-relative greenness
    season = args.season
    args.out.mkdir(parents=True, exist_ok=True)
    sentinel_specs = models.candidates(season, cfg, embeddings=False)
    summary = evaluation.compare(sentinel_specs, table, season)
    summary["compared_on"] = "all labeled rows"
    if "A00" in table and table["A00"].notna().any():
        pair = [s for s in models.candidates(season, cfg) if s.name in ("Random Forest", "AlphaEarth + phenology")]
        with_embeddings = evaluation.compare(pair, table, season)
        years = sorted(table.loc[table["A00"].notna(), "year"].unique().tolist())
        with_embeddings["compared_on"] = "rows with AlphaEarth (" + ", ".join(str(int(y)) for y in years) + ")"
        summary = pd.concat([summary, with_embeddings], ignore_index=True)
    log.info("model comparison (%s):\n%s", season, summary.to_string(index=False))
    summary.to_csv(args.out / f"model_comparison_{season}.csv", index=False)

    forest = next(s for s in sentinel_specs if s.name == "Random Forest")
    years = evaluation.held_out_years(forest, table, season)
    leaky = evaluation.random_cv(forest, table, season).macro_f1
    honest = evaluation.spatial_cv(forest, table, season)
    log.info("held-out years:\n%s", years.to_string(index=False))
    log.info("random split %.3f vs spatial blocks %.3f (the gap is what leakage would hide)", leaky, honest.macro_f1)
    years.to_csv(args.out / f"held_out_years_{season}.csv", index=False)
    honest.per_class(CLASSES[season]).to_csv(args.out / f"per_class_{season}.csv")
    irrigated_f1 = honest.binary_f1(IRRIGATED[season])
    log.info("irrigated against everything else: F1 %.3f", irrigated_f1)

    # What a reviewer asks next: does the score hinge on the block size, is the
    # confidence honest, and does the model read the fields or just the year's rain?
    blocks = evaluation.block_sensitivity(forest, table, season, reference_latitude(cfg))
    log.info("spatial blocks of other sizes:\n%s", blocks.to_string(index=False))
    blocks.to_csv(args.out / f"block_sizes_{season}.csv", index=False)
    reliability = evaluation.calibration(honest)
    log.info(
        "confidence against accuracy (expected calibration error %.3f):\n%s",
        reliability.attrs["ece"],
        reliability.to_string(index=False),
    )
    reliability.to_csv(args.out / f"calibration_{season}.csv", index=False)
    headline = {
        "macro_f1_spatial_blocks": honest.macro_f1,
        "macro_f1_random_split": leaky,
        "irrigated_f1_spatial_blocks": irrigated_f1,
        "worst_held_out_year_macro_f1": years["macro_f1"].min() if len(years) else float("nan"),
        "macro_f1_block_size_range": blocks["macro_f1"].max() - blocks["macro_f1"].min(),
        "expected_calibration_error": reliability.attrs["ece"],
        "labeled_rows": len(honest.y_true),
    }
    # Does the model read the fields or the year? Score it without the year-relative
    # inputs, and with the season's rain added back.
    from .features import RELATIVE

    with_rain = models.ModelSpec(f"{forest.name} + rain_anom", forest.estimator, (*forest.features, "rain_anom"))
    checks = pd.concat(
        [
            evaluation.ablation(forest, table, season, drop=RELATIVE),
            evaluation.ablation(with_rain, table, season, drop=("rain_anom",)).iloc[:1],
        ],
        ignore_index=True,
    )
    checks.loc[1, "model"] = f"{forest.name} without year-relative NDVI"
    log.info("year checks:\n%s", checks.to_string(index=False))
    checks.to_csv(args.out / f"ablation_{season}.csv", index=False)
    headline["macro_f1_without_relative_ndvi"] = checks["macro_f1"].iloc[1]
    headline["macro_f1_with_rain_anom_added"] = checks["macro_f1"].iloc[2]

    if args.final_test:
        result = evaluation.final_test(forest, table, season)
        log.info("Tal Tamer test: macro-F1 %.3f on %d sites", result.macro_f1, len(result.y_true))
        headline["tal_tamer_macro_f1"] = result.macro_f1
        headline["tal_tamer_irrigated_f1"] = result.binary_f1(IRRIGATED[season])
        result.per_class(CLASSES[season]).to_csv(args.out / f"tal_tamer_{season}.csv")
    headline = pd.Series(
        {k: round(float(v), 3) if isinstance(v, float) else v for k, v in headline.items()}, name="value"
    )
    headline.to_csv(args.out / f"headline_{season}.csv", index_label="metric")
    log.info("numbers for the slides (%s):\n%s", args.out / f"headline_{season}.csv", headline.to_string())

    try:
        from . import plots
    except ImportError:
        return 0
    plots.confusion(honest, season).savefig(args.out / f"confusion_{season}.png")
    if honest.proba is not None:
        plots.roc(honest, season).savefig(args.out / f"roc_{season}.png")
        plots.reliability(reliability, f"Is the {season} confidence honest?").savefig(
            args.out / f"reliability_{season}.png"
        )
    log.info("reports written to %s", args.out)
    return 0


def run_rank(args, cfg: Config):
    from . import deliver, hotspots, rainfall

    totals = rainfall.with_anomalies(pd.read_csv(args.rainfall), cfg.rainfall.baseline, cfg.rainfall.drought_below_pct)
    droughts = rainfall.drought_years(totals, cfg.years.mapped)
    log.info("drought years among the mapped years: %s", droughts)
    ranked = hotspots.rank(pd.read_csv(args.cells), cfg.years.mapped, droughts, cfg)
    ranked["robust"] = hotspots.robust_top(ranked, cfg.hotspots.high_quantile)
    log.info("priorities: %s", ranked["priority"].value_counts().to_dict())
    log.info(
        "ranking sensitivity:\n%s", hotspots.sensitivity(ranked, cfg.hotspots.high_quantile).to_string(index=False)
    )

    args.out.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(args.out / "hotspots_ranked.csv", index=False)
    districts = hotspots.by_district(ranked)
    districts.to_csv(args.out / "hotspots_by_district.csv")
    log.info("by district:\n%s", districts.to_string())
    written = deliver.write_list(ranked, args.out)
    try:
        written.append(deliver.write_kml(ranked, args.out / "hotspots.kml"))
    except ImportError:
        log.warning("simplekml is not installed; skipped the KML file")
    written.append(deliver.field_cards(ranked, args.out / "field_cards_ar.html"))
    log.info("wrote %s", ", ".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
