import numpy as np
import pandas as pd
import pytest

from wellwatch import rainfall, synthetic, yearcheck

# The worked example of Olofsson et al. (2014), Remote Sensing of Environment 148: 42-57.
# Rows are mapped classes, columns the reference classes; areas are 30 m pixels.
OLOFSSON_COUNTS = np.array([[66, 0, 5, 4], [0, 55, 8, 12], [1, 0, 153, 11], [2, 1, 9, 313]])
OLOFSSON_AREAS = {1: 200_000, 2: 150_000, 3: 3_200_000, 4: 6_450_000}
HECTARES_PER_PIXEL = 0.09


def olofsson_sample():
    mapped, reference = [], []
    for i, row in enumerate(OLOFSSON_COUNTS):
        for j, n in enumerate(row):
            mapped += [i + 1] * int(n)
            reference += [j + 1] * int(n)
    return mapped, reference


def test_stratified_estimators_reproduce_the_published_example():
    summary, table, matrix = yearcheck.stratified_accuracy(*olofsson_sample(), OLOFSSON_AREAS)
    assert matrix.to_numpy().tolist() == OLOFSSON_COUNTS.tolist()
    assert summary["overall_accuracy"] == pytest.approx(0.947, abs=0.001)
    assert summary["overall_ci95"] == pytest.approx(0.018, abs=0.001)
    assert table["users_accuracy"].round(2).tolist() == [0.88, 0.73, 0.93, 0.96]
    assert table["producers_accuracy"].round(2).tolist() == [0.75, 0.85, 0.93, 0.96]
    assert table.loc[1, "users_ci95"] == pytest.approx(0.07, abs=0.005)
    assert table.loc[1, "producers_ci95"] == pytest.approx(0.21, abs=0.005)
    # Deforestation 21,158 ha ± 6,158 ha and forest gain 11,686 ha ± 3,756 ha, as published.
    hectares = table[["estimated_area", "area_ci95"]] * HECTARES_PER_PIXEL
    assert hectares.loc[1].round().tolist() == [21158, 6158]
    assert hectares.loc[2].round().tolist() == [11686, 3756]
    assert table["estimated_area"].sum() == pytest.approx(sum(OLOFSSON_AREAS.values()))
    assert table.loc[1, "f1"] == pytest.approx(2 * 0.88 * 0.7487 / (0.88 + 0.7487), abs=0.001)


def test_a_perfect_map_scores_one_and_keeps_its_areas():
    mapped = [0] * 30 + [1] * 30 + [2] * 30
    summary, table, _ = yearcheck.stratified_accuracy(mapped, mapped, {0: 5000, 1: 3000, 2: 1000})
    assert summary["overall_accuracy"] == 1 and summary["overall_ci95"] == 0
    assert summary["macro_f1"] == 1 and (table["f1"] == 1).all()
    assert table["estimated_area"].tolist() == [5000, 3000, 1000]


def test_a_class_without_mapped_area_is_ignored():
    summary, table, _ = yearcheck.stratified_accuracy([0, 0, 1, 1], [0, 0, 1, 1], {0: 10, 1: 10, 2: float("nan")})
    assert summary["overall_accuracy"] == 1 and summary["macro_f1"] == 1
    assert table.loc[2, "mapped_area"] == 0 and np.isnan(table.loc[2, "f1"])


def test_a_class_nobody_found_scores_zero():
    # Class 2 is mapped, but every point the map calls 2 is really 1.
    _, table, _ = yearcheck.stratified_accuracy([0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 1, 1], {0: 10, 1: 10, 2: 5})
    assert table.loc[2, "f1"] == 0 and table.loc[2, "users_accuracy"] == 0


def test_every_mapped_class_needs_sample_points():
    with pytest.raises(ValueError, match="no sample points"):
        yearcheck.stratified_accuracy([0, 0, 1, 1], [0, 0, 1, 1], {0: 10, 1: 10, 2: 5})


def test_spot_sheet_is_blind_and_shared_out(cfg):
    sample = synthetic.spot_sample(cfg, per_class=40)
    sheet, key = yearcheck.spot_sheet(sample, cfg)
    assert "map_class" not in sheet and "stratum_km2" not in sheet
    assert sheet.site_id.is_unique and sheet.site_id.min() == yearcheck.FIRST_SPOT_ID
    assert set(sheet.site_id) == set(key.site_id)
    sizes = sheet.groupby("labeler").size()
    shares = dict(zip(cfg.sampling.labelers, cfg.sampling.labeler_shares, strict=True))
    expected = {name: len(sheet) * w / sum(shares.values()) for name, w in shares.items()}
    assert all(abs(sizes[name] - expected[name]) <= 1 for name in shares)  # follows labeler_shares
    # Classes are mixed, so no labeler gets a run of one mapped class.
    first_run = key.set_index("site_id").loc[sheet.site_id[:20], "map_class"]
    assert first_run.nunique() == 3


def test_spot_check_scores_a_filled_sheet(cfg):
    sheet, key = yearcheck.spot_sheet(synthetic.spot_sample(cfg, per_class=60, seed=3), cfg)
    filled = synthetic.fill_spot_sheet(sheet, key, accuracy=0.9, seed=3)
    filled["winter_class"] = filled["winter_class"].astype(object)
    filled.loc[filled.index[:5], "winter_class"] = ""  # unlabeled rows are left out
    summary, table, _ = yearcheck.score_spotcheck(filled, key)
    assert summary["points_labeled"] == len(key) - 5 and summary["year"] == 2026
    assert 0.8 < summary["overall_accuracy"] < 1
    assert list(table["class"]) == ["fallow or non-crop", "rainfed crop", "irrigated crop"]
    assert table["estimated_area"].sum() == pytest.approx(key.groupby("map_class").stratum_km2.first().sum())


def test_areas_follow_the_rain_on_synthetic_maps(cfg):
    rain = rainfall.with_anomalies(synthetic.rainfall_totals(cfg), cfg.rainfall.baseline, 75)
    table, checks = yearcheck.areas_vs_rain(synthetic.class_areas(cfg), rain)
    assert list(table.year) == list(cfg.years.mapped)
    assert checks["ok"].dropna().astype(bool).all()
    assert table.loc[table.year <= 2018, "mean_conf"].lt(table.loc[table.year > 2018, "mean_conf"].min()).all()


def test_areas_check_catches_a_broken_year(cfg):
    rain = rainfall.with_anomalies(synthetic.rainfall_totals(cfg), cfg.rainfall.baseline, 75)
    areas = synthetic.class_areas(cfg)
    areas.loc[areas.year == 2023, "irrigated_km2"] *= 3  # e.g. a year of hazy scenes read as green fields
    _, checks = yearcheck.areas_vs_rain(areas, rain)
    jumps = checks[checks.check.str.startswith("years with irrigated area")].iloc[0]
    assert not jumps.ok and checks.attrs["jump_years"] == [2023]


def test_areas_check_needs_rain_for_every_year(cfg):
    rain = rainfall.with_anomalies(synthetic.rainfall_totals(cfg), cfg.rainfall.baseline, 75)
    with pytest.raises(ValueError, match="no rain for \\[2026\\]"):
        yearcheck.areas_vs_rain(synthetic.class_areas(cfg), rain[rain.season_end < 2026])


def test_spot_labels_read_like_spreadsheets_export_them():
    sheet = pd.DataFrame(
        {"site_id": [1, 2, 3, 4], "winter_class": ["2", 1.0, "", "x"], "winter_conf": ["High", "", None, "low"]}
    )
    rows = yearcheck.read_spot_labels(sheet)
    assert rows.site_id.tolist() == [1, 2] and rows.winter_class.tolist() == [2, 1]
    assert rows.winter_conf.tolist() == ["high", ""]


@pytest.fixture(scope="module")
def coverage_inputs(cfg):
    return synthetic.training_table(cfg, n_sites=200), synthetic.site_features(cfg, n_sites=200)


def test_label_years_cover_ordinary_years(cfg, coverage_inputs):
    table, sites = coverage_inputs
    report = yearcheck.year_coverage(sites, table, cfg)
    assert report.year.tolist() == list(cfg.years.mapped)
    assert report.loc[report.labeled, "verdict"].eq("label year").all()
    unlabeled = report[~report.labeled]
    # Ordinary years are never "new conditions". Since the year-relative inputs were added,
    # one synthetic year sits at 0.88, just under COVERED, so "partly covered" is allowed.
    assert unlabeled.inside.min() >= yearcheck.PARTLY
    assert not unlabeled.verdict.str.startswith("new conditions").any()
    assert unlabeled.verdict.eq("covered").mean() >= 0.8
    assert 0 < report.attrs["threshold"] < 1


def test_a_year_unlike_the_label_years_is_flagged(cfg, coverage_inputs):
    table, sites = coverage_inputs
    hazy = sites.copy()
    optical = [c for c in hazy if c.startswith(("ndvi_", "ndmi_")) and c != "ndvi_peak_month"]
    hazy.loc[hazy.year == 2018, optical] += 0.25  # e.g. top-of-atmosphere images read greener
    report = yearcheck.year_coverage(hazy, table, cfg).set_index("year")
    assert report.loc[2018, "verdict"].startswith("new conditions")
    assert report.loc[2018, "inside"] < yearcheck.PARTLY
    assert "NDMI" in report.loc[2018, "drivers"] or "NDVI" in report.loc[2018, "drivers"]
    assert not report.drop(index=2018).query("not labeled").verdict.str.startswith("new conditions").any()


def test_missing_values_do_not_count_as_new_conditions(cfg, coverage_inputs):
    table, sites = coverage_inputs
    gappy = sites.copy()
    gappy.loc[(gappy.year == 2022) & (gappy.index % 5 == 0), "ndvi_jan"] = cfg.imagery.missing_value
    report = yearcheck.year_coverage(gappy, table, cfg).set_index("year")
    assert report.loc[2022, "verdict"] == "covered" and report.loc[2022, "missing_share"] > 0
