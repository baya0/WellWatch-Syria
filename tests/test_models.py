import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from wellwatch import evaluation, models, synthetic
from wellwatch.features import RELATIVE, SENTINEL


@pytest.fixture(scope="module")
def table(cfg):
    return synthetic.training_table(cfg, n_sites=260, seed=1)


def test_synthetic_table_has_the_real_schema(table):
    assert set(SENTINEL) <= set(table.columns)
    assert table.attrs["synthetic"]
    assert table.loc[table.year == 2025, "A00"].isna().all()


def test_ndvi_rule_learns_sensible_thresholds(table):
    rows = table[table.winter_conf != "low"]
    rule = models.NdviRule("winter").fit(rows, rows.winter_class)
    assert 0.15 <= rule.crop_ <= rule.irrigated_ <= 0.7
    assert (
        evaluation.Evaluation("rule", "fit", rows.winter_class.to_numpy(), rule.predict(rows), None, (0, 1, 2)).macro_f1
        > 0.6
    )


def test_spatial_folds_never_split_a_block(table):
    groups = table.block_id.to_numpy()
    for train, test in GroupKFold(n_splits=5).split(table, groups=groups):
        assert not set(groups[train]) & set(groups[test])


def test_models_beat_the_rule_on_synthetic_data(table, cfg):
    specs = models.candidates("winter", cfg, embeddings=False)
    summary = evaluation.compare(specs, table, "winter")
    scores = dict(zip(summary.model, summary.spatial_cv_macro_f1, strict=True))
    assert scores["Random Forest"] >= scores["NDVI rule"] - 0.02
    assert scores["Random Forest"] > 0.75


def test_alphaearth_comparison_uses_common_rows(table, cfg):
    pair = [s for s in models.candidates("winter", cfg) if s.name in ("Random Forest", "AlphaEarth + phenology")]
    summary = evaluation.compare(pair, table, "winter")
    assert summary.rows.nunique() == 1


def test_held_out_years_and_final_test(table, cfg):
    forest = models.ModelSpec("Random Forest", models.random_forest(cfg), SENTINEL)
    years = evaluation.held_out_years(forest, table, "winter")
    assert sorted(years.held_out_year) == [2019, 2021, 2025]
    final = evaluation.final_test(forest, table, "winter")
    assert len(final.y_true) > 0 and 0 <= final.macro_f1 <= 1


def test_summer_rule(table):
    rows = table[table.summer_conf != "low"]
    rule = models.NdviRule("summer").fit(rows, rows.summer_class)
    assert set(np.unique(rule.predict(rows))) <= {0, 1}


def test_macro_f1_from_confusion_matches_sklearn():
    from sklearn.metrics import confusion_matrix, f1_score

    rng = np.random.default_rng(0)
    truth, pred = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    matrix = confusion_matrix(truth, pred)
    assert evaluation.macro_f1_from_confusion(matrix) == pytest.approx(f1_score(truth, pred, average="macro"))


def test_binary_f1_scores_one_class_against_the_rest():
    result = evaluation.Evaluation("m", "s", np.array([2, 2, 1, 0, 2]), np.array([2, 1, 1, 0, 2]), None, (0, 1, 2))
    assert result.binary_f1(2) == pytest.approx(0.8)  # precision 1, recall 2/3


def test_block_size_does_not_decide_the_score(table, cfg):
    from wellwatch.sites import reference_latitude

    forest = next(s for s in models.candidates("winter", cfg, embeddings=False) if s.name == "Random Forest")
    sizes = evaluation.block_sensitivity(forest, table, "winter", reference_latitude(cfg), sizes=(5, 20))
    assert sizes.block_km.tolist() == [5, 20]
    assert sizes.blocks.is_monotonic_decreasing
    assert sizes.macro_f1.max() - sizes.macro_f1.min() < 0.1


def calibrated(n, overconfident=False, seed=0):
    rng = np.random.default_rng(seed)
    top = rng.uniform(0.4, 1.0, n)
    truth = rng.integers(0, 3, n)
    correct = rng.random(n) < (0.6 if overconfident else top)
    pred = np.where(correct, truth, (truth + 1) % 3)
    proba = np.full((n, 3), 0.0)
    proba[np.arange(n), pred] = 0.99 if overconfident else top
    for k in range(3):
        rest = (1 - proba[np.arange(n), pred]) / 2
        proba[:, k] = np.where(pred == k, proba[:, k], rest)
    return evaluation.Evaluation("m", "s", truth, pred, proba, (0, 1, 2))


def test_calibration_tells_honest_from_overconfident():
    honest = evaluation.calibration(calibrated(6000))
    proud = evaluation.calibration(calibrated(6000, overconfident=True))
    assert honest.attrs["ece"] < 0.03
    assert proud.attrs["ece"] == pytest.approx(0.39, abs=0.03)
    assert honest["n"].sum() == 6000


def test_ablation_scores_the_same_rows_without_an_input(table, cfg):
    forest = next(s for s in models.candidates("winter", cfg, embeddings=False) if s.name == "Random Forest")
    result = evaluation.ablation(forest, table, "winter", drop=("ndvi_peak_month",))
    assert result.features.tolist() == [len(forest.features), len(forest.features) - 1]
    assert "without ndvi_peak_month" in result.model.iloc[1]
    relative = evaluation.ablation(forest, table, "winter", drop=RELATIVE)
    assert relative.features.tolist() == [len(forest.features), len(forest.features) - len(RELATIVE)]
    with pytest.raises(ValueError):
        evaluation.ablation(forest, table, "winter", drop=("no_such_band",))


def test_relative_greenness_uses_each_years_training_sites_only():
    from wellwatch.features import RELATIVE_BASE, add_relative

    rows = []
    for year, level in ((2019, 0.7), (2025, 0.2)):
        for i, test in enumerate([0, 0, 0, 1]):
            row = {"site_id": i, "year": year, "test_area": test}
            row.update({c: level + 0.1 * i for c in RELATIVE_BASE})
            rows.append(row)
    table = pd.DataFrame(rows)
    table.loc[0, "ndvi_apr"] = -99
    out = add_relative(table)
    # the median of the three training sites (i = 0, 1, 2) is level + 0.1; the test site does not move it
    assert out.loc[(out.year == 2025) & (out.site_id == 2), "rel_ndvi_may"].item() == pytest.approx(0.1)
    assert out.loc[(out.year == 2019) & (out.site_id == 1), "rel_ndvi_may"].item() == pytest.approx(0.0)
    assert out.loc[0, "rel_ndvi_apr"] == -99  # a missing value stays missing
    assert len(out) == len(table) and set(RELATIVE) <= set(out.columns)
