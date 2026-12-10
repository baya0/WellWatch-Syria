import numpy as np
import pandas as pd
import pytest
from scipy import stats

from wellwatch import rainfall, synthetic


def test_spi_matches_the_gamma_it_was_fitted_to():
    rng = np.random.default_rng(0)
    baseline = pd.Series(rng.gamma(8, 40, 3000))
    totals = pd.Series([150.0, 320.0, 500.0])
    expected = stats.norm.ppf(stats.gamma.cdf(totals, 8, scale=40))
    assert rainfall.spi(totals, baseline).to_numpy() == pytest.approx(expected, abs=0.05)


def test_spi_is_standard_normal_over_its_own_baseline():
    rng = np.random.default_rng(1)
    baseline = pd.Series(rng.gamma(12, 28, 400))
    scores = rainfall.spi(baseline, baseline)
    assert scores.mean() == pytest.approx(0, abs=0.1)
    assert scores.std() == pytest.approx(1, abs=0.1)
    assert scores.rank().equals(baseline.rank())  # a wetter season never scores lower


def test_spi_needs_a_real_baseline():
    assert rainfall.spi(pd.Series([300.0]), pd.Series([300.0] * 30)).isna().all()
    assert rainfall.spi(pd.Series([300.0]), pd.Series([280.0, 320.0])).isna().all()


def test_anomalies_carry_both_drought_tests(cfg):
    table = rainfall.with_anomalies(synthetic.rainfall_totals(cfg), cfg.rainfall.baseline, 75)
    by_year = table.set_index("season_end")
    assert by_year.loc[2021, "drought"] and by_year.loc[2021, "dry_by_spi"]
    assert not by_year.loc[2019, "drought"] and by_year.loc[2019, "spi"] > 1


def test_drought_report_flags_seasons_the_tests_disagree_on(cfg):
    totals = synthetic.rainfall_totals(cfg)
    report = rainfall.drought_report(totals, cfg)
    assert report["season_end"].min() == min(cfg.years.mapped)
    assert report.loc[report.labeled, "season_end"].tolist() == list(cfg.years.labeled)
    assert report.loc[report.season_end == 2026, "drought_v2"].isna().all()  # v2 stops in February 2026
    assert report["agree"].all()

    # Make v2 call 2022 a drought while v3 does not.
    totals.loc[totals.season_end == 2022, "chirps_v2_mm"] = 0.5 * totals.loc[totals.season_end == 2022, "chirps_mm"]
    report = rainfall.drought_report(totals, cfg).set_index("season_end")
    assert bool(report.loc[2022, "drought_v2"]) and not report.loc[2022, "drought"]
    assert not report.loc[2022, "agree"]


def test_agreement_between_rain_records(cfg):
    totals = synthetic.rainfall_totals(cfg)
    era5 = rainfall.agreement(totals)
    v2 = rainfall.agreement(totals, "chirps_v2_mm")
    assert 0.8 < era5["r"] <= 1 and era5["seasons"] == len(totals)
    assert v2["seasons"] == (totals.season_end <= 2025).sum()
    assert np.isnan(rainfall.agreement(totals.drop(columns="era5_mm"))["r"])
