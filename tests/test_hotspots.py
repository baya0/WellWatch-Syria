import pandas as pd
import pytest

from wellwatch import deliver, hotspots, rainfall, synthetic


@pytest.fixture(scope="module")
def ranked(cfg):
    cells = synthetic.cell_stats(cfg, n_cells=1500, seed=2)
    return hotspots.rank(cells, cfg.years.mapped, [2021, 2025], cfg)


def test_priority_shares_follow_the_quantiles(ranked):
    shares = ranked.priority.value_counts(normalize=True)
    assert shares["High"] == pytest.approx(0.10, abs=0.01)
    assert shares["Medium"] == pytest.approx(0.20, abs=0.01)


def test_ranked_by_score_with_valid_reasons(ranked):
    assert ranked.score.is_monotonic_decreasing
    assert set(ranked.reason_1) | set(ranked.reason_2) <= set(hotspots.COMPONENTS)
    assert (ranked.reason_1 != ranked.reason_2).all()


def test_high_cells_have_more_groundwater_irrigation(ranked):
    by_priority = ranked.groupby("priority").drought_share.mean()
    assert by_priority["High"] > by_priority["Medium"] > by_priority["Low"]


def test_sparse_farmland_is_left_out(cfg):
    cells = synthetic.cell_stats(cfg, n_cells=500, seed=4)
    ranked = hotspots.rank(cells, cfg.years.mapped, [2021, 2025], cfg)
    assert (ranked.crop_frac >= cfg.hotspots.min_crop_fraction).all()


def test_ranking_needs_drought_and_normal_years(cfg):
    cells = synthetic.cell_stats(cfg, n_cells=50)
    with pytest.raises(ValueError):
        hotspots.rank(cells, cfg.years.mapped, [], cfg)


def test_district_summary(ranked):
    table = hotspots.by_district(ranked)
    assert table["cells"].sum() == len(ranked)
    assert table["High"].sum() == (ranked.priority == "High").sum()


def test_sensitivity_and_robust_cells(ranked, cfg):
    table = hotspots.sensitivity(ranked, cfg.hotspots.high_quantile)
    assert table.jaccard.between(0, 1).all()
    robust = hotspots.robust_top(ranked, cfg.hotspots.high_quantile)
    assert robust.sum() <= (ranked.priority == "High").sum()


def test_drought_years_from_rainfall(cfg):
    years = list(range(1992, 2026))
    totals = pd.DataFrame({"season_end": years, "chirps_mm": [400.0] * len(years)})
    totals.loc[totals.season_end == 2021, "chirps_mm"] = 260
    totals.loc[totals.season_end == 2019, "chirps_mm"] = 650
    table = rainfall.with_anomalies(totals, cfg.rainfall.baseline, cfg.rainfall.drought_below_pct)
    assert rainfall.drought_years(table, cfg.years.mapped) == [2021]


def test_partner_files(ranked, tmp_path):
    written = deliver.write_list(ranked, tmp_path)
    assert all(p.exists() for p in written)
    listing = pd.read_csv(tmp_path / "hotspots.csv")
    assert listing["rank"].iloc[0] == 1
    assert listing.maps_link.str.startswith("https://www.google.com/maps?q=").all()
    cards = deliver.field_cards(ranked, tmp_path / "cards.html", top=5)
    html = cards.read_text(encoding="utf-8")
    assert html.count('class="card"') == 5 and 'dir="rtl"' in html


def test_kml(ranked, tmp_path):
    pytest.importorskip("simplekml")
    path = deliver.write_kml(ranked, tmp_path / "hotspots.kml")
    assert path.read_text(encoding="utf-8").count("<Placemark") == (ranked.priority != "Low").sum()


def test_well_failure_compares_like_with_like(cfg):
    years, droughts = [2021, 2022, 2023, 2024, 2025, 2026], [2021, 2025]
    steady = {f"gw_w{y}": 0.4 for y in years} | {f"gw_s{y}": 0.3 for y in years}
    cells = pd.DataFrame(
        [
            steady | {"gw_w2026": 0.1},  # pumped less in a wet winter: not a failure
            steady | {"gw_s2026": 0.05},  # the summer crop vanished
            steady | {"gw_w2025": 0.1},  # the latest drought winter fell far below the earlier one
            steady | {"gw_s2026": 0.25},  # a small dip
        ]
    )
    basis = hotspots.failure_basis(cells, years, droughts, cfg.hotspots.failure_min_share, 0.5)
    assert basis.tolist() == ["", "last summer", "latest drought winter", ""]


def test_well_failure_needs_irrigation_to_lose(cfg):
    years = [2023, 2024, 2025, 2026]
    cells = pd.DataFrame([{f"gw_s{y}": 0.1 for y in years} | {"gw_s2026": 0.0} | {f"gw_w{y}": 0.1 for y in years}])
    assert hotspots.failure_basis(cells, years, [2025], cfg.hotspots.failure_min_share, 0.5).tolist() == [""]


def test_wet_last_year_does_not_flood_the_failure_flag(cfg):
    # In the synthetic cells the last mapped year (2026) is wet, so winter pumping drops
    # everywhere; only the planted failures should be flagged.
    cells = synthetic.cell_stats(cfg, n_cells=4000, seed=2)
    ranked = hotspots.rank(cells, cfg.years.mapped, [2021, 2025], cfg)
    flagged, truth = ranked.possible_well_failure, ranked.truth_failing
    assert (flagged & truth).sum() / flagged.sum() >= 0.9
    had_irrigation = ranked[[f"gw_s{y}" for y in cfg.years.mapped[-4:-1]]].mean(axis=1) >= 0.2
    assert (flagged & truth).sum() == (truth & had_irrigation).sum()
    assert set(ranked.loc[flagged, "failure_basis"]) <= {
        "last summer",
        "latest drought winter",
        "last summer and latest drought winter",
    }
