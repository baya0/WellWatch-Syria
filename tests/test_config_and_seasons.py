from datetime import date
from pathlib import Path

import pytest
import yaml

from wellwatch.config import ConfigError, load_config
from wellwatch.seasons import Season, month_start, rain_season, seasons, year_span

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "hasakeh.yaml"


def test_config_loads(cfg):
    assert cfg.region.slug == "hasakeh"
    assert cfg.years.labeled == (2019, 2021, 2025)
    assert cfg.asset("map_2025").endswith("/wellwatch/map_2025")
    assert abs(sum(cfg.hotspots.weights.values()) - 1) < 1e-9


def test_config_rejects_typos(tmp_path):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["imagery"]["cloud_score_mn"] = raw["imagery"].pop("cloud_score_min")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="cloud_score_mn"):
        load_config(path)


def test_config_rejects_weights_not_summing_to_one(tmp_path):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["hotspots"]["weights"]["persistence"] = 0.5
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="add up to 1"):
        load_config(path)


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (0, date(2024, 10, 1)),
        (2, date(2024, 12, 1)),
        (3, date(2025, 1, 1)),
        (11, date(2025, 9, 1)),
        (12, date(2025, 10, 1)),
    ],
)
def test_month_start(index, expected):
    assert month_start(2025, index) == expected


def test_month_start_rejects_out_of_range():
    with pytest.raises(ValueError):
        month_start(2025, 13)


def test_seasons_cover_the_year_without_overlap():
    winter, summer = Season(2025, "winter"), Season(2025, "summer")
    assert (winter.start, winter.end) == (date(2024, 11, 1), date(2025, 6, 1))
    assert (summer.start, summer.end) == (date(2025, 6, 1), date(2025, 10, 1))
    assert year_span(2025) == (date(2024, 10, 1), date(2025, 10, 1))
    assert rain_season(2019) == (date(2018, 10, 1), date(2019, 6, 1))
    assert [s.name for s in seasons([2021], ["summer"])] == ["summer_2021"]


def test_season_kind_is_checked():
    with pytest.raises(ValueError):
        Season(2025, "spring")


def test_every_label_year_is_mapped_and_has_a_full_rain_record(cfg):
    from wellwatch import catalog

    assert set(cfg.years.labeled) <= set(cfg.years.mapped)
    assert max(cfg.years.mapped) == 2026  # the newest season, never labeled
    assert max(cfg.years.mapped) > catalog.CHIRPS_V2_LAST_SEASON
    assert catalog.CHIRPS.startswith("UCSB-CHC/CHIRPS/V3")
