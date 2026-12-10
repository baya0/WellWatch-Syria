"""Build every Earth Engine graph offline.

These tests cannot check values, only that each step assembles valid Earth Engine
calls with the right method and argument names. That catches most mistakes before
they cost an export.
"""

import pandas as pd
import pytest

from wellwatch import features, gee, hotspots, imagery, labels, mapping, rainfall, sites, water, webmap, yearcheck
from wellwatch.seasons import Season


@pytest.fixture(scope="module")
def ee(offline_ee):
    return offline_ee


@pytest.fixture(scope="module")
def areas(ee, cfg):
    return gee.areas(cfg)


def serialises(obj) -> bool:
    return len(obj.serialize()) > 0


def test_sentinel_collections(ee, areas, cfg):
    s = Season(2025, "winter")
    s2 = imagery.sentinel2(areas.pilot, s.start, s.end, cloud_score_min=0.6, max_cloudy_pct=80)
    s1 = imagery.sentinel1(areas.pilot, s.start, s.end, orbit_pass="DESCENDING")
    assert serialises(s2) and serialises(s1)


def test_feature_image(ee, areas, cfg):
    image = features.feature_image(2025, areas.pilot, cfg, embeddings=True)
    assert serialises(image)
    assert len(features.SENTINEL) == 40
    assert len(set(features.SENTINEL)) == len(features.SENTINEL)


def test_rainfall_totals(ee, areas):
    assert serialises(rainfall.season_totals(areas.study, 1992, 2025))


def test_water_groups_and_export(ee, areas, cfg):
    season = Season(2021, "summer")
    image = water.water_group(season, areas.pilot, cfg)
    task = gee.image_to_asset(
        image, water.asset_name(season), areas.pilot, cfg, scale=30, pyramiding={".default": "mode"}
    )
    assert task.config["description"] == "wgroup_summer_2021"
    assert serialises(image)


def test_candidate_sites(ee, areas, cfg):
    assert serialises(sites.candidate_sites(areas, cfg))


def test_training_table_and_maps(ee, areas, cfg):
    sheet = pd.DataFrame(
        {
            "site_id": [1, 1, 2],
            "lon": [41.5, 41.5, 41.7],
            "lat": [37.0, 37.0, 37.1],
            "test_area": [0, 0, 0],
            "block_id": ["a", "a", "b"],
            "year": [2019, 2021, 2019],
            "winter_class": [2, 2, 1],
            "winter_conf": ["high"] * 3,
            "summer_class": [1, 0, 0],
            "summer_conf": ["high"] * 3,
            "drop": [""] * 3,
        }
    )
    clean = labels.clean(sheet, cfg)
    table = mapping.training_table(clean, cfg, areas.pilot, embedding_years=[2019])
    assert serialises(table)
    assert serialises(mapping.season_map(2025, areas.pilot, cfg))
    assert len(mapping.export_maps([2024, 2025], areas.pilot, cfg)) == 2
    assert len(mapping.export_classifiers(cfg)) == 2


def test_sites_for_the_labeling_helper(ee, cfg):
    sheet = pd.DataFrame({"site_id": [1, 1, 2], "lon": [41.5, 41.5, 41.7], "lat": [37.0, 37.0, 37.1]})
    assert serialises(sites.sites_collection(sheet))


def test_hotspot_cells_and_publish(ee, areas, cfg):
    tasks = hotspots.export_cells(areas.pilot, [2024, 2025], cfg)
    assert [t.config["description"] for t in tasks] == ["cell_stats", "grid_1km"]
    ranked = pd.DataFrame(
        {
            "cell_id": [1, 2],
            "district": ["Quamishli", None],
            "priority": ["High", "Medium"],
            "score": [0.9, 0.7],
            "reason_1": ["drought_share", "summer_share"],
            "reason_2": ["persistence", "drought_gain"],
            "drought_share": [0.4, 0.2],
            "summer_share": [0.2, 0.1],
            "persistence": [0.8, 0.5],
            "possible_well_failure": [False, True],
            "failure_basis": [None, "last summer"],
            "source_to_check": [False, False],
            "confidence": [80.0, 70.0],
        }
    )
    assert len(hotspots.publish(ranked, cfg)) == 3


def test_backup_map_layers(ee, cfg):
    images = webmap.crop_images(ee.Image(cfg.asset("map_2025")))
    assert set(images) == {"winter", "summer"} and all(serialises(i) for i in images.values())


def test_rain_record_is_chirps_v3_with_v2_alongside(ee, areas):
    graph = rainfall.season_totals(areas.study, 2024, 2026).serialize()
    assert "UCSB-CHC/CHIRPS/V3/PENTAD" in graph and "UCSB-CHG/CHIRPS/DAILY" in graph
    assert graph.count("chirps_v2_mm") == 2  # seasons 2024 and 2025 only


def test_class_areas_and_spot_sample(ee, areas, cfg):
    table = yearcheck.class_areas([2025, 2026], areas.pilot, cfg)
    assert serialises(table) and "map_2026" in table.serialize()
    sample = yearcheck.spot_sample(2026, areas.pilot, cfg, per_class=30)
    graph = sample.serialize()
    assert "stratifiedSample" in graph and "map_2026" in graph
    task = gee.table_to_drive(sample, "spotcheck_2026_sample", cfg, selectors=yearcheck.SAMPLE_COLUMNS)
    assert task.config["description"] == "spotcheck_2026_sample"


def test_site_features_cover_every_mapped_year(ee, areas, cfg):
    sheet = pd.DataFrame({"site_id": [1, 1, 2], "lon": [40.8, 40.8, 41.1], "lat": [36.8, 36.8, 36.9]})
    table = yearcheck.site_features(sheet, cfg.years.mapped, areas.study, cfg)
    graph = table.serialize()
    assert serialises(table) and "2017" in graph and "2026" in graph
    task = gee.table_to_drive(table, yearcheck.SITE_FEATURES, cfg, selectors=yearcheck.SITE_COLUMNS)
    assert task.config["description"] == "site_features"
