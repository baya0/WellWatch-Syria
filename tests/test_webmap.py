import json

import pytest

from wellwatch import hotspots, synthetic, webmap

pytest.importorskip("folium")


@pytest.fixture(scope="module")
def ranked(cfg):
    return hotspots.rank(synthetic.cell_stats(cfg, n_cells=800, seed=3), cfg.years.mapped, [2021, 2025], cfg)


def test_cells_carry_their_explanation(ranked, cfg):
    cells = webmap.cells_geojson(ranked, cfg.years.mapped, [2021, 2025])
    assert len(cells["features"]) == (ranked.priority != "Low").sum()
    first = cells["features"][0]["properties"]
    assert first["rank"] == 1 and first["priority"] == "High"
    assert "<svg" in first["popup"] and 'dir="rtl"' in first["popup"]
    ring = cells["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and len(ring) == 5


def test_site_without_crop_layers(ranked, cfg, tmp_path):
    written = webmap.build_site(ranked, cfg.years.mapped, [2021, 2025], cfg, tmp_path, wet_year=2019)
    names = {p.name for p in written}
    assert names == {"index.html", "hotspots.geojson"}
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "WellWatch Syria" in html and "Drought lens" not in html


def test_site_links_layers_instead_of_embedding_them(ranked, cfg, tmp_path):
    (tmp_path / "layers").mkdir()
    bounds = [[36.4, 39.9], [37.4, 42.4]]
    layers = [
        {"file": f"layers/{prefix}winter_{year}.png", "bounds": bounds, "year": year, "season": "winter"}
        for prefix in ("", "pilot_")
        for year in (2019, 2025)
    ]
    (tmp_path / webmap.LAYERS_INDEX).write_text(json.dumps(layers))
    written = webmap.build_site(ranked, cfg.years.mapped, [2021, 2025], cfg, tmp_path, wet_year=2019)
    assert (tmp_path / "lens.html") in written
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert '"layers/winter_2025.png"' in html and "data:image" not in html
    assert "Drought lens" in html
