import pytest

from wellwatch import cli


def test_help_for_every_step(capsys):
    with pytest.raises(SystemExit) as done:
        cli.main(["-h"])
    assert done.value.code == 0
    listing = capsys.readouterr().out
    # step names sit four spaces in; wrapped help lines are indented further
    steps = [line.split()[0] for line in listing.splitlines() if line.startswith("    ") and line[4] != " "]
    new_steps = {"drought", "areas", "areas-check", "spotcheck", "spotcheck-sheet", "spotcheck-score"}
    assert new_steps | {"site-features", "years-check"} <= set(steps)
    for step in steps:
        with pytest.raises(SystemExit) as done:
            cli.main([step, "-h"])
        assert done.value.code == 0, step
        assert hasattr(cli, "run_" + step.replace("-", "_")), step


def test_offline_checks_run_end_to_end(cfg, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import pandas as pd

    from wellwatch import synthetic

    rain, areas, sample = tmp_path / "rain.csv", tmp_path / "areas.csv", tmp_path / "sample.csv"
    synthetic.rainfall_totals(cfg).to_csv(rain, index=False)
    synthetic.class_areas(cfg).to_csv(areas, index=False)
    synthetic.spot_sample(cfg, per_class=20).to_csv(sample, index=False)
    out = tmp_path / "reports"
    assert cli.main(["drought", str(rain), "--out", str(out)]) == 0
    assert cli.main(["areas-check", str(areas), str(rain), "--out", str(out)]) == 0
    assert cli.main(["spotcheck-sheet", str(sample), "-o", str(tmp_path / "spot")]) == 0
    sheet = pd.read_csv(tmp_path / "spot" / "spotcheck_2026_sheet.csv")
    key = pd.read_csv(tmp_path / "spot" / "spotcheck_2026_key.csv")
    synthetic.fill_spot_sheet(sheet, key).to_csv(tmp_path / "filled.csv", index=False)
    key_path = tmp_path / "spot" / "spotcheck_2026_key.csv"
    assert cli.main(["spotcheck-score", str(tmp_path / "filled.csv"), str(key_path), "--out", str(out)]) == 0
    table, sites = tmp_path / "table.csv", tmp_path / "sites.csv"
    synthetic.training_table(cfg, n_sites=120).to_csv(table, index=False)
    synthetic.site_features(cfg, n_sites=120).to_csv(sites, index=False)
    assert cli.main(["years-check", str(sites), str(table), "--out", str(out)]) == 0
    written = {p.name for p in out.iterdir()}
    expected = {"drought_seasons.csv", "rain_agreement.csv", "areas_checks.csv", "spotcheck_2026_by_class.csv"}
    assert expected | {"year_coverage_winter.csv"} <= written
