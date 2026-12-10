import numpy as np
import pandas as pd
import pytest

from wellwatch import labels, sites


@pytest.fixture
def candidates(cfg):
    rng = np.random.default_rng(3)
    west, south, east, north = cfg.region.study_bbox
    n = 120
    return pd.DataFrame(
        {
            "lon": rng.uniform(west, east, n),
            "lat": rng.uniform(south, north, n),
            "stratum": rng.integers(0, 12, n),
            "test_area": (rng.random(n) < 0.1).astype(int),
        }
    )


def test_label_sheet_layout(candidates, cfg):
    sheet = sites.label_sheet(candidates, cfg)
    assert len(sheet) == len(candidates) * len(cfg.years.labeled)
    assert sheet.site_id.nunique() == len(candidates)
    assert set(sheet.labeler) == set(cfg.sampling.labelers)
    doubled = sheet.drop_duplicates("site_id").query("second_labeler != ''")
    assert (doubled.site_id % cfg.sampling.double_label_every == 0).all()
    assert (doubled.second_labeler != doubled.labeler).all()


def test_label_sheet_is_reproducible(candidates, cfg):
    pd.testing.assert_frame_equal(sites.label_sheet(candidates, cfg), sites.label_sheet(candidates, cfg))


def test_blind_sheet_hides_answers(candidates, cfg):
    sheet = sites.label_sheet(candidates, cfg)
    sheet["winter_class"] = "2"
    blind = sites.blind_sheet(sheet)
    assert (blind.winter_class == "").all()
    assert len(blind) == (sheet.second_labeler != "").sum()


def test_neighbours_share_a_block():
    assert sites.block_id(41.000, 37.000, 10, 37) == sites.block_id(41.001, 37.001, 10, 37)
    assert sites.block_id(41.0, 37.0, 10, 37) != sites.block_id(41.3, 37.0, 10, 37)


def filled(sheet):
    sheet = sheet.copy()
    sheet["winter_class"] = "2"
    sheet["winter_conf"] = "High "
    sheet["summer_class"] = ""
    sheet["summer_conf"] = ""
    sheet["drop"] = ""
    return sheet


def test_clean_accepts_and_tidies(candidates, cfg):
    clean = labels.clean(filled(sites.label_sheet(candidates, cfg)), cfg)
    assert clean.winter_class.dtype.kind == "i"
    assert set(clean.winter_conf) == {"high"}
    assert (clean.summer_class == labels.NO_LABEL).all()
    assert not clean["drop"].any()


def test_clean_reports_every_problem_with_its_row(candidates, cfg):
    sheet = filled(sites.label_sheet(candidates, cfg))
    sheet.loc[3, "winter_class"] = "irrigated"
    sheet.loc[5, "winter_conf"] = "sure"
    sheet.loc[7, "summer_conf"] = "high"
    sheet.loc[9, "year"] = 2020
    with pytest.raises(labels.LabelError) as err:
        labels.clean(sheet, cfg)
    message = str(err.value)
    for row in (5, 7, 9, 11):
        assert f"row {row}:" in message


def test_usable_keeps_trusted_training_rows(candidates, cfg):
    clean = labels.clean(filled(sites.label_sheet(candidates, cfg)), cfg)
    clean.loc[0, "winter_conf"] = "low"
    clean.loc[1, "drop"] = True
    rows = labels.usable(clean, "winter")
    assert 0 not in rows.index and 1 not in rows.index
    assert (rows.test_area == 0).all()
    assert (labels.usable(clean, "winter", test=True).test_area == 1).all()


def test_agreement(candidates, cfg):
    first = labels.clean(filled(sites.label_sheet(candidates, cfg)), cfg)
    first["winter_class"] = np.random.default_rng(0).integers(0, 3, len(first))
    assert labels.agreement(first, first.copy(), "winter")["kappa"] == pytest.approx(1.0)

    second = first.copy()
    second.loc[second.index[:60], "winter_class"] = 1
    result = labels.agreement(first, second, "winter")
    assert result["n"] == len(first)
    assert result["kappa"] < 1
    assert result["matrix"].to_numpy().sum() == len(first)


def test_clean_reads_numbers_as_spreadsheets_export_them(candidates, cfg, tmp_path):
    sheet = filled(sites.label_sheet(candidates, cfg))
    sheet.loc[0, "drop"] = "1"
    sheet.loc[1, "summer_class"] = "1"
    sheet.loc[1, "summer_conf"] = "low"
    path = tmp_path / "labels.csv"
    sheet.to_csv(path, index=False)
    clean = labels.clean(pd.read_csv(path), cfg)  # drop comes back as 1.0, classes as 2.0
    assert clean.loc[0, "drop"] and clean.loc[1, "summer_class"] == 1


def test_one_mistake_gives_one_message(candidates, cfg):
    sheet = filled(sites.label_sheet(candidates, cfg))
    sheet.loc[3, "winter_class"] = "irrigated"
    with pytest.raises(labels.LabelError) as err:
        labels.clean(sheet, cfg)
    assert str(err.value).count("row 5:") == 1


def test_share_out_follows_the_shares():
    owners = sites.share_out(558, ["A", "B", "C", "D"], (1, 1, 1, 2))
    counts = pd.Series(owners).value_counts()
    assert counts.sum() == 558 and counts["D"] == 223 and set(counts[["A", "B", "C"]]) <= {111, 112}
    runs = [owners[i] for i in range(len(owners)) if i == 0 or owners[i] != owners[i - 1]]
    assert runs == ["A", "B", "C", "D"]  # one contiguous range each


def test_second_labels_are_spread_evenly(candidates, cfg):
    seconds = sites.label_sheet(candidates, cfg).drop_duplicates("site_id").query("second_labeler != ''")
    counts = seconds.second_labeler.value_counts()
    assert counts.max() - counts.min() <= 2
