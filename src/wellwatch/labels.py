"""Labels: the one input only people can provide.

The shared sheet is checked here before anything goes to Earth Engine, so a typo in
row 812 fails in a second with a clear message rather than an hour later inside an
export.
"""

from __future__ import annotations

import ee
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .config import Config
from .seasons import KINDS, SeasonKind

CLASSES: dict[SeasonKind, dict[int, str]] = {
    "winter": {0: "fallow or non-crop", 1: "rainfed crop", 2: "irrigated crop"},
    "summer": {0: "not cropped", 1: "irrigated crop"},
}
IRRIGATED: dict[SeasonKind, int] = {
    kind: next(code for code, name in names.items() if name.startswith("irrigated")) for kind, names in CLASSES.items()
}
CONFIDENCE = ("high", "medium", "low")
TRUSTED = ("high", "medium")
NO_LABEL = -1
REQUIRED = [
    "site_id",
    "lon",
    "lat",
    "test_area",
    "block_id",
    "year",
    "winter_class",
    "winter_conf",
    "summer_class",
    "summer_conf",
    "drop",
]
EXPORTED = [
    "site_id",
    "year",
    "lon",
    "lat",
    "block_id",
    "test_area",
    "winter_class",
    "winter_conf",
    "summer_class",
    "summer_conf",
]


class LabelError(ValueError):
    pass


def clean(sheet: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Validate the labeling sheet and return it with tidy types.

    Unlabeled cells become -1 and confidence becomes lower case. Every problem is
    reported at once, with the spreadsheet row number, so it can be fixed in one pass.
    """
    missing = [c for c in REQUIRED if c not in sheet.columns]
    if missing:
        raise LabelError(f"the sheet has no column(s) {missing}")

    df = sheet.reset_index(drop=True).copy()
    problems: list[str] = []

    def report(mask: pd.Series, message: str) -> None:
        for i in df.index[mask.to_numpy()][:20]:
            problems.append(f"row {i + 2}: {message.format(**df.loc[i].to_dict())}")

    def as_text(column: str) -> pd.Series:
        # Spreadsheets come back as numbers or text depending on the cells: 1, 1.0 and "1" are the same.
        return df[column].astype("string").str.strip().str.lower().str.replace(r"\.0$", "", regex=True).fillna("")

    for kind in KINDS:
        cls, conf = f"{kind}_class", f"{kind}_conf"
        text = as_text(cls)
        value = pd.to_numeric(text.replace("", np.nan), errors="coerce")
        allowed = list(CLASSES[kind])
        report((text != "") & ~value.isin(allowed), f"{cls} must be one of {allowed}, got {{{cls}!r}}")
        df[cls] = value.where(value.isin(allowed), NO_LABEL).astype(int)

        df[conf] = as_text(conf)
        labeled = df[cls] != NO_LABEL
        report(labeled & ~df[conf].isin(CONFIDENCE), f"{conf} must be high, medium or low, got {{{conf}!r}}")
        report((text == "") & (df[conf] != ""), f"{conf} is set but {cls} is empty")

    drop = as_text("drop")
    report(~drop.isin(["", "0", "1", "yes", "no"]), "drop must be empty, 0 or 1, got {drop!r}")
    df["drop"] = drop.isin(["1", "yes"])

    df["site_id"] = pd.to_numeric(df["site_id"], errors="coerce")
    report(df["site_id"].isna(), "site_id is missing")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    report(~df["year"].isin(cfg.years.labeled), f"year must be one of {list(cfg.years.labeled)}, got {{year!r}}")
    report(df.duplicated(["site_id", "year"], keep=False), "site {site_id} appears twice for {year}")

    west, south, east, north = cfg.region.study_bbox
    inside = df["lon"].between(west, east) & df["lat"].between(south, north)
    report(~inside, "coordinates ({lon}, {lat}) are outside the study area")

    if problems:
        raise LabelError(f"{len(problems)} problem(s) in the labeling sheet:\n  " + "\n  ".join(problems))
    df["site_id"] = df["site_id"].astype(int)
    df["year"] = df["year"].astype(int)
    df["test_area"] = pd.to_numeric(df["test_area"]).astype(int)
    return df


def usable(df: pd.DataFrame, kind: SeasonKind, *, test: bool = False) -> pd.DataFrame:
    """Rows a model may learn from (or, with ``test=True``, be tested on)."""
    dropped = df["drop"].astype(bool) if "drop" in df else False
    keep = (
        ~dropped & (df[f"{kind}_class"] != NO_LABEL) & df[f"{kind}_conf"].isin(TRUSTED) & (df["test_area"] == int(test))
    )
    return df[keep]


def agreement(first: pd.DataFrame, second: pd.DataFrame, kind: SeasonKind) -> dict:
    """Cohen's kappa between two labelers on the sites both of them labeled."""
    cls = f"{kind}_class"
    both = first.merge(second, on=["site_id", "year"], suffixes=("_a", "_b"))
    both = both[(both[f"{cls}_a"] != NO_LABEL) & (both[f"{cls}_b"] != NO_LABEL)]
    if both.empty:
        raise LabelError(f"no site has a {kind} label from both labelers")
    a, b = both[f"{cls}_a"], both[f"{cls}_b"]
    names = list(CLASSES[kind].values())
    matrix = confusion_matrix(a, b, labels=list(CLASSES[kind]))
    return {
        "n": len(both),
        "kappa": float(cohen_kappa_score(a, b, labels=list(CLASSES[kind]))),
        "matrix": pd.DataFrame(matrix, index=names, columns=names),
    }


def collection(df: pd.DataFrame) -> ee.FeatureCollection:
    """Labeled site-years as Earth Engine points, ready to sample features at."""
    rows = df[~df["drop"].astype(bool)]
    features = []
    for r in rows.itertuples(index=False):
        props = {c: _plain(getattr(r, c)) for c in EXPORTED}
        features.append(ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]), props))
    return ee.FeatureCollection(features)


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value
