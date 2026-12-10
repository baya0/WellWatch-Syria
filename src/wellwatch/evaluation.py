"""Honest scores.

Neighbouring fields look alike, so a random train/test split rewards a model for
recognising places rather than irrigation. Here every score comes from spatial
blocks (no ~10 km block is ever on both sides of a split), from a year the model never
saw, or from Tal Tamer, which is kept out of training altogether.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

from .features import RELATIVE, add_relative
from .labels import CLASSES, usable
from .models import ModelSpec
from .seasons import SeasonKind


@dataclass
class Evaluation:
    model: str
    scheme: str
    y_true: np.ndarray
    y_pred: np.ndarray
    proba: np.ndarray | None
    classes: tuple[int, ...]

    @property
    def macro_f1(self) -> float:
        return float(f1_score(self.y_true, self.y_pred, labels=list(self.classes), average="macro", zero_division=0))

    def binary_f1(self, positive: int) -> float:
        """F1 of one class against all the others, e.g. irrigated against the rest."""
        return float(f1_score(self.y_true == positive, self.y_pred == positive, zero_division=0))

    def per_class(self, names: dict[int, str] | None = None) -> pd.DataFrame:
        p, r, f, n = precision_recall_fscore_support(
            self.y_true, self.y_pred, labels=list(self.classes), zero_division=0
        )
        index = [names.get(c, c) if names else c for c in self.classes]
        return pd.DataFrame({"precision": p, "recall": r, "f1": f, "n": n}, index=index).round(3)


def with_inputs(table: pd.DataFrame, inputs) -> pd.DataFrame:
    """Add the year-relative columns when ``inputs`` need them and the table lacks them."""
    if set(inputs) & set(RELATIVE) and not set(RELATIVE) <= set(table.columns):
        return add_relative(table)
    return table


def training_data(table: pd.DataFrame, season: SeasonKind, spec: ModelSpec, *, test: bool = False):
    """Rows usable for ``season`` that have every input ``spec`` needs."""
    table = with_inputs(table, spec.features)
    rows = usable(table, season, test=test).dropna(subset=list(spec.features))
    return rows[list(spec.features)], rows[f"{season}_class"].to_numpy(), rows


def spatial_cv(spec: ModelSpec, table: pd.DataFrame, season: SeasonKind, n_splits: int = 5) -> Evaluation:
    X, y, rows = training_data(table, season, spec)
    folds = GroupKFold(n_splits=n_splits)
    groups = rows["block_id"].to_numpy()
    pred = cross_val_predict(clone(spec.estimator), X, y, groups=groups, cv=folds)
    proba = None
    if hasattr(spec.estimator, "predict_proba"):
        proba = cross_val_predict(clone(spec.estimator), X, y, groups=groups, cv=folds, method="predict_proba")
    return Evaluation(spec.name, "spatial blocks", y, pred, proba, tuple(CLASSES[season]))


def random_cv(spec: ModelSpec, table: pd.DataFrame, season: SeasonKind, n_splits: int = 5) -> Evaluation:
    """The leaky score, only to show how much a random split flatters a model."""
    X, y, _ = training_data(table, season, spec)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    pred = cross_val_predict(clone(spec.estimator), X, y, cv=folds)
    return Evaluation(spec.name, "random split", y, pred, None, tuple(CLASSES[season]))


def held_out_years(spec: ModelSpec, table: pd.DataFrame, season: SeasonKind) -> pd.DataFrame:
    """Train on all labeled years but one, test on that one, for each year in turn."""
    X, y, rows = training_data(table, season, spec)
    years = rows["year"].to_numpy()
    out = []
    for year in np.unique(years):
        train, test = years != year, years == year
        if len(np.unique(y[train])) < 2:
            continue
        model = clone(spec.estimator).fit(X[train], y[train])
        score = f1_score(
            y[test], model.predict(X[test]), labels=list(CLASSES[season]), average="macro", zero_division=0
        )
        out.append(
            {"model": spec.name, "held_out_year": int(year), "macro_f1": round(float(score), 3), "n": int(test.sum())}
        )
    return pd.DataFrame(out)


def final_test(spec: ModelSpec, table: pd.DataFrame, season: SeasonKind) -> Evaluation:
    """Fit on every training row, score once on the Tal Tamer test sites."""
    X, y, _ = training_data(table, season, spec)
    X_test, y_test, _ = training_data(table, season, spec, test=True)
    model = clone(spec.estimator).fit(X, y)
    return Evaluation(spec.name, "Tal Tamer test", y_test, model.predict(X_test), None, tuple(CLASSES[season]))


def compare(specs: list[ModelSpec], table: pd.DataFrame, season: SeasonKind, n_splits: int = 5) -> pd.DataFrame:
    """Score every spec on the same rows: those that have the inputs of all of them."""
    needed = sorted({f for s in specs for f in s.features})
    common = with_inputs(table, needed).dropna(subset=needed)
    rows = []
    for spec in specs:
        cv = spatial_cv(spec, common, season, n_splits)
        years = held_out_years(spec, common, season)
        rows.append(
            {
                "model": spec.name,
                "features": len(spec.features),
                "spatial_cv_macro_f1": round(cv.macro_f1, 3),
                "worst_held_out_year": years.macro_f1.min() if len(years) else np.nan,
                "rows": len(cv.y_true),
            }
        )
    return pd.DataFrame(rows).sort_values("spatial_cv_macro_f1", ascending=False, ignore_index=True)


# Checks a reviewer will ask for ---------------------------------------------------


def block_sensitivity(
    spec: ModelSpec, table: pd.DataFrame, season: SeasonKind, ref_lat: float, sizes=(5, 10, 20), n_splits: int = 5
) -> pd.DataFrame:
    """The spatial-block score with blocks of several sizes. A sound result does not hinge on one."""
    from .sites import block_id

    rows = []
    for km in sizes:
        blocks = [block_id(x, y, km, ref_lat) for x, y in zip(table["lon"], table["lat"], strict=True)]
        result = spatial_cv(spec, table.assign(block_id=blocks), season, n_splits)
        rows.append({"block_km": km, "blocks": len(set(blocks)), "macro_f1": round(result.macro_f1, 3)})
    return pd.DataFrame(rows)


def calibration(result: Evaluation, bins: int = 10) -> pd.DataFrame:
    """Does the forest's confidence mean what it says?

    Confidence is the top class's share of tree votes, the number the maps show. Of the
    places shown at 80%, about 80% should be right. ``attrs["ece"]`` is the expected
    calibration error: the gap between confidence and accuracy, averaged over the bins
    and weighted by how many places fall in each.
    """
    if result.proba is None:
        raise ValueError(f"{result.model} gives no probabilities")
    order = np.unique(result.y_true)  # cross_val_predict orders probability columns this way
    confidence = result.proba.max(axis=1)
    correct = order[result.proba.argmax(axis=1)] == result.y_true
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        inside = which == b
        if inside.any():
            rows.append(
                {
                    "from": edges[b],
                    "to": edges[b + 1],
                    "n": int(inside.sum()),
                    "confidence": float(confidence[inside].mean()),
                    "accuracy": float(correct[inside].mean()),
                }
            )
    table = pd.DataFrame(rows)
    table["gap"] = table["accuracy"] - table["confidence"]
    ece = float((table["n"] * table["gap"].abs()).sum() / table["n"].sum())
    table = table.round(3)
    table.attrs["ece"] = round(ece, 3)
    return table


def ablation(
    spec: ModelSpec, table: pd.DataFrame, season: SeasonKind, drop=("rain_anom",), n_splits: int = 5
) -> pd.DataFrame:
    """The same model without some inputs, scored on the same rows and blocks.

    ``rain_anom`` is one number per year and place. If dropping it barely moves the
    score, the model reads the fields rather than recognising the year.
    """
    kept = tuple(f for f in spec.features if f not in drop)
    if len(kept) == len(spec.features):
        raise ValueError(f"{spec.name} does not use any of {list(drop)}")
    reduced = ModelSpec(f"{spec.name} without {', '.join(drop)}", spec.estimator, kept)
    rows = with_inputs(table, spec.features).dropna(subset=list(spec.features))
    results = [spatial_cv(s, rows, season, n_splits) for s in (spec, reduced)]
    return pd.DataFrame(
        [
            {"model": s.name, "features": len(s.features), "macro_f1": round(r.macro_f1, 3)}
            for s, r in zip((spec, reduced), results, strict=True)
        ]
    )


def macro_f1_from_confusion(matrix) -> float:
    """Macro-F1 from a confusion matrix (rows = truth), as Earth Engine returns it."""
    m = np.asarray(matrix, dtype=float)
    tp = np.diag(m)
    predicted, actual = m.sum(axis=0), m.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    present = actual > 0
    return float(f1[present].mean())
