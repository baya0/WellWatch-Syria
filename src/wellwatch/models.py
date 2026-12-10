"""The models compared on the same labels and the same folds.

Every candidate is a scikit-learn estimator, including the NDVI rule, so one piece
of validation code treats them all identically. The Random Forest settings mirror
the Earth Engine classifier that draws the final maps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from .config import Config
from .features import EMBEDDING, MODEL_INPUTS, PHENOLOGY
from .seasons import SeasonKind


class NdviRule(ClassifierMixin, BaseEstimator):
    """The baseline any model has to beat.

    Winter: fallow if the winter peak stays below ``crop``; otherwise irrigated if May
    is still above ``irrigated``, else rainfed. Summer: irrigated if July-August NDVI
    is above ``irrigated``. Thresholds are tuned on the training folds, so the rule is
    validated exactly like a model.
    """

    def __init__(self, season: SeasonKind = "winter", step: float = 0.025):
        self.season = season
        self.step = step

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        grid = np.arange(0.10, 0.70 + 1e-9, self.step)
        if self.season == "winter":
            pairs = [(c, i) for c in grid for i in grid if i >= c]
            self.crop_, self.irrigated_ = max(pairs, key=lambda p: self._score(X, y, *p))
        else:
            self.crop_ = None
            self.irrigated_ = max(grid, key=lambda t: self._score(X, y, None, t))
        return self

    def predict(self, X):
        return self._apply(X, self.crop_, self.irrigated_)

    def _apply(self, X, crop, irrigated):
        if self.season == "summer":
            return (np.asarray(X["ndvi_summer"]) >= irrigated).astype(int)
        peak, may = np.asarray(X["ndvi_peak"]), np.asarray(X["ndvi_may"])
        return np.where(peak < crop, 0, np.where(may >= irrigated, 2, 1))

    def _score(self, X, y, crop, irrigated):
        return f1_score(y, self._apply(X, crop, irrigated), average="macro", zero_division=0)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    features: tuple[str, ...]


def random_forest(cfg: Config) -> RandomForestClassifier:
    m = cfg.model
    # Earth Engine's bagFraction samples without replacement; a bootstrap of n rows
    # holds about 63% distinct rows, which is why the config uses 0.63 there.
    return RandomForestClassifier(
        n_estimators=m.n_trees,
        min_samples_leaf=m.min_leaf,
        max_features=m.variables_per_split,
        class_weight="balanced",
        n_jobs=-1,
        random_state=m.seed,
    )


def candidates(season: SeasonKind, cfg: Config, *, embeddings: bool = True) -> list[ModelSpec]:
    rule_inputs = ("ndvi_summer",) if season == "summer" else ("ndvi_peak", "ndvi_may")
    specs = [
        ModelSpec("NDVI rule", NdviRule(season), rule_inputs),
        ModelSpec("Random Forest", random_forest(cfg), MODEL_INPUTS),
    ]
    try:
        from xgboost import XGBClassifier
    except ImportError:
        pass
    else:
        specs.append(
            ModelSpec(
                "XGBoost",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=cfg.model.seed,
                    n_jobs=-1,
                ),
                MODEL_INPUTS,
            )
        )
    if embeddings:
        specs.append(ModelSpec("AlphaEarth + phenology", random_forest(cfg), EMBEDDING + PHENOLOGY))
    return specs
