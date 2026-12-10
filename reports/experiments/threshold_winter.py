"""Would a lower probability cut-off for 'irrigated' recover missed fields? Nested spatial CV:
the cut-off is chosen on inner folds only, then scored on the untouched outer fold."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from wellwatch import evaluation, models
from wellwatch.config import load_config
from wellwatch.features import add_relative

cfg = load_config("configs/hasakeh.yaml")
t = add_relative(pd.read_csv("data/training_table.csv"))
forest = next(s for s in models.candidates("winter", cfg, embeddings=False) if s.name == "Random Forest")
X, y, rows = evaluation.training_data(t, "winter", forest)
g = rows["block_id"].to_numpy()
GRID = np.round(np.arange(0.15, 0.51, 0.05), 2)


def decide(p, cut):
    pred = p.argmax(1)
    pred[(p[:, 2] >= cut)] = 2
    return pred


argmax_pred, tuned_pred, cuts = np.empty_like(y), np.empty_like(y), []
for fit, held in GroupKFold(5).split(X, y, g):
    inner = cross_val_predict(
        clone(forest.estimator), X.iloc[fit], y[fit], groups=g[fit], cv=GroupKFold(4), method="predict_proba"
    )
    best = max(GRID, key=lambda c: f1_score(y[fit], decide(inner, c), average="macro"))
    cuts.append(float(best))
    m = clone(forest.estimator).fit(X.iloc[fit], y[fit])
    p = m.predict_proba(X.iloc[held])
    argmax_pred[held], tuned_pred[held] = p.argmax(1), decide(p, best)
out = pd.DataFrame(
    [
        {
            "rule": name,
            "macro_f1": f1_score(y, pr, average="macro"),
            "irr_precision": precision_score(y == 2, pr == 2),
            "irr_recall": recall_score(y == 2, pr == 2),
            "irr_f1": f1_score(y == 2, pr == 2),
        }
        for name, pr in (("argmax (current)", argmax_pred), ("cut-off chosen in inner folds", tuned_pred))
    ]
).round(3)
print("cut-offs chosen per outer fold:", cuts)
print(out.to_string(index=False))
out.to_csv("reports/experiments/winter_irrigated_cutoff.csv", index=False)
