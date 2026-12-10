"""Step 2: relative-NDVI set with/without rain_anom, XGBoost on it, then spatial-fold tuning."""

import warnings

warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
import importlib.util, sys

spec = importlib.util.spec_from_file_location("e1", "reports/experiments/exp_winter.py")
src = open("reports/experiments/exp_winter.py").read().split("NO_RAIN =")[0]  # reuse setup + score()
exec(src)
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

C = SENTINEL + REL
F = tuple(f for f in C if f != "rain_anom")
xgb = XGBClassifier(
    n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
)
rows = [
    score("C RF all + relative", C),
    score("F RF relative, no rain_anom", F),
    score("C XGBoost all + relative", C, xgb),
]

# tuning: scored by macro-F1 on the same 10 km spatial folds
search = RandomizedSearchCV(
    RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=42),
    {"n_estimators": [200, 300, 500], "min_samples_leaf": [1, 2, 4, 8], "max_features": [4, 6, 10, 0.3]},
    n_iter=20,
    scoring="f1_macro",
    cv=GroupKFold(5),
    random_state=0,
    n_jobs=1,
)
search.fit(u[list(C)], y, groups=u.block_id)
print("best", search.best_params_, round(search.best_score_, 3))
cvres = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]].sort_values(
    "mean_test_score", ascending=False
)
cvres.to_csv("reports/experiments/winter_tuning.csv", index=False)
print(cvres.head(6).to_string(index=False))
bp = search.best_params_
tuned = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=42, **bp)
rows.append(score(f"C RF tuned {bp}", C, tuned))
res = pd.DataFrame(rows).round(3)
pd.set_option("display.width", 250)
print(res.to_string(index=False))
res.to_csv("reports/experiments/winter_models_relative.csv", index=False)
