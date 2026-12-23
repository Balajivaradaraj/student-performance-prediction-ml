"""Train both modes, choose by training-set CV MAE, then evaluate on untouched holdout."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from schema import MODES, fields_for

ROOT = Path(__file__).resolve().parent
SEED = 42


def make_pipeline(mode, model):
    fields = fields_for(mode)
    nums = [k for k, v in fields.items() if v["type"] == "int"]
    cats = [k for k, v in fields.items() if v["type"] == "category"]
    pre = ColumnTransformer([
        ("numeric", StandardScaler(), nums),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
    ])
    return Pipeline([("preprocess", pre), ("regressor", model)])


def evaluate(y, pred):
    return {
        "mae": round(float(mean_absolute_error(y, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 3),
        "r2": round(float(r2_score(y, pred)), 3),
        "within_2": round(float(np.mean(np.abs(np.asarray(y) - pred) <= 2) * 100), 1),
    }


def train():
    df = pd.read_csv(ROOT / "data/student-mat.csv", sep=";")
    required = set(fields_for("grades")) | {"G3"}
    if not required.issubset(df.columns) or df[list(required)].isna().any().any():
        raise ValueError("Dataset is missing required columns or contains missing values.")
    train_idx, test_idx = train_test_split(df.index, test_size=0.20, random_state=SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    metrics = {"dataset": {"name": "UCI Student Performance — Mathematics", "records": len(df),
                           "train": len(train_idx), "test": len(test_idx),
                           "source": "https://doi.org/10.24432/C5TG7T",
                           "grade_distribution": [{"grade": i, "count": int((df.G3 == i).sum())} for i in range(21)]},
               "seed": SEED, "cv_folds": 5, "sklearn_version": sklearn.__version__, "modes": {}}
    for mode in MODES:
        columns = list(fields_for(mode))
        X_train, X_test = df.loc[train_idx, columns], df.loc[test_idx, columns]
        y_train, y_test = df.loc[train_idx, "G3"], df.loc[test_idx, "G3"]
        candidates = {
            "Ridge regression": Ridge(alpha=5),
            "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=SEED, n_jobs=1),
            "Gradient boosting": GradientBoostingRegressor(n_estimators=100, max_depth=2, random_state=SEED, loss="huber"),
        }
        comparison, pipelines = [], {}
        for name, model in candidates.items():
            p = make_pipeline(mode, model)
            scores = -cross_val_score(p, X_train, y_train, scoring="neg_mean_absolute_error", cv=cv)
            comparison.append({"model": name, "cv_mae": round(float(scores.mean()), 3),
                               "cv_std": round(float(scores.std()), 3)})
            pipelines[name] = p
        comparison.sort(key=lambda x: x["cv_mae"])
        chosen = comparison[0]["model"]
        pipeline = pipelines[chosen].fit(X_train, y_train)
        preds = np.clip(pipeline.predict(X_test), 0, 20)
        baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
        base_pred = baseline.predict(X_test)
        metrics["modes"][mode] = {"model": chosen, "comparison": comparison,
                                  "test": evaluate(y_test, preds), "baseline": evaluate(y_test, base_pred),
                                  "scatter": [{"actual": int(a), "predicted": round(float(p), 2)} for a,p in zip(y_test, preds)]}
        joblib.dump(pipeline, out / f"{mode}.joblib", compress=3)
        print(mode, chosen, metrics["modes"][mode]["test"], "baseline", metrics["modes"][mode]["baseline"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    train()
