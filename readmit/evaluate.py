"""Test-set evaluation: metrics, calibration, permutation importance, subgroups, costs."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import jsonio, threshold
from .paths import Layout, require
from .prepare import TARGET, feature_columns
from .train import SEED

MODELS = ("logistic_regression", "gradient_boosting")
N_BINS = 10
N_REPEATS = 5


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> list[dict]:
    """Equal-count bins by predicted probability, lowest first."""
    order = np.argsort(p, kind="mergesort")
    rows = []
    for i, chunk in enumerate(np.array_split(order, n_bins), start=1):
        rows.append(
            {
                "bin": i,
                "n": int(len(chunk)),
                "mean_predicted": float(p[chunk].mean()),
                "observed_rate": float(y[chunk].mean()),
            }
        )
    return rows


def safe_auc(y: np.ndarray, p: np.ndarray):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def subgroup_table(frame: pd.DataFrame, column: str) -> list[dict]:
    """ROC AUC, observed rate and mean prediction per group, sorted by group label."""
    rows = []
    for group, part in frame.groupby(column, sort=True):
        y = part["y"].to_numpy()
        rows.append(
            {
                "group": str(group),
                "n": int(len(part)),
                "positives": int(y.sum()),
                "positive_rate": float(y.mean()),
                "mean_predicted_gradient_boosting": float(part["p_gradient_boosting"].mean()),
                "roc_auc_gradient_boosting": safe_auc(y, part["p_gradient_boosting"].to_numpy()),
                "roc_auc_logistic_regression": safe_auc(y, part["p_logistic_regression"].to_numpy()),
            }
        )
    return sorted(rows, key=lambda r: r["group"])


def importance_table(model, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    result = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=N_REPEATS, random_state=SEED
    )
    rows = [
        {"feature": name, "mean": float(m), "std": float(s)}
        for name, m, s in zip(X.columns, result.importances_mean, result.importances_std)
    ]
    return sorted(rows, key=lambda r: (-round(r["mean"], 9), r["feature"]))


def run(paths: Layout) -> dict:
    table = pd.read_pickle(require(paths.work / "model_table.pkl", "prepare"))
    models = joblib.load(require(paths.work / "models.joblib", "train"))
    test_idx = np.load(require(paths.work / "test_idx.npy", "train"))
    prepared = jsonio.read(paths.work / "prepare.json")
    trained = jsonio.read(paths.work / "train.json")

    test = table.iloc[test_idx].reset_index(drop=True)
    X, y = test[feature_columns(table)], test[TARGET]
    y_arr = y.to_numpy()

    preds = pd.DataFrame(
        {"encounter_id": test["encounter_id"], "gender": test["gender"],
         "age_band": test["age_band"], "y": y_arr}
    )
    metrics, calibration = {}, {}
    for name in MODELS:
        p = models[name].predict_proba(X)[:, 1]
        preds[f"p_{name}"] = p
        metrics[name] = scores(y_arr, p)
        calibration[name] = calibration_table(y_arr, p)

    base_rate = float(y_arr.mean())
    importance = importance_table(models["gradient_boosting"], X, y)
    subgroups = {
        "sex": subgroup_table(preds, "gender"),
        "age_band": subgroup_table(preds, "age_band"),
    }
    costs = threshold.best_rows(y_arr, preds["p_gradient_boosting"].to_numpy())

    result = {
        "data": prepared,
        "training": trained,
        "test": {
            "encounters": int(len(y_arr)),
            "positives": int(y_arr.sum()),
            "base_rate": base_rate,
            "brier_base_rate_only": base_rate * (1 - base_rate),
            "metrics": metrics,
            "calibration": calibration,
            "permutation_importance_gradient_boosting": importance,
            "subgroups": subgroups,
            "threshold_costs_gradient_boosting": {
                "assumption": "a call costs 1 unit; a missed readmission costs `ratio` units; "
                              "a flagged patient costs only the call; illustrative only",
                "rows": costs,
            },
        },
    }
    paths.results.mkdir(parents=True, exist_ok=True)
    jsonio.write(paths.results / "metrics.json", result)
    preds.to_pickle(paths.work / "predictions.pkl")

    print(f"test set: {len(y_arr)} encounters, {int(y_arr.sum())} readmitted within 30 days, "
          f"base rate {base_rate:.4f}")
    print(f"{'model':<22}{'ROC AUC':>9}{'PR AUC':>9}{'Brier':>9}")
    for name in sorted(MODELS):
        m = metrics[name]
        print(f"{name:<22}{m['roc_auc']:>9.4f}{m['average_precision']:>9.4f}{m['brier']:>9.4f}")
    print(f"{'base rate only':<22}{0.5:>9.4f}{base_rate:>9.4f}{base_rate * (1 - base_rate):>9.4f}")
    print("calibration, gradient boosting (10 equal-count bins, lowest first):")
    print(f"{'bin':>4}{'n':>7}{'predicted':>11}{'observed':>10}")
    for row in calibration["gradient_boosting"]:
        print(f"{row['bin']:>4}{row['n']:>7}{row['mean_predicted']:>11.4f}{row['observed_rate']:>10.4f}")
    print("permutation importance on the test set, gradient boosting (drop in ROC AUC), top 10:")
    for row in importance[:10]:
        print(f"  {row['feature']:<26}{row['mean']:>8.4f} ± {row['std']:.4f}")
    for key, rows in sorted(subgroups.items()):
        print(f"subgroups by {key} (sorted by group):")
        print(f"  {'group':<18}{'n':>7}{'rate':>8}{'mean p':>8}{'AUC gb':>8}{'AUC lr':>8}")
        for r in rows:
            gb = "n/a" if r["roc_auc_gradient_boosting"] is None else f"{r['roc_auc_gradient_boosting']:.4f}"
            lr = "n/a" if r["roc_auc_logistic_regression"] is None else f"{r['roc_auc_logistic_regression']:.4f}"
            print(f"  {r['group']:<18}{r['n']:>7}{r['positive_rate']:>8.4f}"
                  f"{r['mean_predicted_gradient_boosting']:>8.4f}{gb:>8}{lr:>8}")
    print("illustrative costs (assumed: call = 1 unit, missed readmission = ratio units), "
          "per 1,000 test patients:")
    print(f"{'ratio':>6}{'threshold':>10}{'flagged':>9}{'recall':>8}{'cost':>8}{'nobody':>8}{'everyone':>9}")
    for r in costs:
        print(f"{r['ratio']:>6}{r['best_threshold']:>10.2f}{r['flagged_share']:>9.1%}{r['recall']:>8.1%}"
              f"{r['cost_per_1000']:>8.0f}{r['cost_per_1000_call_nobody']:>8.0f}"
              f"{r['cost_per_1000_call_everyone']:>9.0f}")
    return result
