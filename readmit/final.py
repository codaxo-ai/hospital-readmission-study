"""The test set: build the final model, score it, bootstrap over patients.

Nothing is decided here. Which model is final is read from results/iterations.json,
which `iterate` writes from the training patients only. Every run scores that
same final model again.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import jsonio
from .iterate import compose, variants
from .paths import Layout, MissingInputError, require
from .prepare import TARGET, categorical_columns, feature_columns
from .train import SEED

N_BOOTSTRAP = 1000


def final_variant(decisions: dict, params: dict) -> dict:
    """What the decisions ask for: the baseline, the one kept change, or all kept changes."""
    by_name = {v["name"]: v for v in variants(params)}
    kept = [by_name[v["name"]] for v in decisions["variants"] if v.get("kept")]
    if len(kept) > 1:
        return compose(kept, params)
    return kept[0] if kept else by_name["baseline"]


def bootstrap(test: pd.DataFrame, y: np.ndarray, preds: dict[str, np.ndarray],
              n: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Resample test patients with replacement (all their encounters go together);
    returns ROC AUC and PR AUC per resample for each named prediction."""
    codes, patients = pd.factorize(test["patient_nbr"], sort=True)
    rng = np.random.default_rng(seed)
    draws = {name: {"roc_auc": [], "average_precision": []} for name in sorted(preds)}
    for _ in range(n):
        picked = rng.integers(0, len(patients), size=len(patients))
        weight = np.bincount(picked, minlength=len(patients))[codes].astype(float)
        keep = weight > 0
        for name in sorted(preds):
            p = preds[name][keep]
            draws[name]["roc_auc"].append(roc_auc_score(y[keep], p, sample_weight=weight[keep]))
            draws[name]["average_precision"].append(
                average_precision_score(y[keep], p, sample_weight=weight[keep]))
    return {name: {k: np.array(v) for k, v in d.items()} for name, d in draws.items()}


def interval(values: np.ndarray) -> dict:
    return {"low": float(np.quantile(values, 0.025)), "high": float(np.quantile(values, 0.975)),
            "share_above_zero": float((values > 0).mean())}


def test_scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {"roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p))}


def run(paths: Layout) -> dict:
    decisions = jsonio.read(require(paths.results / "iterations.json", "iterate"))
    metrics = jsonio.read(require(paths.results / "metrics.json", "evaluate"))
    if "iterations" not in metrics:
        raise MissingInputError("metrics.json has no iterations: run `python -m readmit iterate` first")
    table = pd.read_pickle(require(paths.work / "model_table.pkl", "prepare"))
    test_idx = np.load(require(paths.work / "test_idx.npy", "train"))
    models = joblib.load(require(paths.work / "models.joblib", "train"))
    train = pd.read_pickle(require(paths.work / "train_rows.pkl", "train"))
    chosen = jsonio.read(require(paths.work / "train.json", "train"))["chosen"]["gradient_boosting"]
    params = {k: chosen[k] for k in ("learning_rate", "max_leaf_nodes", "min_samples_leaf")}

    variant = final_variant(decisions, params)
    changed = variant["name"] != "baseline"
    test = table.iloc[test_idx].reset_index(drop=True)
    y_test = test[TARGET].to_numpy()
    before = models["gradient_boosting"].predict_proba(test[feature_columns(table)])[:, 1]
    after = before
    if changed:
        data_train = variant["transform"](train)
        data_test = variant["transform"](test)
        features = categorical_columns(data_train) + variant["numeric"]
        model = variant["make"](data_train, variant["numeric"])
        model.fit(data_train[features], data_train[TARGET])
        after = model.predict_proba(data_test[features])[:, 1]
    lr = models["logistic_regression"].predict_proba(test[feature_columns(table)])[:, 1]
    preds = {"before": before, "logistic_regression": lr}
    if changed:
        preds["after"] = after
    draws = bootstrap(test, y_test, preds)
    final_draws = draws["after" if changed else "before"]
    intervals = {
        "final_model": {k: interval(v) for k, v in final_draws.items()},
        "final_minus_logistic_regression": {
            k: interval(final_draws[k] - draws["logistic_regression"][k]) for k in final_draws},
        "gain_after_minus_before": (
            {k: interval(draws["after"][k] - draws["before"][k]) for k in final_draws} if changed else None),
    }
    final = {
        "model": variant["name"],
        "changed": changed,
        "test_before": test_scores(y_test, before),
        "test_after": test_scores(y_test, after),
        "test_logistic_regression": test_scores(y_test, lr),
        "bootstrap": {"resamples": N_BOOTSTRAP, "seed": SEED, "unit": "patient", "interval_95": intervals},
    }
    final["test_gain"] = {k: final["test_after"][k] - final["test_before"][k] for k in final["test_before"]}
    metrics["iterations"]["final"] = final
    jsonio.write(paths.results / "metrics.json", metrics)

    print(f"final model: {final['model']}" + ("" if changed else " (no change beat the fold noise; original model kept)"))
    print(f"test set, reporting only; {N_BOOTSTRAP} patient resamples, 95 % intervals:")
    for key, label in (("roc_auc", "ROC AUC"), ("average_precision", "PR AUC")):
        f, d = intervals["final_model"][key], intervals["final_minus_logistic_regression"][key]
        line = (f"  {label:<8} before {final['test_before'][key]:.4f}  after {final['test_after'][key]:.4f}"
                f"  final [{f['low']:.4f}, {f['high']:.4f}]"
                f"  final - logistic {final['test_after'][key] - final['test_logistic_regression'][key]:+.4f}"
                f" [{d['low']:+.4f}, {d['high']:+.4f}]")
        if intervals["gain_after_minus_before"]:
            g = intervals["gain_after_minus_before"][key]
            line += f"  gain [{g['low']:+.4f}, {g['high']:+.4f}]"
        print(line)
    return metrics
