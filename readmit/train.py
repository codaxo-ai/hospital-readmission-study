"""Patient-level split, a logistic-regression baseline and gradient boosted trees."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import jsonio
from .paths import Layout, require
from .prepare import NUMERIC, TARGET, categorical_columns, feature_columns, read_encounters

SEED = 42
TEST_SIZE = 0.2  # share of patients held out for the test set
VALIDATION_SIZE = 0.2  # share of training patients used to choose hyper-parameters

LR_GRID = [{"C": c} for c in (0.01, 0.1, 1.0)]
HGB_GRID = [
    {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": min_leaf}
    for lr in (0.05, 0.1)
    for leaves in (15, 31)
    for min_leaf in (20, 100)
]
HGB_FIXED = {"max_iter": 300, "early_stopping": False}


def patient_split(table: pd.DataFrame, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Row positions for (train, test); every patient lands on one side only."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(table, groups=table["patient_nbr"]))
    return np.sort(train_idx), np.sort(test_idx)


class TestRowsError(RuntimeError):
    """Test rows reached the training rows."""


def training_rows(table: pd.DataFrame, test_idx: np.ndarray) -> pd.DataFrame:
    """The training patients only, with a guard: no test encounter, no test patient."""
    mask = np.ones(len(table), dtype=bool)
    mask[test_idx] = False
    train = table[mask].reset_index(drop=True)
    test = table.iloc[test_idx]
    if set(train["encounter_id"]) & set(test["encounter_id"]):
        raise TestRowsError("a test encounter is in the training rows")
    if set(train["patient_nbr"]) & set(test["patient_nbr"]):
        raise TestRowsError("a test patient is in the training rows")
    return train


def row_split_leak(table: pd.DataFrame, test_size: float, seed: int) -> dict:
    """What a plain row-level split would do: share of test rows whose patient is also in train."""
    splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(table))
    train_patients = set(table["patient_nbr"].iloc[train_idx])
    test_patients = table["patient_nbr"].iloc[test_idx]
    shared = test_patients.isin(train_patients)
    return {
        "test_encounters": int(len(test_idx)),
        "test_encounters_patient_in_train": int(shared.sum()),
        "share": float(shared.mean()),
    }


def make_lr(table: pd.DataFrame, params: dict) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns(table)),
            ("num", StandardScaler(), NUMERIC),
        ]
    )
    model = LogisticRegression(max_iter=5000, random_state=SEED, **params)
    return Pipeline([("prep", prep), ("model", model)])


def make_hgb(table: pd.DataFrame, params: dict, numeric: list[str] | None = None,
             monotonic: dict[str, int] | None = None) -> Pipeline:
    """Categorical columns first, then numeric ones. ``monotonic`` maps a numeric
    column to +1 (score may only rise with it) or -1; other columns are free."""
    cats = categorical_columns(table)
    numeric = NUMERIC if numeric is None else numeric
    prep = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
                cats,
            ),
            ("num", "passthrough", numeric),
        ]
    )
    extra = {}
    if monotonic:
        extra["monotonic_cst"] = [0] * len(cats) + [monotonic.get(c, 0) for c in numeric]
    model = HistGradientBoostingClassifier(
        categorical_features=list(range(len(cats))),
        random_state=SEED,
        **HGB_FIXED,
        **params,
        **extra,
    )
    return Pipeline([("prep", prep), ("model", model)])


def choose(make, grid, table, fit_idx, val_idx) -> tuple[dict, list[dict]]:
    """Fit each setting on fit_idx, score ROC AUC on val_idx; keep the best (first on ties)."""
    features = feature_columns(table)
    X, y = table[features], table[TARGET]
    scores = []
    for params in grid:
        model = make(table, params).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        auc = roc_auc_score(y.iloc[val_idx], model.predict_proba(X.iloc[val_idx])[:, 1])
        scores.append({"params": params, "val_roc_auc": float(auc)})
    best = max(range(len(scores)), key=lambda i: (round(scores[i]["val_roc_auc"], 6), -i))
    return grid[best], scores


def side(table: pd.DataFrame, idx: np.ndarray) -> dict:
    part = table.iloc[idx]
    return {
        "encounters": int(len(part)),
        "patients": int(part["patient_nbr"].nunique()),
        "positives": int(part[TARGET].sum()),
        "base_rate": float(part[TARGET].mean()),
    }


def run(paths: Layout, lr_grid=None, hgb_grid=None, save_weights: bool = False) -> dict:
    table = pd.read_pickle(require(paths.work / "model_table.pkl", "prepare"))
    lr_grid = LR_GRID if lr_grid is None else lr_grid
    hgb_grid = HGB_GRID if hgb_grid is None else hgb_grid

    train_idx, test_idx = patient_split(table, TEST_SIZE, SEED)
    train_part = training_rows(table, test_idx)
    fit_rel, val_rel = patient_split(train_part, VALIDATION_SIZE, SEED + 1)

    lr_params, lr_scores = choose(make_lr, lr_grid, train_part, fit_rel, val_rel)
    hgb_params, hgb_scores = choose(make_hgb, hgb_grid, train_part, fit_rel, val_rel)

    features = feature_columns(table)
    X_train, y_train = train_part[features], train_part[TARGET]
    models = {
        "logistic_regression": make_lr(table, lr_params).fit(X_train, y_train),
        "gradient_boosting": make_hgb(table, hgb_params).fit(X_train, y_train),
    }

    overlap = set(table["patient_nbr"].iloc[train_idx]) & set(table["patient_nbr"].iloc[test_idx])
    report = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "validation_size": VALIDATION_SIZE,
        "split": {
            "train": side(table, train_idx),
            "test": side(table, test_idx),
            "validation_fit": side(train_part, fit_rel),
            "validation_holdout": side(train_part, val_rel),
            "patients_on_both_sides": len(overlap),
        },
        "row_split_leak": row_split_leak(table, TEST_SIZE, SEED),
        "chosen": {"logistic_regression": lr_params, "gradient_boosting": {**HGB_FIXED, **hgb_params}},
        "validation": {"logistic_regression": lr_scores, "gradient_boosting": hgb_scores},
    }

    paths.work.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, paths.work / "models.joblib")
    if save_weights:
        models_dir = paths.raw.parent / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        for name, model in models.items():
            joblib.dump(model, models_dir / f"{name}.joblib")
        print(f"saved weights for {', '.join(sorted(models))} to {models_dir}")
    np.save(paths.work / "test_idx.npy", test_idx)
    jsonio.write(paths.work / "train.json", report)
    # `iterate` reads these two files and nothing else with rows in it: training patients only.
    train_part.to_pickle(paths.work / "train_rows.pkl")
    outcome = read_encounters(require(paths.raw / "diabetic_data.csv", "fetch"))[["encounter_id", "readmitted"]]
    outcome = outcome[outcome["encounter_id"].isin(set(train_part["encounter_id"]))]
    outcome.reset_index(drop=True).to_pickle(paths.work / "train_readmitted.pkl")

    s = report["split"]
    print(f"{'set':<20}{'encounters':>11}{'patients':>10}{'positives':>11}{'base rate':>11}")
    for name in ("train", "validation_fit", "validation_holdout", "test"):
        p = s[name]
        print(f"{name:<20}{p['encounters']:>11}{p['patients']:>10}{p['positives']:>11}{p['base_rate']:>11.4f}")
    print(f"patients on both sides of train/test: {s['patients_on_both_sides']}")
    leak = report["row_split_leak"]
    print(f"a row-level split would put {leak['share']:.1%} of test encounters "
          f"with a patient also in training")
    for name, scores in (("logistic_regression", lr_scores), ("gradient_boosting", hgb_scores)):
        print(f"validation ROC AUC, {name} (sorted by setting):")
        for row in sorted(scores, key=lambda r: sorted(r["params"].items())):
            settings = ", ".join(f"{k}={v}" for k, v in sorted(row["params"].items()))
            print(f"  {settings:<62}{row['val_roc_auc']:.4f}")
        print(f"  chosen: {', '.join(f'{k}={v}' for k, v in sorted(report['chosen'][name].items()))}")
    return report
