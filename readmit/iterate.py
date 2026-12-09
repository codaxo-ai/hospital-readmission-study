"""Error analysis and model iterations on out-of-fold predictions (training patients only).

Rule: everything here is judged on out-of-fold predictions over the training
patients. This module never loads or scores a test row: it reads the training
files that `train` writes, puts its decisions in results/iterations.json and
stops. `final` scores the test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from . import jsonio
from .paths import Layout, require
from .prepare import NUMERIC, TARGET, categorical_columns, read_mapping
from .train import SEED, make_hgb

N_FOLDS = 5
SMALL_GROUP = 200  # groups with fewer rows are flagged, not trusted
# The page's cost table: a missed readmission assumed to cost 10 calls -> threshold 0.09.
RECALL_THRESHOLD = 0.09
MISS_QUANTILE = 0.20  # confident misses: readmitted, score in the lowest 20 %
ALARM_QUANTILE = 0.95  # confident false alarms: not readmitted, score in the top 5 %

DISCHARGE_GROUPS = {
    "home": ("1",),
    "home with care": ("6", "8"),
    "nursing or care facility": ("3", "4", "24"),
    "other hospital or inpatient care": ("2", "5", "9", "10", "15", "22", "23", "27", "28", "29", "30"),
    "left against medical advice": ("7",),
    "outpatient referral": ("12", "16", "17"),
    "not recorded": ("18", "25", "26"),
}
_DISCHARGE_GROUP_OF = {code: name for name, codes in DISCHARGE_GROUPS.items() for code in codes}


def patient_folds(train: pd.DataFrame, n_splits: int = N_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return [(np.sort(a), np.sort(b)) for a, b in splitter.split(train, groups=train["patient_nbr"])]


def oof_predict(train: pd.DataFrame, make_model, features: list[str], folds) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold scores for every training row, and the ROC AUC / PR AUC of each fold."""
    X, y = train[features], train[TARGET].to_numpy()
    oof = np.full(len(train), np.nan)
    per_fold = []
    for k, (fit_idx, val_idx) in enumerate(folds, start=1):
        model = make_model().fit(X.iloc[fit_idx], y[fit_idx])
        p = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = p
        per_fold.append(
            {
                "fold": k,
                "n": int(len(val_idx)),
                "roc_auc": float(roc_auc_score(y[val_idx], p)),
                "average_precision": float(average_precision_score(y[val_idx], p)),
            }
        )
    if np.isnan(oof).any():
        raise ValueError("some training rows got no out-of-fold score")
    return oof, per_fold


def patients_in_two_folds(train: pd.DataFrame, folds) -> int:
    """How many patients appear in the validation part of more than one fold (must be 0)."""
    seen = pd.concat([train["patient_nbr"].iloc[v].drop_duplicates() for _, v in folds])
    return int(seen.duplicated().sum())


def summarize_folds(per_fold: list[dict]) -> dict:
    out = {}
    for key in ("roc_auc", "average_precision"):
        values = np.array([f[key] for f in per_fold])
        out[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    return out


# --- slices -----------------------------------------------------------------

def bucket_inpatient(n: int) -> str:
    return {0: "0", 1: "1", 2: "2"}.get(int(n), "3-4" if int(n) <= 4 else "5+")


def bucket_days(n: int) -> str:
    n = int(n)
    if n <= 2:
        return "1-2 days"
    if n <= 4:
        return "3-4 days"
    if n <= 7:
        return "5-7 days"
    return "8-14 days"


def discharge_group(code: str) -> str:
    return _DISCHARGE_GROUP_OF.get(str(code), "other code")


def slice_columns(train: pd.DataFrame, admission_labels: dict[str, str]) -> pd.DataFrame:
    """Readable slice labels for each training row."""
    return pd.DataFrame(
        {
            "admission type": train["admission_type_id"].map(
                lambda c: f"{c} {admission_labels.get(c, '?')}"
            ),
            "discharge group": train["discharge_disposition_id"].map(discharge_group),
            "primary diagnosis group": train["diag_1_group"],
            "inpatient visits, prior year": train["number_inpatient"].map(bucket_inpatient),
            "days in hospital": train["time_in_hospital"].map(bucket_days),
            "age band": train["age_band"],
        }
    )


def slice_table(slices: pd.DataFrame, y: np.ndarray, score: np.ndarray) -> list[dict]:
    """One row per (slice, group); within a slice, worst ROC AUC first, small groups flagged."""
    rows = []
    for name in slices.columns:
        frame = pd.DataFrame({"group": slices[name].to_numpy(), "y": y, "p": score})
        part_rows = []
        for group, part in frame.groupby("group", sort=True):
            yy, pp = part["y"].to_numpy(), part["p"].to_numpy()
            two = len(np.unique(yy)) == 2
            part_rows.append(
                {
                    "slice": name,
                    "group": str(group),
                    "n": int(len(part)),
                    "small": bool(len(part) < SMALL_GROUP),
                    "positive_rate": float(yy.mean()),
                    "mean_score": float(pp.mean()),
                    "roc_auc": float(roc_auc_score(yy, pp)) if two else None,
                    "recall_at_threshold": float(recall_score(yy, pp >= RECALL_THRESHOLD, zero_division=0))
                    if yy.sum() else None,
                }
            )
        part_rows.sort(key=lambda r: (r["roc_auc"] is None, r["roc_auc"] or 0.0, r["group"]))
        rows.extend(part_rows)
    return rows


# --- confident errors -----------------------------------------------------------

def profile(group: pd.DataFrame, reference: pd.DataFrame, slices_group: pd.DataFrame,
            slices_reference: pd.DataFrame, top: int = 12) -> dict:
    """Aggregates only: numeric means and category shares, group against reference."""
    numeric = []
    for col in NUMERIC:
        numeric.append(
            {"feature": col, "group_mean": float(group[col].mean()),
             "reference_mean": float(reference[col].mean()),
             "difference": float(group[col].mean() - reference[col].mean())}
        )
    numeric.sort(key=lambda r: r["feature"])
    shares = []
    for col in slices_reference.columns:
        g = slices_group[col].value_counts(normalize=True)
        r = slices_reference[col].value_counts(normalize=True)
        for cat in sorted(set(g.index) | set(r.index)):
            shares.append(
                {"slice": col, "group": str(cat), "group_share": float(g.get(cat, 0.0)),
                 "reference_share": float(r.get(cat, 0.0)),
                 "difference": float(g.get(cat, 0.0) - r.get(cat, 0.0))}
            )
    shares.sort(key=lambda r: (-round(abs(r["difference"]), 9), r["slice"], r["group"]))
    return {"n": int(len(group)), "reference_n": int(len(reference)),
            "numeric": numeric, "largest_share_differences": shares[:top]}


def confident_errors(train: pd.DataFrame, slices: pd.DataFrame, oof: np.ndarray) -> dict:
    y = train[TARGET].to_numpy()
    low = float(np.quantile(oof, MISS_QUANTILE))
    high = float(np.quantile(oof, ALARM_QUANTILE))
    pos, neg = y == 1, y == 0
    misses = pos & (oof <= low)
    alarms = neg & (oof >= high)
    return {
        "miss_score_cutoff": low,
        "alarm_score_cutoff": high,
        "confident_misses": profile(train[misses], train[pos], slices[misses], slices[pos]),
        "confident_false_alarms": profile(train[alarms], train[neg], slices[alarms], slices[neg]),
    }


def admission_labels(raw_mapping_path) -> dict[str, str]:
    return read_mapping(raw_mapping_path, "admission_type_id")



# --- changes ----------------------------------------------------------------------

def encounter_order(ids: pd.Series) -> pd.Series:
    """Sort key for encounter_id: numeric when every id is a number. The order is an
    assumption: the data set documents no dates (see order_check)."""
    as_int = pd.to_numeric(ids, errors="coerce")
    return as_int if not as_int.isna().any() else ids.astype(str)


def add_prior_encounters(df: pd.DataFrame) -> pd.DataFrame:
    """Count this patient's encounters with a smaller encounter_id: earlier ones only."""
    key = encounter_order(df["encounter_id"])
    ordered = df.assign(_key=key).sort_values(["patient_nbr", "_key"], kind="mergesort")
    prior = ordered.groupby("patient_nbr", sort=False).cumcount()
    out = df.copy()
    out["prior_encounters"] = prior.reindex(df.index).astype("int64")
    return out


def group_discharge(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["discharge_disposition_id"] = out["discharge_disposition_id"].map(discharge_group)
    return out


def order_check(train: pd.DataFrame, raw_readmitted: pd.DataFrame) -> dict:
    """Is encounter_id order consistent with time? A patient's encounter that is followed
    by a later one should rarely be labelled NO (no readmission recorded)."""
    df = train[["encounter_id", "patient_nbr"]].merge(raw_readmitted, on="encounter_id", how="left")
    df["_key"] = encounter_order(df["encounter_id"])
    counts = df.groupby("patient_nbr")["_key"].transform("size")
    multi = df[counts >= 2]
    out = {"encounters_of_patients_with_2_or_more": int(len(multi))}
    for name, last_key in (("ascending_id", "max"), ("descending_id", "min")):
        last = multi["_key"] == multi.groupby("patient_nbr")["_key"].transform(last_key)
        followed = multi[~last]
        out[name] = {
            "followed_by_another_n": int(len(followed)),
            "followed_by_another_share_no": float((followed["readmitted"] == "NO").mean()),
            "last_share_no": float((multi[last]["readmitted"] == "NO").mean()),
        }
    return out


def variants(params: dict) -> list[dict]:
    """Baseline first, then at most three changes, each named after a finding."""
    visits = {"number_inpatient": 1, "number_emergency": 1, "number_outpatient": 1}
    return [
        {"name": "baseline", "finding": "the model as trained", "transform": lambda d: d,
         "numeric": NUMERIC, "make": lambda d, num: make_hgb(d, params, numeric=num)},
        {"name": "prior_encounters",
         "finding": "confident misses almost never had an inpatient visit in the prior year",
         "transform": add_prior_encounters, "numeric": NUMERIC + ["prior_encounters"],
         "make": lambda d, num: make_hgb(d, params, numeric=num)},
        {"name": "monotonic_visit_counts",
         "finding": "the readmission rate rises with every bucket of prior inpatient visits",
         "transform": lambda d: d, "numeric": NUMERIC,
         "make": lambda d, num: make_hgb(d, params, numeric=num, monotonic=visits)},
        {"name": "discharge_groups",
         "finding": "several discharge codes cover fewer than 200 training rows",
         "transform": group_discharge, "numeric": NUMERIC,
         "make": lambda d, num: make_hgb(d, params, numeric=num)},
    ]


def compose(chosen: list[dict], params: dict) -> dict:
    """One variant that applies every kept change."""
    names = [v["name"] for v in chosen]
    numeric = list(NUMERIC) + (["prior_encounters"] if "prior_encounters" in names else [])
    mono = ({"number_inpatient": 1, "number_emergency": 1, "number_outpatient": 1}
            if "monotonic_visit_counts" in names else None)

    def transform(d):
        if "prior_encounters" in names:
            d = add_prior_encounters(d)
        if "discharge_groups" in names:
            d = group_discharge(d)
        return d

    return {"name": " + ".join(names), "transform": transform, "numeric": numeric,
            "make": lambda d, num: make_hgb(d, params, numeric=num, monotonic=mono)}


def score_variant(train: pd.DataFrame, variant: dict, folds) -> tuple[np.ndarray, list[dict]]:
    data = variant["transform"](train)
    features = categorical_columns(data) + variant["numeric"]
    return oof_predict(data, lambda: variant["make"](data, variant["numeric"]), features, folds)


def compare(base: list[dict], new: list[dict]) -> dict:
    """Gain in mean over folds, the fold SDs, and whether the gain beats the larger SD."""
    sb, sn = summarize_folds(base), summarize_folds(new)
    out = {}
    for key in ("roc_auc", "average_precision"):
        gain = sn[key]["mean"] - sb[key]["mean"]
        noise = max(sb[key]["std"], sn[key]["std"])
        diffs = [n[key] - b[key] for n, b in zip(new, base)]
        out[key] = {"gain": gain, "fold_std": noise, "beats_noise": bool(gain > noise),
                    "folds_improved": int(sum(d > 0 for d in diffs))}
    return out


def run(paths: Layout) -> dict:
    train = pd.read_pickle(require(paths.work / "train_rows.pkl", "train"))
    outcome = pd.read_pickle(require(paths.work / "train_readmitted.pkl", "train"))
    trained = jsonio.read(require(paths.work / "train.json", "train"))
    metrics = jsonio.read(require(paths.results / "metrics.json", "evaluate"))
    mapping = require(paths.raw / "IDS_mapping.csv", "fetch")
    chosen = trained["chosen"]["gradient_boosting"]
    params = {k: chosen[k] for k in ("learning_rate", "max_leaf_nodes", "min_samples_leaf")}

    folds = patient_folds(train)
    y = train[TARGET].to_numpy()
    results, oof_base = [], None
    for variant in variants(params):
        oof, per_fold = score_variant(train, variant, folds)
        if oof_base is None:
            oof_base, base_folds = oof, per_fold
        results.append({"name": variant["name"], "finding": variant["finding"], "per_fold": per_fold,
                        "summary": summarize_folds(per_fold)})
    for r in results[1:]:
        r["against_baseline"] = compare(base_folds, r["per_fold"])
        r["kept"] = all(v["beats_noise"] for v in r["against_baseline"].values())
    all_variants = {v["name"]: v for v in variants(params)}
    kept = [all_variants[r["name"]] for r in results[1:] if r["kept"]]
    combined = None
    if len(kept) > 1:
        together = compose(kept, params)
        _, per_fold = score_variant(train, together, folds)
        combined = {"name": together["name"], "per_fold": per_fold,
                    "summary": summarize_folds(per_fold), "against_baseline": compare(base_folds, per_fold)}

    slices = slice_columns(train, admission_labels(mapping))
    error_analysis = {
        "training_rows": int(len(train)),
        "training_patients": int(train["patient_nbr"].nunique()),
        "folds": {"n_splits": N_FOLDS, "validation_rows": [int(len(v)) for _, v in folds],
                  "patients_in_two_folds": patients_in_two_folds(train, folds)},
        "recall_threshold": RECALL_THRESHOLD,
        "small_group_rows": SMALL_GROUP,
        "baseline_oof": {"per_fold": base_folds, "summary": summarize_folds(base_folds)},
        "slices": slice_table(slices, y, oof_base),
        "confident_errors": confident_errors(train, slices, oof_base),
    }
    order = order_check(train, outcome)

    metrics["error_analysis"] = error_analysis
    metrics["iterations"] = {"variants": results, "kept": [v["name"] for v in kept],
                             "combined": combined, "encounter_order_check": order}
    jsonio.write(paths.results / "metrics.json", metrics)
    jsonio.write(paths.results / "iterations.json", {"variants": results})
    jsonio.write(paths.work / "iterate_slices.json", error_analysis["slices"])

    b = error_analysis["baseline_oof"]["summary"]
    print(f"training rows {len(train)} in {N_FOLDS} patient folds; baseline out-of-fold "
          f"ROC AUC {b['roc_auc']['mean']:.4f} ± {b['roc_auc']['std']:.4f}, "
          f"PR AUC {b['average_precision']['mean']:.4f} ± {b['average_precision']['std']:.4f}")
    print(f"slices (out-of-fold, worst ROC AUC first within each slice; * = under {SMALL_GROUP} rows; "
          f"recall at {RECALL_THRESHOLD}):")
    print(f"  {'slice':<30}{'group':<36}{'n':>7}{'rate':>7}{'score':>7}{'AUC':>7}{'recall':>8}")
    for r in error_analysis["slices"]:
        auc = "n/a" if r["roc_auc"] is None else f"{r['roc_auc']:.3f}"
        rec = "n/a" if r["recall_at_threshold"] is None else f"{r['recall_at_threshold']:.2f}"
        print(f"  {r['slice']:<30}{r['group'][:35]:<36}{r['n']:>6}{'*' if r['small'] else ' '}"
              f"{r['positive_rate']:>7.3f}{r['mean_score']:>7.3f}{auc:>7}{rec:>8}")
    ce = error_analysis["confident_errors"]
    for key, label in (("confident_misses", "confident misses vs all readmitted"),
                       ("confident_false_alarms", "confident false alarms vs all not readmitted")):
        c = ce[key]
        print(f"{label}: {c['n']} of {c['reference_n']}; largest share differences:")
        for r in c["largest_share_differences"][:6]:
            print(f"  {r['slice']:<30}{r['group'][:35]:<36}{r['group_share']:>7.3f}{r['reference_share']:>7.3f}")
    a = order["ascending_id"]
    print(f"encounter_id order check: followed by a later encounter -> NO {a['followed_by_another_share_no']:.3f}; "
          f"last encounter -> NO {a['last_share_no']:.3f}")
    print(f"{'variant':<26}{'ROC AUC':>16}{'PR AUC':>16}{'gain ROC':>10}{'gain PR':>9}  kept")
    for r in results:
        s = r["summary"]
        g = r.get("against_baseline")
        gains = (f"{g['roc_auc']['gain']:>+10.4f}{g['average_precision']['gain']:>+9.4f}  "
                 f"{'yes' if r['kept'] else 'no'}") if g else f"{'':>10}{'':>9}  -"
        print(f"{r['name']:<26}{s['roc_auc']['mean']:>9.4f} ±{s['roc_auc']['std']:.4f}"
              f"{s['average_precision']['mean']:>9.4f} ±{s['average_precision']['std']:.4f}{gains}")
    if combined:
        s = combined["summary"]
        print(f"combined: {combined['name']}: ROC AUC {s['roc_auc']['mean']:.4f}, PR AUC {s['average_precision']['mean']:.4f}")
    print(f"decisions written to {paths.results / 'iterations.json'}; `final` scores the test set")
    return metrics
