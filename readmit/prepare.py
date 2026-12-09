"""One row per encounter -> the model table."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from . import jsonio
from .paths import Layout, require

TARGET = "readmitted_30d"
ID_COLUMNS = ["encounter_id", "patient_nbr"]

# discharge_disposition_id codes that mean the patient died or went to hospice
# (labels in IDS_mapping.csv). These encounters cannot be followed by a readmission.
EXCLUDED_DISCHARGE_IDS = ("11", "13", "14", "19", "20", "21")

MEDICATIONS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]
NUMERIC = [
    "age_start", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses",
]
CATEGORICAL_BASE = [
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "payer_code", "medical_specialty", "max_glu_serum", "A1Cresult",
    *MEDICATIONS, "change", "diabetesMed",
    "diag_1_group", "diag_2_group", "diag_3_group",
]
# Kept "missing" as a category of its own.
MISSING_AS_CATEGORY = ["payer_code", "medical_specialty"]
# Read from the file but never used as features.
NOT_FEATURES = ["race", "weight", "gender"]
SUBGROUP_COLUMNS = ["gender", "age", "age_band"]
MISSING_REPORT = ["weight", "medical_specialty", "payer_code", "race", "diag_1", "diag_2", "diag_3"]


def read_encounters(path: Path) -> pd.DataFrame:
    """Read every column as text; only "?" means missing ("None" is a real value)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=["?"])


def read_discharge_labels(path: Path) -> dict[str, str]:
    """The discharge_disposition_id section of IDS_mapping.csv, id -> label."""
    return read_mapping(path, "discharge_disposition_id")


def read_mapping(path: Path, wanted: str) -> dict[str, str]:
    """One section of IDS_mapping.csv (e.g. "admission_type_id"), id -> label."""
    labels: dict[str, str] = {}
    section = None
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row or not row[0].strip():
                section = None
                continue
            if row[0].strip().endswith("_id"):
                section = row[0].strip()
                continue
            if section == wanted:
                labels[row[0].strip()] = row[1].strip()
    return labels


def icd9_group(code) -> str:
    """Group an ICD-9 code as in Strack et al. (2014), Table 2.

    Groups under 3.5 % of encounters there are folded into "Other",
    as the paper does; V and E codes are "Other"; a missing code is "Missing".
    """
    if code is None or pd.isna(code) or not str(code).strip():
        return "Missing"
    text = str(code).strip()
    if text[0] in "VE":
        return "Other"
    try:
        value = float(text)
    except ValueError:
        return "Other"
    if 250 <= value < 251:
        return "Diabetes"
    n = int(value)
    if 390 <= n <= 459 or n == 785:
        return "Circulatory"
    if 460 <= n <= 519 or n == 786:
        return "Respiratory"
    if 520 <= n <= 579 or n == 787:
        return "Digestive"
    if 800 <= n <= 999:
        return "Injury"
    if 710 <= n <= 739:
        return "Musculoskeletal"
    if 580 <= n <= 629 or n == 788:
        return "Genitourinary"
    if 140 <= n <= 239:
        return "Neoplasms"
    return "Other"


def age_start(band: str) -> int:
    """"[70-80)" -> 70."""
    return int(str(band).strip("[)").split("-")[0])


def age_band(band: str) -> str:
    """Coarse age bands for the subgroup check."""
    start = age_start(band)
    for low, high in ((0, 40), (40, 60), (60, 80)):
        if low <= start < high:
            return f"[{low}-{high})"
    return "[80-100)"


def counts(df: pd.DataFrame, step: str) -> dict:
    positives = int((df["readmitted"] == "<30").sum())
    return {
        "step": step,
        "encounters": int(len(df)),
        "patients": int(df["patient_nbr"].nunique()),
        "readmitted_lt30": positives,
    }


def build_table(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the model table and a report of every step."""
    steps = [counts(raw, "raw file")]
    missing = {col: float(raw[col].isna().mean()) for col in sorted(MISSING_REPORT)}

    df = raw[~raw["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)].copy()
    steps.append(counts(df, "drop death or hospice discharge"))
    readmitted_values = {k: int(v) for k, v in sorted(df["readmitted"].value_counts().items())}

    table = pd.DataFrame(index=df.index)
    for col in ID_COLUMNS:
        table[col] = df[col].astype(str)
    table["gender"] = df["gender"].astype(str)
    table["age"] = df["age"].astype(str)
    table["age_band"] = df["age"].map(age_band)
    table["age_start"] = df["age"].map(age_start).astype("int64")
    for col in NUMERIC:
        if col != "age_start":
            table[col] = df[col].astype("int64")
    for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id",
                "max_glu_serum", "A1Cresult", *MEDICATIONS, "change", "diabetesMed"]:
        table[col] = df[col].astype(str)
    for col in MISSING_AS_CATEGORY:
        table[col] = df[col].fillna("missing").astype(str)
    for col in ("diag_1", "diag_2", "diag_3"):
        table[f"{col}_group"] = df[col].map(icd9_group).astype(str)
    table[TARGET] = (df["readmitted"] == "<30").astype("int64")

    constant = sorted(c for c in CATEGORICAL_BASE if table[c].nunique() <= 1)
    table = table.drop(columns=constant).reset_index(drop=True)
    remaining_na = int(table.drop(columns=ID_COLUMNS).isna().sum().sum())
    if remaining_na:
        raise ValueError(f"{remaining_na} missing values left in the model table")

    diag_groups = {
        col: {k: int(v) for k, v in sorted(table[f"{col}_group"].value_counts().items())}
        for col in ("diag_1", "diag_2", "diag_3")
    }
    report = {
        "steps": steps,
        "missing_share_raw": missing,
        "readmitted_values_after_filter": readmitted_values,
        "constant_columns_dropped": constant,
        "diag_groups": diag_groups,
        "n_features": len(feature_columns(table)),
        "base_rate_all": float(table[TARGET].mean()),
    }
    return table, report


def categorical_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in CATEGORICAL_BASE if c in table.columns]


def feature_columns(table: pd.DataFrame) -> list[str]:
    return categorical_columns(table) + NUMERIC


def run(paths: Layout) -> dict:
    data_csv = require(paths.raw / "diabetic_data.csv", "fetch")
    mapping = require(paths.raw / "IDS_mapping.csv", "fetch")
    labels = read_discharge_labels(mapping)
    raw = read_encounters(data_csv)
    table, report = build_table(raw)
    report["excluded_discharge_ids"] = {i: labels.get(i, "?") for i in EXCLUDED_DISCHARGE_IDS}

    paths.work.mkdir(parents=True, exist_ok=True)
    table.to_pickle(paths.work / "model_table.pkl")
    jsonio.write(paths.work / "prepare.json", report)

    print("excluded discharge_disposition_id (death or hospice):")
    for code in sorted(report["excluded_discharge_ids"], key=int):
        print(f"  {code:>3}  {report['excluded_discharge_ids'][code]}")
    print(f"{'step':<34}{'encounters':>11}{'patients':>10}{'<30':>8}")
    for step in report["steps"]:  # in pipeline order
        print(f"{step['step']:<34}{step['encounters']:>11}{step['patients']:>10}{step['readmitted_lt30']:>8}")
    print("missing share in the raw file:")
    for col, share in sorted(report["missing_share_raw"].items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {col:<18}{share:>8.1%}")
    constant = report["constant_columns_dropped"]
    print(f"dropped constant columns: {', '.join(constant) if constant else 'none'}")
    print(f"features: {report['n_features']}; base rate (<30 days): {report['base_rate_all']:.4f}")
    return report
