"""Unit tests on a small synthetic fixture built in code (fake values, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from readmit import evaluate, final, iterate, jsonio, prepare, threshold, train
from readmit.paths import MissingInputError, layout

MEDS = prepare.MEDICATIONS
DISCHARGE_IDS = ["1", "3", "6", "11", "13", "14", "19", "20", "21", "22"]


def fake_encounters(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """Same columns as diabetic_data.csv; every value is made up."""
    rng = np.random.default_rng(seed)
    pick = lambda values: rng.choice(np.array(values, dtype=object), size=n)  # noqa: E731
    data = {
        "encounter_id": [f"fake-enc-{i:04d}" for i in range(n)],
        "patient_nbr": [f"fake-pat-{i:03d}" for i in rng.integers(0, n // 3, size=n)],
        "race": pick(["GroupA", "GroupB", np.nan]),
        "gender": pick(["Female", "Male"]),
        "age": pick(["[20-30)", "[40-50)", "[60-70)", "[80-90)"]),
        "weight": pick([np.nan, np.nan, np.nan, "[50-75)"]),
        "admission_type_id": pick(["1", "2", "3"]),
        "discharge_disposition_id": pick(DISCHARGE_IDS),
        "admission_source_id": pick(["1", "7"]),
        "time_in_hospital": rng.integers(1, 15, size=n).astype(str),
        "payer_code": pick(["XX", "YY", np.nan]),
        "medical_specialty": pick(["Spec-Fake-1", "Spec-Fake-2", np.nan]),
        "num_lab_procedures": rng.integers(1, 90, size=n).astype(str),
        "num_procedures": rng.integers(0, 6, size=n).astype(str),
        "num_medications": rng.integers(1, 40, size=n).astype(str),
        "number_outpatient": rng.integers(0, 3, size=n).astype(str),
        "number_emergency": rng.integers(0, 3, size=n).astype(str),
        "number_inpatient": rng.integers(0, 5, size=n).astype(str),
        "diag_1": pick(["428", "250.83", "V57", "E909", "786", "999", np.nan]),
        "diag_2": pick(["401", "250", "585", np.nan]),
        "diag_3": pick(["276", "174", "715", np.nan]),
        "number_diagnoses": rng.integers(1, 10, size=n).astype(str),
        "max_glu_serum": pick(["None", "Norm", ">200"]),
        "A1Cresult": pick(["None", ">8", "Norm"]),
        **{m: pick(["No", "Steady", "Up", "Down"]) for m in MEDS},
        "change": pick(["No", "Ch"]),
        "diabetesMed": pick(["No", "Yes"]),
        "readmitted": pick(["<30", ">30", "NO", "NO"]),
    }
    df = pd.DataFrame(data)
    df["examide"] = "No"  # a constant column, as in the real file
    return df


MAPPING = """admission_type_id,description
1,Fake type
,
discharge_disposition_id,description
1,Fake home
11,Fake expired
13,Fake hospice home
14,Fake hospice facility
19,"Fake expired at home, hospice."
20,"Fake expired in facility, hospice."
21,"Fake expired, place unknown, hospice."
,
admission_source_id,description
1,Fake referral
"""


@pytest.fixture()
def fake_raw(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    df = fake_encounters()
    df.to_csv(raw / "diabetic_data.csv", index=False, na_rep="?")
    (raw / "IDS_mapping.csv").write_text(MAPPING, encoding="utf-8")
    return raw, df


def test_target_coding():
    raw = fake_encounters()
    table, _ = prepare.build_table(raw)
    kept = raw[~raw["discharge_disposition_id"].isin(prepare.EXCLUDED_DISCHARGE_IDS)]
    expected = (kept["readmitted"] == "<30").astype(int).to_numpy()
    assert table[prepare.TARGET].tolist() == expected.tolist()
    assert set(table[prepare.TARGET]) == {0, 1}


def test_death_and_hospice_filter():
    raw = fake_encounters()
    table, report = prepare.build_table(raw)
    assert not table["discharge_disposition_id"].isin(prepare.EXCLUDED_DISCHARGE_IDS).any()
    dropped = int(raw["discharge_disposition_id"].isin(prepare.EXCLUDED_DISCHARGE_IDS).sum())
    assert dropped > 0
    assert report["steps"][0]["encounters"] - report["steps"][1]["encounters"] == dropped
    assert sorted(prepare.EXCLUDED_DISCHARGE_IDS, key=int) == ["11", "13", "14", "19", "20", "21"]


def test_discharge_labels_read_from_mapping(fake_raw):
    raw_dir, _ = fake_raw
    labels = prepare.read_discharge_labels(raw_dir / "IDS_mapping.csv")
    assert labels["11"] == "Fake expired"
    assert "1" in labels and "admission_source_id" not in labels


def test_missing_values():
    raw = fake_encounters()
    table, report = prepare.build_table(raw)
    for col in ("weight", "race", "gender", "readmitted", "diag_1", "diag_2", "diag_3"):
        assert col not in prepare.feature_columns(table)
    assert "weight" not in table.columns and "race" not in table.columns
    assert "missing" in set(table["payer_code"]) and "missing" in set(table["medical_specialty"])
    assert "Missing" in set(table["diag_1_group"])
    assert int(table.drop(columns=prepare.ID_COLUMNS).isna().sum().sum()) == 0
    assert "None" in set(table["A1Cresult"])  # "None" means "not measured", not missing
    assert report["constant_columns_dropped"] == ["examide"]
    assert report["missing_share_raw"]["weight"] > 0.5


def test_identifiers_and_race_not_features():
    table, _ = prepare.build_table(fake_encounters())
    features = prepare.feature_columns(table)
    for col in ("encounter_id", "patient_nbr", "race", "gender", prepare.TARGET):
        assert col not in features


@pytest.mark.parametrize(
    "code,group",
    [("428", "Circulatory"), ("785", "Circulatory"), ("250.83", "Diabetes"), ("250", "Diabetes"),
     ("486", "Respiratory"), ("786", "Respiratory"), ("530", "Digestive"), ("999", "Injury"),
     ("715", "Musculoskeletal"), ("585", "Genitourinary"), ("174", "Neoplasms"),
     ("V57", "Other"), ("E909", "Other"), ("276", "Other"), (np.nan, "Missing"), ("", "Missing")],
)
def test_icd9_groups(code, group):
    assert prepare.icd9_group(code) == group


def test_group_split_keeps_patients_apart():
    table, _ = prepare.build_table(fake_encounters())
    tr, te = train.patient_split(table, 0.2, 42)
    assert len(tr) + len(te) == len(table)
    assert not set(table["patient_nbr"].iloc[tr]) & set(table["patient_nbr"].iloc[te])
    tr2, te2 = train.patient_split(table, 0.2, 42)
    assert tr.tolist() == tr2.tolist() and te.tolist() == te2.tolist()


def test_subgroup_table_sorted():
    frame = pd.DataFrame(
        {
            "gender": ["Male", "Female", "Male", "Female", "Unknown/Invalid", "Female"],
            "y": [1, 0, 0, 1, 0, 0],
            "p_gradient_boosting": [0.9, 0.2, 0.3, 0.7, 0.1, 0.4],
            "p_logistic_regression": [0.8, 0.3, 0.2, 0.6, 0.1, 0.5],
        }
    )
    rows = evaluate.subgroup_table(frame, "gender")
    assert [r["group"] for r in rows] == ["Female", "Male", "Unknown/Invalid"]
    assert [r["n"] for r in rows] == [3, 2, 1]
    assert rows[2]["roc_auc_gradient_boosting"] is None  # one class only
    assert rows[0]["roc_auc_gradient_boosting"] == 1.0


def test_threshold_best_rows_sorted_and_labelled():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.2, 0.6, 0.3, 0.05, 0.4, 0.2, 0.35, 0.1])
    rows = threshold.best_rows(y, p)
    assert [r["ratio"] for r in rows] == sorted(threshold.RATIOS)
    assert rows[-1]["best_threshold"] <= rows[0]["best_threshold"]
    assert "illustrative" in threshold.__doc__.lower() or "assumption" in threshold.__doc__.lower()


def test_json_is_stable():
    data = {"b": 0.123456789, "a": [np.float64(1 / 3), np.int64(2), float("nan")], "c": -0.0}
    text = jsonio.dumps(data)
    assert text == jsonio.dumps(data)
    assert text.index('"a"') < text.index('"b"') < text.index('"c"')
    assert '"b": 0.1235' in text and "null" in text and '"c": 0.0' in text


def test_chain_on_fixture_is_byte_stable(fake_raw, tmp_path):
    raw_dir, _ = fake_raw
    small_lr = [{"C": 0.1}, {"C": 1.0}]
    small_hgb = [{"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 10}]
    outputs = []
    for run in ("one", "two"):
        paths = layout(tmp_path / run, raw_dir)
        prepare.run(paths)
        report = train.run(paths, lr_grid=small_lr, hgb_grid=small_hgb)
        assert report["split"]["patients_on_both_sides"] == 0
        evaluate.run(paths)
        iterate.run(paths)
        final.run(paths)
        outputs.append([(paths.results / name).read_bytes() for name in ("metrics.json", "iterations.json")])
    assert outputs[0] == outputs[1]
    metrics = jsonio.read(tmp_path / "one" / "results" / "metrics.json")
    assert set(metrics["test"]["metrics"]) == {"gradient_boosting", "logistic_regression"}
    assert {"error_analysis", "iterations"} <= set(metrics)
    assert "final" in metrics["iterations"]


def test_clear_error_when_step_missing(tmp_path):
    with pytest.raises(MissingInputError, match="run `python -m readmit fetch` first"):
        prepare.run(layout(tmp_path / "out", tmp_path / "nothing"))


def test_wrong_hash_is_an_error(tmp_path):
    from readmit.fetch import ZIP_NAME, FetchError, fetch

    (tmp_path / ZIP_NAME).write_bytes(b"not the UCI file")
    with pytest.raises(FetchError, match="SHA-256 mismatch"):
        fetch(tmp_path)  # no download: the file is there, and its hash is wrong
