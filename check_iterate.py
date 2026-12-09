"""Tests for the error analysis and iterations (synthetic fixture, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from check_readmit import fake_encounters, fake_raw  # noqa: F401  (pytest fixture)
from readmit import evaluate, final, iterate, jsonio, prepare, train
from readmit.paths import MissingInputError, layout


def _table():
    table, _ = prepare.build_table(fake_encounters())
    return table


def test_no_patient_in_two_folds():
    table = _table()
    _, test_idx = train.patient_split(table, 0.2, 42)
    rows = train.training_rows(table, test_idx)
    folds = iterate.patient_folds(rows)
    assert iterate.patients_in_two_folds(rows, folds) == 0
    validation = np.concatenate([v for _, v in folds])
    assert sorted(validation.tolist()) == list(range(len(rows)))  # every row scored once
    for fit_idx, val_idx in folds:
        assert not set(rows["patient_nbr"].iloc[fit_idx]) & set(rows["patient_nbr"].iloc[val_idx])


def test_training_rows_refuse_a_shared_patient():
    table = _table()
    patient = table["patient_nbr"].value_counts().index[0]  # a patient with several encounters
    rows = np.flatnonzero(table["patient_nbr"].to_numpy() == patient)
    assert len(rows) >= 2
    with pytest.raises(train.TestRowsError):
        train.training_rows(table, rows[:1])  # half of that patient on the test side


def _up_to_evaluate(raw_dir, out):
    paths = layout(out, raw_dir)
    prepare.run(paths)
    train.run(paths, lr_grid=[{"C": 1.0}],
              hgb_grid=[{"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 10}])
    evaluate.run(paths)
    return paths


def test_iteration_code_never_receives_test_rows(fake_raw, tmp_path, monkeypatch):  # noqa: F811
    raw_dir, _ = fake_raw
    paths = _up_to_evaluate(raw_dir, tmp_path / "out")
    seen = []
    real = iterate.oof_predict

    def spy(data, make_model, features, folds):
        seen.append((set(data["encounter_id"]), set(data["patient_nbr"])))
        return real(data, make_model, features, folds)

    monkeypatch.setattr(iterate, "oof_predict", spy)
    iterate.run(paths)
    table = pd.read_pickle(paths.work / "model_table.pkl")
    test = table.iloc[np.load(paths.work / "test_idx.npy")]
    assert len(seen) == 4  # baseline + three changes
    for encounters, patients in seen:
        assert not encounters & set(test["encounter_id"])
        assert not patients & set(test["patient_nbr"])


def test_iterate_cannot_reach_test_rows(fake_raw, tmp_path):  # noqa: F811
    """Remove every file that holds a test row: `iterate` still runs, so it reads none of them."""
    raw_dir, _ = fake_raw
    paths = _up_to_evaluate(raw_dir, tmp_path / "out")
    table = pd.read_pickle(paths.work / "model_table.pkl")
    test = table.iloc[np.load(paths.work / "test_idx.npy")]
    for name in ("train_rows.pkl", "train_readmitted.pkl"):  # what it does read
        assert not set(pd.read_pickle(paths.work / name)["encounter_id"]) & set(test["encounter_id"])
    for name in ("model_table.pkl", "test_idx.npy", "models.joblib", "predictions.pkl"):
        (paths.work / name).unlink()
    (raw_dir / "diabetic_data.csv").unlink()
    iterate.run(paths)
    assert "final" not in jsonio.read(paths.results / "metrics.json")["iterations"]
    decisions = jsonio.read(paths.results / "iterations.json")["variants"]
    assert [v["name"] for v in decisions] == [
        "baseline", "prior_encounters", "monotonic_visit_counts", "discharge_groups"]
    for v in decisions[1:]:
        assert isinstance(v["kept"], bool)
        assert {"gain", "fold_std"} <= set(v["against_baseline"]["roc_auc"])


@pytest.mark.parametrize(
    "kept,model",
    [((), "baseline"),
     (("discharge_groups",), "discharge_groups"),
     (("prior_encounters", "monotonic_visit_counts"), "prior_encounters + monotonic_visit_counts")],
)
def test_final_takes_its_choice_from_iterations_json_only(fake_raw, tmp_path, kept, model):  # noqa: F811
    raw_dir, _ = fake_raw
    paths = _up_to_evaluate(raw_dir, tmp_path / "out")
    iterate.run(paths)
    decisions = jsonio.read(paths.results / "iterations.json")
    for v in decisions["variants"][1:]:
        v["kept"] = v["name"] in kept
    jsonio.write(paths.results / "iterations.json", decisions)
    # metrics.json says the opposite about every change; `final` must not listen.
    metrics = jsonio.read(paths.results / "metrics.json")
    for v in metrics["iterations"]["variants"][1:]:
        v["kept"] = v["name"] not in kept
    metrics["iterations"]["kept"] = [v["name"] for v in metrics["iterations"]["variants"][1:] if v["kept"]]
    jsonio.write(paths.results / "metrics.json", metrics)
    result = final.run(paths)["iterations"]["final"]
    assert result["model"] == model
    assert result["changed"] is bool(kept)


def test_final_needs_the_decisions(fake_raw, tmp_path):  # noqa: F811
    raw_dir, _ = fake_raw
    paths = _up_to_evaluate(raw_dir, tmp_path / "out")
    with pytest.raises(MissingInputError, match="run `python -m readmit iterate` first"):
        final.run(paths)


def test_prior_encounters_count_only_earlier_ones():
    df = pd.DataFrame({"encounter_id": ["30", "10", "20", "5"], "patient_nbr": ["a", "a", "a", "b"]})
    out = iterate.add_prior_encounters(df)
    assert out["prior_encounters"].tolist() == [2, 0, 1, 0]
    assert out.index.tolist() == df.index.tolist()


def test_order_is_numeric_not_text():
    ids = pd.Series(["100", "99", "1000"])
    assert iterate.encounter_order(ids).tolist() == [100, 99, 1000]


def test_slice_table_sorted_and_small_groups_flagged():
    slices = pd.DataFrame({"s": ["a"] * 250 + ["b"] * 250 + ["c"] * 10})
    rng = np.random.default_rng(0)
    y = np.r_[np.tile([0, 1], 125), np.tile([0, 1], 125), np.tile([0, 1], 5)]
    p = np.r_[y[:250] * 0.5 + rng.random(250) * 0.6, rng.random(250), rng.random(10)]
    rows = iterate.slice_table(slices, y, p)
    aucs = [r["roc_auc"] for r in rows]
    assert aucs == sorted(aucs)
    assert [r["group"] for r in rows if r["small"]] == ["c"]


def test_bootstrap_is_seeded():
    test = pd.DataFrame({"patient_nbr": [f"p{i // 2}" for i in range(60)]})
    y = np.tile([0, 1, 0], 20)
    a = np.linspace(0, 1, 60)
    b = a[::-1].copy()
    one = final.bootstrap(test, y, {"a": a, "b": b}, n=50, seed=3)
    two = final.bootstrap(test, y, {"a": a, "b": b}, n=50, seed=3)
    assert np.array_equal(one["a"]["roc_auc"], two["a"]["roc_auc"])
    assert len(one["b"]["average_precision"]) == 50
