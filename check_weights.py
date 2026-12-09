"""--save-weights writes both fitted models with joblib; without it nothing is written."""

from __future__ import annotations

import joblib

from check_readmit import MAPPING, fake_encounters
from readmit import __main__ as cli
from readmit import prepare, train
from readmit.paths import layout


def _prepared(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    fake_encounters().to_csv(raw / "diabetic_data.csv", index=False, na_rep="?")
    (raw / "IDS_mapping.csv").write_text(MAPPING, encoding="utf-8")
    paths = layout(out=tmp_path / "out", raw=raw)
    prepare.run(paths)
    return paths


def _tiny_grids():
    return {"lr_grid": [{"C": 0.1}],
            "hgb_grid": [{"learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 20}]}


def test_train_without_the_flag_writes_no_model_files(tmp_path):
    paths = _prepared(tmp_path)
    train.run(paths, **_tiny_grids())
    assert not (tmp_path / "models").exists()


def test_save_weights_writes_both_fitted_models(tmp_path):
    paths = _prepared(tmp_path)
    train.run(paths, save_weights=True, **_tiny_grids())
    models_dir = tmp_path / "models"
    names = sorted(p.name for p in models_dir.iterdir())
    assert names == ["gradient_boosting.joblib", "logistic_regression.joblib"]
    for name in names:
        model = joblib.load(models_dir / name)
        assert hasattr(model, "predict_proba")


def test_save_weights_flag_reaches_train(monkeypatch):
    seen = {}

    def fake_run_step(step, paths, save_weights=False):
        seen[step] = save_weights

    monkeypatch.setattr(cli, "run_step", fake_run_step)
    assert cli.main(["all", "--save-weights"]) == 0
    assert seen == {step: True for step in cli.STEPS}
    assert cli.main(["all"]) == 0
    assert seen == {step: False for step in cli.STEPS}
