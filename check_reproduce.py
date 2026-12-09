"""Re-run the whole chain into a temporary folder and compare it with the committed results.

Skips when the data set has not been downloaded (run `python -m readmit fetch`).
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from readmit.paths import FIGURES_DIR

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"


def test_full_chain_reproduces_committed_results(tmp_path):
    if not (RAW / "diabetic_data.csv").exists():
        pytest.skip("data not downloaded: run `python -m readmit fetch` to enable this check")
    out = tmp_path / "rerun"
    done = subprocess.run(
        [sys.executable, "-m", "readmit", "all", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stderr
    for name in ("metrics.json", "iterations.json"):
        assert (out / "results" / name).read_bytes() == (ROOT / "results" / name).read_bytes(), name
    expected = (ROOT / "results" / "figures.sha256").read_text(encoding="utf-8")
    assert (out / "results" / "figures.sha256").read_text(encoding="utf-8") == expected
    for line in expected.splitlines():  # the committed WebP files match their hashes too
        digest, name = line.split("  ")
        assert hashlib.sha256((FIGURES_DIR / name).read_bytes()).hexdigest() == digest, name
