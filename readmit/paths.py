"""Where the chain reads and writes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the repo root
FIGURES_DIR = ROOT / "figures"


class MissingInputError(RuntimeError):
    """A step was run before the step that produces its input."""


@dataclass(frozen=True)
class Layout:
    raw: Path
    work: Path
    results: Path
    figures: Path


def layout(out: str | Path | None = None, raw: str | Path | None = None) -> Layout:
    raw_dir = Path(raw) if raw else ROOT / "data" / "raw"
    if out:
        base = Path(out)
        return Layout(raw_dir, base / "work", base / "results", base / "figures")
    return Layout(raw_dir, ROOT / "data" / "work", ROOT / "results", FIGURES_DIR)


def require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise MissingInputError(f"{path} not found: run `python -m readmit {hint}` first")
    return path
