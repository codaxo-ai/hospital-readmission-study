"""Six figures, Matplotlib (Agg) -> PNG -> lossless WebP, at most 1200 px wide."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import jsonio, threshold  # noqa: E402
from .paths import Layout, require  # noqa: E402

DPI = 120
WIDTH_IN = 10.0  # 10 in x 120 dpi = 1200 px
LABELS = {"logistic_regression": "Logistic regression", "gradient_boosting": "Gradient boosting"}
COLORS = {"logistic_regression": "#7a7a7a", "gradient_boosting": "#1f5fa8"}
FILES = (
    "class-balance.webp",
    "roc-pr-curves.webp",
    "calibration.webp",
    "permutation-importance.webp",
    "cost-threshold.webp",
    "error-slices.webp",
)


def style() -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e3e3e3",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
        }
    )


def save(fig, path: Path) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, metadata={"Software": None})
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as img:
        if img.width > 1200:
            raise ValueError(f"{path.name} is {img.width} px wide")
        img.convert("RGB").save(path, format="WEBP", lossless=True, quality=100, method=6)


def class_balance(m: dict, path: Path) -> None:
    values = m["data"]["readmitted_values_after_filter"]
    order = ["<30", ">30", "NO"]
    names = ["Readmitted within 30 days\n(<30, target = 1)", "Readmitted after 30 days\n(>30, target = 0)",
             "No readmission recorded\n(NO, target = 0)"]
    counts = [values[k] for k in order]
    total = sum(counts)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.0))
    bars = ax.bar(names, counts, color=["#c0392b", "#9aa5b1", "#9aa5b1"], width=0.6)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c, f"{c:,}\n({c / total:.1%})",
                ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Encounters")
    ax.set_ylim(0, max(counts) * 1.2)
    ax.set_title(f"Outcome of {total:,} encounters (after removing deaths and hospice discharges)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, path)


def roc_pr(preds: pd.DataFrame, m: dict, path: Path) -> None:
    y = preds["y"].to_numpy()
    base = m["test"]["base_rate"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH_IN, 5.0))
    for name in ("logistic_regression", "gradient_boosting"):
        p = preds[f"p_{name}"].to_numpy()
        s = m["test"]["metrics"][name]
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        ax1.plot(fpr, tpr, color=COLORS[name], lw=2, label=f"{LABELS[name]} (AUC {s['roc_auc']:.3f})")
        ax2.plot(rec, prec, color=COLORS[name], lw=2,
                 label=f"{LABELS[name]} (AP {s['average_precision']:.3f})")
    ax1.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="Chance (AUC 0.500)")
    ax2.axhline(base, ls="--", color="#999999", lw=1, label=f"Base rate ({base:.3f})")
    ax1.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve, test set",
            xlim=(0, 1), ylim=(0, 1))
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve, test set",
            xlim=(0, 1), ylim=(0, 1))
    ax1.legend(loc="lower right", fontsize=10)
    ax2.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    save(fig, path)


def calibration(m: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.5))
    top = 0.0
    for name in ("logistic_regression", "gradient_boosting"):
        rows = m["test"]["calibration"][name]
        x = [r["mean_predicted"] for r in rows]
        y = [r["observed_rate"] for r in rows]
        top = max(top, *x, *y)
        ax.plot(x, y, marker="o", color=COLORS[name], lw=2, label=LABELS[name])
    top = min(1.0, top * 1.1)
    ax.plot([0, top], [0, top], ls="--", color="#999999", lw=1, label="Perfect calibration")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Mean predicted probability (10 equal-count bins)",
           ylabel="Observed readmission rate within 30 days",
           title="Calibration on the test set")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, path)


def importance(m: dict, path: Path, top: int = 15) -> None:
    rows = m["test"]["permutation_importance_gradient_boosting"][:top][::-1]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 6.5))
    ax.barh([r["feature"] for r in rows], [r["mean"] for r in rows],
            xerr=[r["std"] for r in rows], color=COLORS["gradient_boosting"], ecolor="#444444", capsize=3)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set(xlabel="Drop in test ROC AUC when the column is shuffled (mean of 5 repeats)",
           title=f"Permutation importance, gradient boosting, top {top} columns")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, path)


def cost_threshold(preds: pd.DataFrame, m: dict, path: Path) -> None:
    y = preds["y"].to_numpy()
    p = preds["p_gradient_boosting"].to_numpy()
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.5))
    shades = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]
    best = {r["ratio"]: r for r in m["test"]["threshold_costs_gradient_boosting"]["rows"]}
    for ratio, color in zip(threshold.RATIOS, shades):
        curve = threshold.cost_curve(y, p, ratio)
        nobody = best[ratio]["cost_per_1000_call_nobody"]
        xs = [r["threshold"] for r in curve]
        ys = [r["cost_per_1000"] / nobody for r in curve]
        ax.plot(xs, ys, color=color, lw=2, label=f"Missed readmission = {ratio} calls")
        b = best[ratio]
        ax.plot([b["best_threshold"]], [b["cost_per_1000"] / nobody], "o", color=color, ms=8)
    ax.axhline(1.0, ls="--", color="#999999", lw=1, label="Call nobody")
    ax.set(xlim=(0, 1), ylim=(0, 1.6), xlabel="Threshold (call when predicted probability ≥ threshold)",
           ylabel="Cost relative to calling nobody",
           title="Illustrative cost by threshold (assumed costs, not real prices); dot = lowest cost")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, path)


def error_slices(m: dict, path: Path) -> None:
    """Dot plot of out-of-fold ROC AUC by slice (training patients), with counts; small groups in gray."""
    ea = m["error_analysis"]
    rows = [r for r in ea["slices"] if r["roc_auc"] is not None]
    overall = ea["baseline_oof"]["summary"]["roc_auc"]["mean"]
    labels, values, colors, ypos = [], [], [], []
    y, current, heads = 0.0, None, []
    for r in rows:
        if r["slice"] != current:
            if current is not None:
                y += 0.6
            current = r["slice"]
            heads.append((y, current))
            y += 1.0
        ypos.append(y)
        labels.append(f"{r['group']}  (n={r['n']:,})")
        values.append(r["roc_auc"])
        colors.append("#c7c7c7" if r["small"] else COLORS["gradient_boosting"])
        y += 1.0
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 12.0))
    ax.scatter(values, ypos, c=colors, s=70, zorder=3)  # dots: position, not length, carries the value
    for (hy, name) in heads:
        ax.text(0.5, hy, name, fontsize=13, fontweight="bold", va="center")
    ax.axvline(overall, ls="--", color="#c0392b", lw=1.2, label=f"All training rows ({overall:.3f})")
    ax.set_yticks(ypos, labels, fontsize=12)
    ax.set_ylim(y - 0.3, -0.7)  # first slice on top, room for its head
    ax.set_xlim(0.5, 0.85)
    ax.set_xlabel("Out-of-fold ROC AUC, training patients only\n"
                  f"(gray: fewer than {ea['small_group_rows']} rows, not to be trusted)")
    # Centered on the figure, not the axes: the long tick labels push the axes to the right.
    fig.suptitle("Gradient boosting, out-of-fold ROC AUC by slice (worst first within each slice)", fontsize=13)
    ax.legend(loc="upper right")  # the only corner with no dot under it
    fig.tight_layout()
    save(fig, path)


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(paths: Layout) -> list[Path]:
    m = jsonio.read(require(paths.results / "metrics.json", "evaluate"))
    preds = pd.read_pickle(require(paths.work / "predictions.pkl", "evaluate"))
    paths.figures.mkdir(parents=True, exist_ok=True)
    style()
    out = {name: paths.figures / name for name in FILES}
    class_balance(m, out["class-balance.webp"])
    roc_pr(preds, m, out["roc-pr-curves.webp"])
    calibration(m, out["calibration.webp"])
    importance(m, out["permutation-importance.webp"])
    cost_threshold(preds, m, out["cost-threshold.webp"])
    error_slices(m, out["error-slices.webp"])
    lines = [f"{sha256_bytes(out[name])}  {name}" for name in sorted(FILES)]
    (paths.results / "figures.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in sorted(FILES):
        with Image.open(out[name]) as img:
            print(f"{out[name]}  {img.width}x{img.height}")
    return [out[name] for name in sorted(FILES)]

