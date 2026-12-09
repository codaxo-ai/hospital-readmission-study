"""An illustrative cost table for choosing a threshold.

The costs are ASSUMPTIONS, not real figures. A follow-up call costs 1 unit;
a readmission the score did not flag costs RATIO units. A flagged patient
costs only the call, which assumes the call removes the whole cost of that
readmission. Nothing here is a real price.
"""

from __future__ import annotations

import numpy as np

RATIOS = (2, 5, 10, 20)  # assumed cost of a missed readmission / cost of one call
THRESHOLDS = tuple(round(i / 100, 2) for i in range(1, 100))


def cost_curve(y: np.ndarray, p: np.ndarray, ratio: float) -> list[dict]:
    """Cost per 1,000 patients at every threshold (flag when p >= threshold)."""
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    rows = []
    for t in THRESHOLDS:
        flagged = p >= t
        missed = int(((~flagged) & (y == 1)).sum())
        calls = int(flagged.sum())
        cost = calls * 1.0 + missed * ratio
        rows.append(
            {
                "threshold": t,
                "flagged": calls,
                "missed": missed,
                "cost_per_1000": 1000.0 * cost / n,
            }
        )
    return rows


def best_rows(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """For each assumed ratio, the threshold with the lowest cost (lowest threshold on ties)."""
    y = np.asarray(y)
    n = len(y)
    positives = int(y.sum())
    out = []
    for ratio in RATIOS:
        curve = cost_curve(y, p, ratio)
        best = min(curve, key=lambda r: (round(r["cost_per_1000"], 9), r["threshold"]))
        caught = positives - best["missed"]
        out.append(
            {
                "ratio": ratio,
                "best_threshold": best["threshold"],
                "flagged_share": best["flagged"] / n,
                "recall": caught / positives if positives else float("nan"),
                "precision": caught / best["flagged"] if best["flagged"] else float("nan"),
                "cost_per_1000": best["cost_per_1000"],
                "cost_per_1000_call_nobody": 1000.0 * positives * ratio / n,
                "cost_per_1000_call_everyone": 1000.0,
            }
        )
    return sorted(out, key=lambda r: r["ratio"])
