"""
05b_plot_accuracy.py
--------------------
PURPOSE
    Figures for the accuracy-assessment section of the report:
      1. Confusion matrices: Random Forest (spatial CV) vs. rule-based model
      2. Precision-recall curve for the Random Forest, with the rule-based
         model shown as a single point (it has no probability to vary)
      3. Feature importance

HOW TO READ THE PRECISION-RECALL CURVE
    Moving the "safe" probability threshold trades precision against recall.
    A strict threshold approves fewer pixels (high precision: what it approves
    is really safe) but misses some safe ground (lower recall). For forced
    landings, precision matters most: approving unsafe ground is the
    dangerous error.

HOW TO RUN
    python scripts/05b_plot_accuracy.py

OUTPUT
    outputs/figures/southfork_accuracy.png

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, precision_score, recall_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "southfork"
    data = np.load(config.DATA_PROCESSED / f"{area}_rf_oof.npz")
    y, prob, rule = data["y"], data["oof_prob"], data["rule"]
    rf_pred = (prob >= config.RF_SAFE_THRESHOLD).astype(int)
    importance = pd.read_csv(config.TABLES / f"{area}_rf_importance.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    labels = ["Unsafe", "Safe"]
    ConfusionMatrixDisplay.from_predictions(y, rf_pred, display_labels=labels, ax=axes[0, 0],
                                            cmap="Blues", colorbar=False, values_format=",")
    axes[0, 0].set_title("Random Forest (spatial cross-validation)")
    ConfusionMatrixDisplay.from_predictions(y, rule, display_labels=labels, ax=axes[0, 1],
                                            cmap="Oranges", colorbar=False, values_format=",")
    axes[0, 1].set_title("Rule-based model (pilot thresholds)")
    for ax in axes[0]:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Pilot's label (truth)")

    precision, recall, _ = precision_recall_curve(y, prob)
    ax = axes[1, 0]
    ax.plot(recall, precision, label="Random Forest (all thresholds)")
    ax.scatter(recall_score(y, rf_pred), precision_score(y, rf_pred), color="tab:blue", zorder=3,
               label=f"Random Forest at threshold {config.RF_SAFE_THRESHOLD}")
    ax.scatter(recall_score(y, rule), precision_score(y, rule, zero_division=0), color="tab:orange",
               marker="s", s=60, zorder=3, label="Rule-based model")
    ax.axhline(y.mean(), color="gray", linestyle=":", label="Random guessing")
    ax.set_xlabel("Recall: share of safe ground found")
    ax.set_ylabel("Precision: share of 'safe' calls that are right")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall trade-off (out-of-fold)")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1, 1]
    ordered = importance.sort_values("permutation_importance")
    ax.barh(ordered["feature"], ordered["permutation_importance"], color="tab:green")
    ax.set_xlabel("Drop in accuracy when the feature is shuffled")
    ax.set_title("Feature importance (permutation)")

    fig.suptitle("South Fork: accuracy assessment against the pilot's labeled polygons", fontsize=14)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    out = config.FIGURES / f"{area}_accuracy.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
