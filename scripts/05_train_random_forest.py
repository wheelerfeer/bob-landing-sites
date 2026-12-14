"""
05_train_random_forest.py
-------------------------
PURPOSE
    SUPERVISED classification: teach a Random Forest what safe landing
    ground looks like, using the pilot's hand-drawn Safe/Unsafe polygons,
    then measure honestly how well it works and compare it with the
    rule-based model.

HOW IT WORKS (plain language)
    1. Training pixels. The polygons are "burned" onto the raster grid
       (rasterize). From each polygon we take up to 2,000 random pixels, so a
       few huge timber polygons can't drown out the small sandbars. Each pixel
       gets its 9 features (features.py) and its label (1 = safe, 0 = unsafe).
    2. Random Forest = many decision trees. Each tree learns yes/no questions
       ("is roughness_max > 12 cm? is tree_fraction > 0.3?") from a random
       subset of pixels and features. The forest's answer is the share of
       trees voting "safe" (a probability from 0 to 1).
    3. SPATIAL cross-validation (the accuracy assessment). Polygons, not
       pixels, are split into 5 groups. The forest is trained on 4 groups and
       tested on the 5th, whose polygons it has never seen; repeated 5 times.
       Every pixel thus gets an "out-of-fold" prediction from a model that
       never saw its polygon.
       For comparison we ALSO run an ordinary random split of pixels. Because
       neighboring pixels are nearly identical, that version tests the model
       on near-copies of its training data, and its score comes out
       misleadingly high. Showing both is part of the lesson.
    4. The rule-based model (features.rule_surface) is scored on the SAME
       pixels, so the comparison is fair.
    5. Scores:
         confusion matrix   counts of right/wrong for each class
         accuracy           share of all pixels classified correctly
         precision (safe)   of pixels CALLED safe, share that really are safe.
                            A low value means dangerous ground gets approved.
         recall (safe)      of truly safe pixels, share the model found
         F1                 balance of precision and recall
         Cohen's kappa      accuracy beyond what chance agreement would give
       Plus a per-polygon check: which polygons does each model get wrong?
    6. Finally the forest is retrained on ALL polygons and saved for mapping.

HOW TO RUN
    python scripts/05_train_random_forest.py              (South Fork, the default)

INPUT
    data/aoi/training_southfork.geojson   polygons with Name and Label (Safe/Unsafe)

OUTPUT
    outputs/tables/southfork_rf_accuracy.csv       scores for each method
    outputs/tables/southfork_rf_polygons.csv       per-polygon results
    outputs/tables/southfork_rf_importance.csv     which features mattered most
    data/processed/southfork_rf_oof.npz            out-of-fold predictions (for figures)
    models/southfork_rf.joblib                     the final trained forest

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
import features as ft


def load_polygons(area, crs):
    """Read the training polygons; accept Name/name and Label/label, Safe/safe."""
    gdf = gpd.read_file(config.AOI_DIR / f"training_{area}.geojson").to_crs(crs)
    lower = {c.lower(): c for c in gdf.columns}
    gdf = gdf.rename(columns={lower["name"]: "name", lower["label"]: "label"})
    gdf["label"] = gdf["label"].astype(str).str.strip().str.lower()
    unknown = sorted(set(gdf["label"]) - {"safe", "unsafe"})
    if unknown:
        raise ValueError(f"Labels must be Safe or Unsafe; found {unknown}")
    gdf["name"] = gdf["name"].astype(str).str.strip()
    gdf["polygon_id"] = np.arange(len(gdf))
    return gdf


def sample_pixels(polygons, feat, valid, profile, rng):
    """Pick up to SAMPLES_PER_POLYGON valid pixels from each polygon."""
    shape = valid.shape
    burned = rasterize(((geom, pid + 1) for geom, pid in zip(polygons.geometry, polygons.polygon_id)),
                       out_shape=shape, transform=profile["transform"], fill=0, dtype="int32")
    flat_ids = burned.ravel()
    inside = np.flatnonzero((flat_ids > 0) & valid.ravel())
    ids_inside = flat_ids[inside] - 1

    chosen, groups = [], []
    for pid in polygons.polygon_id:
        pixels = inside[ids_inside == pid]
        if pixels.size == 0:
            name = polygons["name"].iloc[pid]
            print(f"  warning: polygon '{name}' has no valid pixels (skipped)")
            continue
        take = rng.choice(pixels, size=min(config.SAMPLES_PER_POLYGON, pixels.size), replace=False)
        chosen.append(take)
        groups.append(np.full(take.size, pid))
    chosen = np.concatenate(chosen)
    groups = np.concatenate(groups)

    X = np.column_stack([feat[name].ravel()[chosen] for name in ft.FEATURE_NAMES])
    y = (polygons["label"].values[groups] == "safe").astype(int)
    rule = ft.rule_surface({k: v.ravel()[chosen] for k, v in feat.items()}).astype(int)
    return X, y, groups, rule


def new_forest():
    return RandomForestClassifier(n_estimators=config.RF_TREES, min_samples_leaf=config.RF_MIN_LEAF,
                                  class_weight="balanced", n_jobs=-1,
                                  random_state=config.RANDOM_SEED)


def scores(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"method": name,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_safe": precision_score(y_true, y_pred, zero_division=0),
            "recall_safe": recall_score(y_true, y_pred, zero_division=0),
            "f1_safe": f1_score(y_true, y_pred, zero_division=0),
            "kappa": cohen_kappa_score(y_true, y_pred),
            "true_safe_called_safe": tp, "unsafe_called_SAFE": fp,
            "safe_called_unsafe": fn, "true_unsafe_called_unsafe": tn}


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "southfork"
    rng = np.random.default_rng(config.RANDOM_SEED)

    print("Building features (a few minutes for the South Fork)...")
    feat, valid, profile = ft.build_features(area)
    polygons = load_polygons(area, profile["crs"])
    X, y, groups, rule = sample_pixels(polygons, feat, valid, profile, rng)
    del feat
    print(f"{len(y):,} training pixels from {len(np.unique(groups))} polygons "
          f"({y.sum():,} safe, {(1 - y).sum():,} unsafe)")

    # --- Spatial cross-validation: whole polygons held out ---------------------------
    oof_prob = np.zeros(len(y))
    spatial = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    for fold, (train, test) in enumerate(spatial.split(X, y, groups), start=1):
        model = new_forest().fit(X[train], y[train])
        oof_prob[test] = model.predict_proba(X[test])[:, 1]
        print(f"  spatial fold {fold}: {len(np.unique(groups[test]))} polygons held out")
    oof_pred = (oof_prob >= config.RF_SAFE_THRESHOLD).astype(int)

    # --- Ordinary random split of pixels (for comparison only) -----------------------
    random_pred = np.zeros(len(y), dtype=int)
    naive = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    for train, test in naive.split(X, y):
        random_pred[test] = new_forest().fit(X[train], y[train]).predict(X[test])

    table = pd.DataFrame([
        scores("Random Forest (spatial CV: polygons held out)", y, oof_pred),
        scores("Random Forest (random pixel split: optimistic)", y, random_pred),
        scores("Rule-based model (pilot thresholds)", y, rule),
    ]).round(3)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES / f"{area}_rf_accuracy.csv", index=False)
    print("\nACCURACY ASSESSMENT")
    print(table.T.to_string(header=False))

    # --- Per-polygon results: majority vote of each model inside each polygon ---------
    per_poly = pd.DataFrame({"polygon_id": groups, "label": y, "rf": oof_pred, "rule": rule})
    per_poly = per_poly.groupby("polygon_id").agg(
        label=("label", "first"), rf_share_safe=("rf", "mean"), rule_share_safe=("rule", "mean"))
    per_poly["name"] = polygons.set_index("polygon_id").loc[per_poly.index, "name"]
    per_poly["rf_correct"] = (per_poly.rf_share_safe >= 0.5).astype(int) == per_poly.label
    per_poly["rule_correct"] = (per_poly.rule_share_safe >= 0.5).astype(int) == per_poly.label
    per_poly["label"] = per_poly["label"].map({1: "Safe", 0: "Unsafe"})
    per_poly = per_poly[["name", "label", "rf_share_safe", "rf_correct", "rule_share_safe", "rule_correct"]].round(2)
    per_poly.to_csv(config.TABLES / f"{area}_rf_polygons.csv")
    print(f"\nPolygons classified correctly (majority of pixels): Random Forest "
          f"{per_poly.rf_correct.sum()}/{len(per_poly)}, rule-based {per_poly.rule_correct.sum()}/{len(per_poly)}")
    wrong = per_poly[~per_poly.rf_correct | ~per_poly.rule_correct]
    if len(wrong):
        print("Polygons at least one model got wrong:")
        print(wrong.to_string(index=False))

    # --- Final model on all data + feature importance ---------------------------------
    final = new_forest().fit(X, y)
    # Permutation importance: shuffle one feature at a time and see how much accuracy drops.
    # (Computed on a subsample for speed.)
    sub = rng.choice(len(y), size=min(20000, len(y)), replace=False)
    perm = permutation_importance(final, X[sub], y[sub], n_repeats=5,
                                  random_state=config.RANDOM_SEED, n_jobs=-1)
    importance = pd.DataFrame({"feature": ft.FEATURE_NAMES,
                               "gini_importance": final.feature_importances_,
                               "permutation_importance": perm.importances_mean}
                              ).sort_values("permutation_importance", ascending=False).round(4)
    importance.to_csv(config.TABLES / f"{area}_rf_importance.csv", index=False)
    print("\nFEATURE IMPORTANCE (how much the forest relies on each feature)")
    print(importance.to_string(index=False))

    config.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": ft.FEATURE_NAMES}, config.MODELS / f"{area}_rf.joblib")
    np.savez(config.DATA_PROCESSED / f"{area}_rf_oof.npz", y=y, oof_prob=oof_prob,
             rule=rule, random_pred=random_pred, groups=groups)
    print(f"\nSaved model to models/{area}_rf.joblib")


if __name__ == "__main__":
    main()
