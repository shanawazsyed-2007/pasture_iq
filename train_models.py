"""Train and export PastureIQ demo models from the bundled synthetic dataset.

Run from this folder with: python train_models.py
Requires scikit-learn and numpy. The dashboard server reads the exported JSON
forest and does not need scikit-learn installed for predictions.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "training_data" / "bundelkhand_ml_prototype_timeseries.csv"
OUTPUT = ROOT / "models" / "pasture_models.json"
FEATURES = [
    "pasture_area_ha",
    "livestock_tropical_livestock_units",
    "rainfall_mm_monthly",
    "mean_temperature_c",
    "ndvi_proxy",
    "pasture_biomass_kg_ha",
]
TARGETS = {
    "degradation_class": ("classifier", "pasture_degradation_label"),
    "rotation_recommended": ("classifier", "rotational_grazing_recommended"),
    "rest_days": ("regressor", "recommended_rest_days"),
    "fodder_kg_day": ("regressor", "estimated_fodder_available_kg_day"),
    "carrying_capacity_tlu": ("regressor", "estimated_carrying_capacity_tlu"),
}


def export_forest(model, kind: str) -> list[dict]:
    exported = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        values = []
        for node in range(tree.node_count):
            raw = tree.value[node][0].tolist()
            values.append(raw if kind == "classifier" else float(raw[0]))
        exported.append({
            "feature": tree.feature.tolist(),
            "threshold": [float(x) for x in tree.threshold],
            "left": tree.children_left.tolist(),
            "right": tree.children_right.tolist(),
            "value": values,
        })
    return exported


def main() -> None:
    with DATA.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"No training records found in {DATA}")
    x = np.asarray([[float(row[name]) for name in FEATURES] for row in rows], dtype=float)
    groups = np.asarray([row["farm_id"] for row in rows])
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(x, groups=groups))

    models: dict[str, dict] = {}
    metrics: dict[str, dict] = {}
    for key, (kind, target_name) in TARGETS.items():
        raw_y = [row[target_name] for row in rows]
        if kind == "classifier":
            y = np.asarray(raw_y)
            model = RandomForestClassifier(
                n_estimators=160, max_depth=7, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1,
            )
            model.fit(x[train_idx], y[train_idx])
            pred = model.predict(x[test_idx])
            metrics[key] = {
                "holdout_farm_accuracy": round(float(accuracy_score(y[test_idx], pred)), 4),
                "holdout_farm_macro_f1": round(float(f1_score(y[test_idx], pred, average="macro", zero_division=0)), 4),
            }
            models[key] = {"kind": kind, "classes": model.classes_.tolist(), "trees": export_forest(model, kind)}
        else:
            y = np.asarray(raw_y, dtype=float)
            model = RandomForestRegressor(
                n_estimators=160, max_depth=7, min_samples_leaf=2,
                random_state=42, n_jobs=-1,
            )
            model.fit(x[train_idx], y[train_idx])
            pred = model.predict(x[test_idx])
            metrics[key] = {
                "holdout_farm_mae": round(float(mean_absolute_error(y[test_idx], pred)), 4),
                "holdout_farm_r2": round(float(r2_score(y[test_idx], pred)), 4),
            }
            models[key] = {"kind": kind, "trees": export_forest(model, kind)}

    fodder = np.asarray([float(row["estimated_fodder_available_kg_day"]) for row in rows])
    artifact = {
        "schema_version": 1,
        "model_name": "PastureIQ synthetic demonstration random forests",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_rows": len(rows),
        "training_farms": len(set(groups.tolist())),
        "train_test_split": "GroupShuffleSplit by farm_id; 80/20 farm holdout",
        "features": FEATURES,
        "targets": models,
        "fodder_band_cutoffs_kg_day": [float(np.quantile(fodder, 1 / 3)), float(np.quantile(fodder, 2 / 3))],
        "holdout_metrics": metrics,
        "warning": "Synthetic demonstration only. Holdout metrics measure reproduction of synthetic labels, not real farm performance.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
    summary = OUTPUT.with_name("training_summary.json")
    summary.write_text(json.dumps({k: v for k, v in artifact.items() if k != "targets"}, indent=2), encoding="utf-8")
    print(f"Trained and exported {len(TARGETS)} models from {len(rows)} synthetic records.")
    print(f"Model artifact: {OUTPUT}")
    print(json.dumps(metrics, indent=2))
    print("Reminder: synthetic-label metrics are not real-world model accuracy.")


if __name__ == "__main__":
    main()
