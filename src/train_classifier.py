"""Train & evaluate AI CAD classifier vs. Rule-based Baseline (TODO 4 ~ 5)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cad_generator import CATEGORIES
from src.geometry_features import FEATURE_NAMES, extract_dataset_features


def load_metadata(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rule_based_baseline(filenames: List[str]) -> np.ndarray:
    """Mimic the original SDL SpaceClaim rule: bname.Split()[0].startswith(part_name).

    When CAD body names are corrupted (e.g., 'Solid_0012.stl'), rule-based
    prefix matching fails and falls back to 'Unknown'.
    """
    preds = []
    for name in filenames:
        stem = Path(name).stem
        first_token = stem.replace("_", " ").split()[0]
        matched = "Unknown"
        for cat in CATEGORIES:
            if first_token.startswith(cat):
                matched = cat
                break
        preds.append(matched)
    return np.array(preds)


def train_ai_model(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> Tuple[BaseEstimator, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split dataset and train a scikit-learn Pipeline classifier.

    Returns:
        (fitted_pipeline, X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=150, random_state=random_state)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline, X_train, X_test, y_train, y_test


def evaluate_and_save_plots(
    model: BaseEstimator,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_filenames: List[str],
    output_dir: Path,
) -> Dict[str, float]:
    """Evaluate AI model vs. Rule-based baseline and save visualizations."""
    y_pred = model.predict(X_test)
    ai_acc = float(accuracy_score(y_test, y_pred))
    ai_f1 = float(f1_score(y_test, y_pred, average="macro"))

    baseline_pred = rule_based_baseline(test_filenames)
    baseline_acc = float(accuracy_score(y_test, baseline_pred))

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix
    fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=CATEGORIES, xticks_rotation=45, ax=ax_cm, cmap="Blues"
    )
    ax_cm.set_title("AI 3D CAD Classifier - Confusion Matrix")
    fig_cm.tight_layout()
    fig_cm.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig_cm)

    # 2. Rule-based Baseline vs AI Accuracy Comparison
    fig_cmp, ax_cmp = plt.subplots(figsize=(6, 4.5))
    bars = ax_cmp.bar(
        ["Rule-based (SDL Name)", "AI Geometry Model"],
        [baseline_acc * 100.0, ai_acc * 100.0],
        color=["#94a3b8", "#2563eb"],
        width=0.5,
    )
    ax_cmp.set_ylim(0, 110)
    ax_cmp.set_ylabel("Accuracy (%)")
    ax_cmp.set_title("Corrupted CAD Assembly Classification Accuracy")
    for bar, val in zip(bars, [baseline_acc * 100.0, ai_acc * 100.0]):
        ax_cmp.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig_cmp.tight_layout()
    fig_cmp.savefig(output_dir / "baseline_vs_ai.png", dpi=150)
    plt.close(fig_cmp)

    # 3. Feature Importance (when available)
    clf = getattr(model, "named_steps", {}).get("clf")
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        order = np.argsort(importances)
        fig_imp, ax_imp = plt.subplots(figsize=(7.5, 4.8))
        ax_imp.barh(
            [FEATURE_NAMES[i] for i in order],
            importances[order],
            color="#0f766e",
        )
        ax_imp.set_xlabel("Importance")
        ax_imp.set_title("3D Geometric Feature Importance")
        fig_imp.tight_layout()
        fig_imp.savefig(output_dir / "feature_importance.png", dpi=150)
        plt.close(fig_imp)

    joblib.dump(model, output_dir / "cad_classifier.joblib")

    return {
        "baseline_accuracy": baseline_acc,
        "ai_accuracy": ai_acc,
        "ai_macro_f1": ai_f1,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = project_root / "data" / "cad_dataset"
    output_dir = project_root / "outputs"

    rows = load_metadata(dataset_dir / "metadata.csv")
    X, y, filenames = extract_dataset_features(dataset_dir, rows)

    model, X_train, X_test, y_train, y_test = train_ai_model(X, y, random_state=42)

    # Align test_filenames by matching split indices cleanly
    indices = np.arange(len(filenames))
    _, test_idx = train_test_split(indices, test_size=0.25, stratify=y, random_state=42)
    test_filenames = [filenames[i] for i in test_idx]

    metrics = evaluate_and_save_plots(model, X_test, y_test, test_filenames, output_dir)
    print("=== Evaluation Summary ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    y_pred = model.predict(X_test)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=3))

    # Optional feature importance printout for tree-based models
    clf = getattr(model, "named_steps", {}).get("clf")
    if hasattr(clf, "feature_importances_"):
        print("=== Feature Importances ===")
        for name, imp in sorted(
            zip(FEATURE_NAMES, clf.feature_importances_), key=lambda x: -x[1]
        ):
            print(f"  {name:24s}: {imp:.4f}")


if __name__ == "__main__":
    main()
