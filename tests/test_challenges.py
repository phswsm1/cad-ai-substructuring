"""Automated verification suite for the 6 hands-on CAD+AI challenges."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.cad_generator import CATEGORIES, generate_dataset, make_bracket, make_nut, make_pipe, make_tank
from src.geometry_features import (
    compute_inertia_and_topology,
    compute_obb_ratios,
    compute_shape_compactness,
    extract_dataset_features,
)
from src.substructure_exporter import generate_spaceclaim_script
from src.train_classifier import evaluate_and_save_plots, load_metadata, train_ai_model


def test_todo1_obb_ratios() -> None:
    rng = np.random.default_rng(7)
    pipe = make_pipe(rng)
    tank = make_tank(rng)

    r_max_mid, r_mid_min, r_max_min = compute_obb_ratios(pipe)
    assert r_max_mid >= 1.0 and r_mid_min >= 1.0 and r_max_min >= 1.0
    assert math.isclose(r_max_min, r_max_mid * r_mid_min, rel_tol=1e-4)
    # Pipe is significantly elongated compared to a compact tank
    _, _, tank_max_min = compute_obb_ratios(tank)
    assert r_max_min > tank_max_min


def test_todo2_shape_compactness() -> None:
    rng = np.random.default_rng(11)
    tank = make_tank(rng)
    bracket = make_bracket(rng)

    tank_sol, tank_sph = compute_shape_compactness(tank)
    brk_sol, brk_sph = compute_shape_compactness(bracket)

    assert 0.90 <= tank_sol <= 1.01
    assert 0.20 <= brk_sol <= 0.75
    assert tank_sol > brk_sol
    assert 0.0 < brk_sph < tank_sph <= 1.0


def test_todo3_inertia_and_topology() -> None:
    rng = np.random.default_rng(21)
    nut = make_nut(rng)
    tank = make_tank(rng)

    min_max_nut, mid_max_nut, euler_nut = compute_inertia_and_topology(nut)
    min_max_tank, mid_max_tank, euler_tank = compute_inertia_and_topology(tank)

    assert 0.0 < min_max_nut <= mid_max_nut <= 1.0
    assert 0.0 < min_max_tank <= mid_max_tank <= 1.0
    assert euler_nut == 0.0  # genus 1 (through-hole)
    assert euler_tank == 2.0  # genus 0 (closed cylinder)


def test_todo4_and_todo5_train_and_evaluate(tmp_path: Path) -> None:
    ds_dir = tmp_path / "cad_dataset"
    csv_path = generate_dataset(ds_dir, samples_per_class=12, seed=123, corrupt_name_ratio=0.9)
    rows = load_metadata(csv_path)
    X, y, filenames = extract_dataset_features(ds_dir, rows)

    model, X_train, X_test, y_train, y_test = train_ai_model(X, y, random_state=42)
    assert len(X_train) + len(X_test) == len(X)
    assert len(set(y_test)) == len(CATEGORIES)

    # Recompute test filenames using identical split seed
    from sklearn.model_selection import train_test_split

    _, test_idx = train_test_split(
        np.arange(len(filenames)), test_size=0.25, stratify=y, random_state=42
    )
    test_filenames = [filenames[i] for i in test_idx]

    out_dir = tmp_path / "outputs"
    metrics = evaluate_and_save_plots(model, X_test, y_test, test_filenames, out_dir)

    assert metrics["ai_accuracy"] >= 0.85
    assert metrics["ai_accuracy"] > metrics["baseline_accuracy"]
    assert (out_dir / "confusion_matrix.png").exists()
    assert (out_dir / "baseline_vs_ai.png").exists()
    assert (out_dir / "cad_classifier.joblib").exists()


def test_todo6_spaceclaim_script_generation() -> None:
    grouped = {
        "BOLT": ["Solid_0001", "Part_0005"],
        "PIPE": ["Body_0002"],
        "BRACKET": ["Solid_0003"],
    }
    script = generate_spaceclaim_script(grouped, del_group=["PIPE"])

    assert "# Python Script, API Version = V23" in script
    assert "ComponentHelper.CreateNewComponent" in script
    assert "RenameObject.Execute" in script
    assert "ComponentHelper.MoveBodiesToComponent" in script
    assert "Delete.Execute" in script
    assert "Solid_0001" in script
    assert "PIPE" in script
