"""Tests for v2 complex CAD features, non-watertight resilience, and SpaceClaim simulator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from src.cad_importer import (
    COMPLEX_BUILDERS,
    generate_complex_dataset,
    import_cad_source,
)
from src.geometry_features import V2_FEATURE_NAMES, extract_features_v2
from src.spaceclaim_simulator import (
    build_bridge_payload,
    run_local_simulation,
    run_v1_vs_v2_ablation,
)
from src.unsupervised_annotator import run_unsupervised_annotation


def test_v2_features_on_damaged_non_watertight_mesh() -> None:
    rng = np.random.default_rng(101)
    gear = COMPLEX_BUILDERS["Spur_Gear"](rng)
    # Deliberately drop 2 faces to make mesh non-watertight
    damaged = trimesh.Trimesh(vertices=gear.vertices, faces=gear.faces[2:], process=False)
    assert not damaged.is_watertight

    feat = extract_features_v2(damaged)
    assert feat.shape == (len(V2_FEATURE_NAMES),)
    assert np.all(np.isfinite(feat))
    assert feat[-1] == 0.0  # was_watertight flag is 0


def test_multibody_stl_import_splitting(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    m1 = COMPLEX_BUILDERS["Washer"](rng)
    m2 = COMPLEX_BUILDERS["U_Bracket"](rng)
    m2.apply_translation([300.0, 0.0, 0.0])
    combined = trimesh.util.concatenate([m1, m2])

    asm_path = tmp_path / "combined_assembly.stl"
    combined.export(asm_path)

    staged = import_cad_source(asm_path, tmp_path / "staged")
    split_files = sorted(staged.glob("*.stl"))
    assert len(split_files) == 2


def test_complex_v2_simulator_and_ablation(tmp_path: Path) -> None:
    ds_dir = tmp_path / "complex_ds"
    generate_complex_dataset(ds_dir, samples_per_class=8, seed=77, non_watertight_ratio=0.15)

    out_dir = tmp_path / "outputs"
    docs_dir = tmp_path / "docs"
    metrics, sim_html = run_local_simulation(
        ds_dir / "meshes", out_dir, docs_dir, feature_mode="v2"
    )

    assert metrics["total_parts"] == 48
    assert metrics["discovered_shape_clusters"] >= 5
    assert sim_html.exists()
    assert (out_dir / "bridge_result.json").exists()
    assert (docs_dir / "complex_clustering_overview.png").exists()
    assert (docs_dir / "complex_annotated_gallery.png").exists()

    payload = json.loads((out_dir / "bridge_result.json").read_text(encoding="utf-8"))
    assert sum(g["count"] for g in payload["groups"]) == 48
    assert all("spaceclaim_component" in g for g in payload["groups"])

    ablation = run_v1_vs_v2_ablation(ds_dir, [out_dir / "ablation.png"])
    assert (out_dir / "ablation.png").exists()
    assert ablation["v2"]["purity"] >= 0.80
