"""Tests for unsupervised shape/size clustering and automatic CAD annotation."""

from __future__ import annotations

from pathlib import Path

from src.cad_generator import generate_dataset
from src.unsupervised_annotator import (
    generate_annotated_spaceclaim_script,
    run_unsupervised_annotation,
    save_annotated_gallery,
    save_bom_markdown,
    save_clustering_overview_plot,
    save_interactive_html_viewer,
)


def test_unsupervised_shape_and_size_annotation(tmp_path: Path) -> None:
    ds_dir = tmp_path / "cad_dataset"
    generate_dataset(ds_dir, samples_per_class=12, seed=99, corrupt_name_ratio=1.0)
    mesh_dir = ds_dir / "meshes"

    records, annotations, metrics, X_shape_scaled = run_unsupervised_annotation(mesh_dir)

    assert metrics["total_parts"] == 72
    assert metrics["discovered_shape_clusters"] >= 5
    assert metrics["shape_silhouette_score"] >= 0.45
    assert sum(a.count for a in annotations) == 72

    # Every subgroup should have a non-empty subtitle, annotation, and representative file
    for ann in annotations:
        assert ann.group_code.startswith("G")
        assert ann.subtitle
        assert "Avg OBB:" in ann.annotation
        assert (mesh_dir / ann.representative_file).exists()

    # Verify all export artifacts generate cleanly
    out_dir = tmp_path / "outputs"
    save_clustering_overview_plot(records, annotations, X_shape_scaled, out_dir / "overview.png")
    save_annotated_gallery(mesh_dir, annotations, out_dir / "gallery.png")
    save_bom_markdown(annotations, metrics, out_dir / "bom.md")
    save_interactive_html_viewer(mesh_dir, annotations, metrics, out_dir / "viewer.html")
    script = generate_annotated_spaceclaim_script(annotations)

    assert (out_dir / "overview.png").exists()
    assert (out_dir / "gallery.png").exists()
    assert (out_dir / "bom.md").exists()
    assert (out_dir / "viewer.html").exists()
    assert "ComponentHelper.CreateNewComponent" in script
    assert "Apply_Annotated_Substructuring" in script
