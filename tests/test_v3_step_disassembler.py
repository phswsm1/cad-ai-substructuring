"""End-to-end tests for v3 STEP (.step) assembly disassembly and auto-folder organization."""

from __future__ import annotations

from pathlib import Path

from src.step_disassembler import (
    disassemble_step_assembly,
    generate_sample_step_assembly,
    run_step_assembly_pipeline,
)


def test_step_assembly_disassembly_and_folder_organization(tmp_path: Path) -> None:
    step_file = tmp_path / "test_assembly.step"
    _, expected_count = generate_sample_step_assembly(step_file)
    assert step_file.exists()
    assert expected_count == 32

    out_dir = tmp_path / "outputs"
    docs_dir = tmp_path / "docs"
    metrics, organized_root, sim_html = run_step_assembly_pipeline(
        step_file, out_dir, docs_dir, feature_mode="v2"
    )

    assert metrics["total_parts"] == expected_count
    assert metrics["discovered_shape_clusters"] >= 5
    assert sim_html.exists()
    assert (docs_dir / "step_disassembly_result.png").exists()
    assert (organized_root / "DISASSEMBLY_BOM.md").exists()

    # Verify every single solid was preserved 1-to-1 as a lossless .step file inside a subtitle folder
    exported_steps = list(organized_root.rglob("*.step"))
    assert len(exported_steps) == expected_count

    subfolders = [p for p in organized_root.iterdir() if p.is_dir()]
    assert len(subfolders) == metrics["total_annotated_subgroups"]
    for folder in subfolders:
        assert (folder / "_ANNOTATION.txt").exists()
        assert len(list(folder.glob("*.step"))) >= 1
