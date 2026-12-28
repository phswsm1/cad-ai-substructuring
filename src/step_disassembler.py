"""v3 STEP (.step/.stp) Assembly Disassembler & Auto-Folder Organizer.

End-to-end workflow for real assembled CAD files:
  Stage 0 (Disassembly): Load ONE single assembled .step/.stp CAD file via OpenCASCADE
                         (CadQuery), extract every individual B-Rep Solid, and export:
                         - Lossless individual .step part files (openable as .prt in Creo)
                         - Tessellated .stl meshes for geometric AI feature extraction
  Stage 1~2 (v2 AI)    : Run scale-invariant Shape Clustering (D2 PCA + Normals + OBB +
                         Euler) -> Size Sub-clustering (Small / Medium / Large)
  Stage 3 (Organize)   : Copy each individual .step part into auto-named subtitle folders
                         (outputs/disassembled_parts/<GroupCode>_<Shape>_<Size>_<N>pcs/),
                         generate Before/After 3D assembly plot, BOM, SpaceClaim script,
                         and interactive SpaceClaim Local Simulator HTML.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cadquery as cq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from src.geometry_features import load_mesh
from src.spaceclaim_simulator import (
    _make_component_name,
    build_bridge_payload,
    save_spaceclaim_simulator_html,
)
from src.unsupervised_annotator import (
    GroupAnnotation,
    PartRecord,
    generate_annotated_spaceclaim_script,
    run_unsupervised_annotation,
    save_annotated_gallery,
    save_bom_markdown,
    save_clustering_overview_plot,
)


@dataclass
class DisassembledSolidInfo:
    part_id: str
    step_file: str
    stl_file: str
    assembly_centroid_mm: List[float]
    brep_volume_mm3: float
    brep_area_mm2: float
    brep_face_count: int


def _cq_flange(outer_r: float, bore_r: float, thickness: float, n_bolts: int) -> cq.Workplane:
    pcd_r = (outer_r + bore_r) * 0.52
    bolt_r = outer_r * 0.075
    pts = [
        (pcd_r * math.cos(2 * math.pi * k / n_bolts), pcd_r * math.sin(2 * math.pi * k / n_bolts))
        for k in range(n_bolts)
    ]
    return (
        cq.Workplane("XY")
        .circle(outer_r)
        .circle(bore_r)
        .extrude(thickness)
        .faces(">Z")
        .workplane()
        .pushPoints(pts)
        .hole(bolt_r * 2.0)
    )


def _cq_washer(outer_r: float, inner_r: float, thickness: float) -> cq.Workplane:
    return cq.Workplane("XY").circle(outer_r).circle(inner_r).extrude(thickness)


def _cq_pipe(outer_r: float, wall: float, length: float) -> cq.Workplane:
    return cq.Workplane("XY").circle(outer_r).circle(outer_r - wall).extrude(length)


def _cq_u_bracket(base_w: float, leg_h: float, thick: float, depth: float) -> cq.Workplane:
    pts = [
        (0, 0),
        (base_w, 0),
        (base_w, leg_h),
        (base_w - thick, leg_h),
        (base_w - thick, thick),
        (thick, thick),
        (thick, leg_h),
        (0, leg_h),
    ]
    return cq.Workplane("XY").polyline(pts).close().extrude(depth)


def _cq_hex_bolt(shaft_r: float, shaft_len: float) -> cq.Workplane:
    head_d = shaft_r * 3.4
    head_h = shaft_r * 1.15
    head = cq.Workplane("XY").polygon(6, head_d).extrude(head_h)
    shaft = cq.Workplane("XY").circle(shaft_r).extrude(-shaft_len)
    return head.union(shaft)


def _cq_frame(outer_w: float, outer_h: float, beam: float, depth: float) -> cq.Workplane:
    return (
        cq.Workplane("XY")
        .rect(outer_w, outer_h)
        .rect(outer_w - 2 * beam, outer_h - 2 * beam)
        .extrude(depth)
    )


def generate_sample_step_assembly(out_step_path: Path) -> Tuple[Path, int]:
    """Generate ONE realistic assembled multi-part industrial .step file (30 B-Rep solids).

    Includes 6 mechanical part families at multiple physical sizes placed in a
    coherent 3D skid/manifold layout, with intentionally anonymized node names.
    """
    out_step_path.parent.mkdir(parents=True, exist_ok=True)
    asm = cq.Assembly(name="Industrial_Skid_Assembly")
    idx = 1

    def add_part(wp: cq.Workplane, loc: Tuple[float, float, float], rot: Tuple[float, float, float] = (0, 0, 0)) -> None:
        nonlocal idx
        rx, ry, rz = rot
        location = (
            cq.Location(cq.Vector(*loc))
            * cq.Location(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), rx)
            * cq.Location(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), ry)
            * cq.Location(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), rz)
        )
        asm.add(wp, name=f"ASM_Node_{idx:03d}", loc=location)
        idx += 1

    # 1. Structural Base Frames (1 Large + 2 Small sub-frames) -> 3 pcs
    add_part(_cq_frame(340, 220, 22, 24), (0, 0, 0))
    add_part(_cq_frame(160, 120, 15, 16), (-85, 0, 32))
    add_part(_cq_frame(155, 115, 15, 16), (85, 0, 32))

    # 2. Multi-Hole Pipe Flanges (2 Large 6-bolt + 2 Small 4-bolt) -> 4 pcs
    add_part(_cq_flange(68, 28, 16, 6), (-110, 0, 115), (0, 90, 0))
    add_part(_cq_flange(70, 29, 16, 6), (110, 0, 115), (0, 90, 0))
    add_part(_cq_flange(38, 16, 10, 4), (-35, 75, 105), (90, 0, 0))
    add_part(_cq_flange(36, 15, 10, 4), (35, 75, 105), (90, 0, 0))

    # 3. Hollow Pipes (2 Long Large + 2 Short Small) -> 4 pcs
    add_part(_cq_pipe(28, 5.0, 200), (-92, 0, 115), (0, 90, 0))
    add_part(_cq_pipe(26, 4.5, 185), (-90, -58, 115), (0, 90, 0))
    add_part(_cq_pipe(14, 2.8, 95), (-35, 86, 105), (-90, 0, 0))
    add_part(_cq_pipe(13, 2.6, 90), (35, 86, 105), (-90, 0, 0))

    # 4. U-Channel Support Brackets (3 Large + 3 Small) -> 6 pcs
    for x in (-90, 0, 90):
        add_part(_cq_u_bracket(84, 62, 8, 52), (x - 42, -30, 52), (0, 0, 0))
    for x in (-65, 0, 65):
        add_part(_cq_u_bracket(44, 34, 5, 28), (x - 22, 48, 52), (0, 0, 0))

    # 5. Thin Flat Washers (4 Large + 5 Small) -> 9 pcs
    for k, x in enumerate((-120, -40, 40, 120)):
        add_part(_cq_washer(24, 11, 2.2), (x, -85, 28 + k * 0.5))
    for k, x in enumerate((-100, -50, 0, 50, 100)):
        add_part(_cq_washer(11, 5.2, 1.5), (x, 85, 28))

    # 6. Hex Bolts (2 Large + 4 Small) -> 6 pcs
    add_part(_cq_hex_bolt(8.5, 58), (-135, -85, 65), (0, 0, 15))
    add_part(_cq_hex_bolt(8.0, 54), (135, -85, 65), (0, 0, 45))
    for x in (-90, -30, 30, 90):
        add_part(_cq_hex_bolt(4.2, 26), (x, -95, 50), (15, 0, 0))

    asm.export(str(out_step_path))
    return out_step_path, idx - 1


def disassemble_step_assembly(
    step_path: Path,
    work_dir: Path,
) -> Tuple[Path, Path, List[DisassembledSolidInfo]]:
    """Disassemble a single .step/.stp CAD assembly into individual .step & .stl part files."""
    if not step_path.exists():
        raise FileNotFoundError(f"STEP file not found: {step_path}")

    step_parts_dir = work_dir / "parts_step"
    stl_parts_dir = work_dir / "parts_stl"
    for d in (step_parts_dir, stl_parts_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    imported = cq.importers.importStep(str(step_path))
    solids = imported.solids().vals()
    if not solids:
        raise ValueError(f"No 3D Solid bodies found inside STEP file: {step_path}")

    infos: List[DisassembledSolidInfo] = []
    for i, solid in enumerate(solids, start=1):
        part_id = f"Part_{i:04d}"
        out_step = step_parts_dir / f"{part_id}.step"
        out_stl = stl_parts_dir / f"{part_id}.stl"

        # 1) Lossless B-Rep individual .step export (openable directly in Creo / SpaceClaim)
        cq.exporters.export(solid, str(out_step))
        # 2) Tessellated .stl mesh export for v2 AI geometry engine
        cq.exporters.export(solid, str(out_stl), tolerance=0.15, angularTolerance=0.2)

        c = solid.Center()
        infos.append(
            DisassembledSolidInfo(
                part_id=part_id,
                step_file=str(out_step),
                stl_file=str(out_stl),
                assembly_centroid_mm=[round(float(c.x), 2), round(float(c.y), 2), round(float(c.z), 2)],
                brep_volume_mm3=round(float(solid.Volume()), 2),
                brep_area_mm2=round(float(solid.Area()), 2),
                brep_face_count=len(solid.Faces()),
            )
        )

    return step_parts_dir, stl_parts_dir, infos


def organize_step_parts_into_subfolders(
    step_parts_dir: Path,
    annotations: List[GroupAnnotation],
    organized_root: Path,
) -> Dict[str, List[str]]:
    """Copy each disassembled lossless .step part into its AI-annotated subtitle folder."""
    if organized_root.exists():
        shutil.rmtree(organized_root)
    organized_root.mkdir(parents=True, exist_ok=True)

    folder_manifest: Dict[str, List[str]] = {}
    for ann in annotations:
        folder_name = _make_component_name(ann)
        target_dir = organized_root / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)

        copied: List[str] = []
        for stl_name in ann.members:
            stem = Path(stl_name).stem
            src_step = step_parts_dir / f"{stem}.step"
            if src_step.exists():
                dst_step = target_dir / src_step.name
                shutil.copy2(src_step, dst_step)
                copied.append(dst_step.name)

        # Write a small README/annotation note inside each subtitle folder
        note_path = target_dir / "_ANNOTATION.txt"
        note_path.write_text(
            f"Subtitle   : {ann.subtitle}\n"
            f"Annotation : {ann.annotation}\n"
            f"Parts ({len(copied)}): {', '.join(copied)}\n",
            encoding="utf-8",
        )
        folder_manifest[folder_name] = copied

    return folder_manifest


def save_before_after_assembly_plot(
    stl_parts_dir: Path,
    records: List[PartRecord],
    annotations: List[GroupAnnotation],
    out_path: Path,
) -> None:
    """Render 3D assembled view: (Left) Raw Unsorted STEP Assembly, (Right) AI Color-Grouped Assembly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab10")

    file_to_shape: Dict[str, int] = {r.filename: r.shape_cluster_id for r in records}
    id_to_desc = {a.shape_cluster_id: a.shape_descriptor.split("(")[0].strip() for a in annotations}

    meshes_with_id = []
    all_pts = []
    for rec in records:
        m = load_mesh(stl_parts_dir / rec.filename)
        meshes_with_id.append((m, file_to_shape[rec.filename]))
        all_pts.append(m.vertices)

    stacked = np.vstack(all_pts)
    center = np.mean(stacked, axis=0)
    max_span = max(float(np.max(np.abs(stacked - center))), 1.0) * 1.08

    fig = plt.figure(figsize=(14, 6.2))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    for m, sid in meshes_with_id:
        v = m.vertices - center
        f = m.faces
        p1 = Poly3DCollection(v[f], alpha=0.88, facecolor="#94a3b8", edgecolor="#334155", linewidths=0.15)
        ax1.add_collection3d(p1)

        color = cmap((sid - 1) % 10)
        p2 = Poly3DCollection(v[f], alpha=0.90, facecolor=color, edgecolor="#0f172a", linewidths=0.15)
        ax2.add_collection3d(p2)

    for ax, title in [
        (ax1, f"BEFORE: Raw Single .STEP Assembly ({len(records)} Unsorted Solids)"),
        (ax2, f"AFTER: AI Disassembled & Auto-Grouped ({len(id_to_desc)} Shapes / {len(annotations)} Subgroups)"),
    ]:
        ax.set_xlim(-max_span, max_span)
        ax.set_ylim(-max_span, max_span)
        ax.set_zlim(-max_span, max_span)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=26, azim=-52)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_axis_off()

    # Legend on right panel
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", label=f"G{sid}: {name}", markerfacecolor=cmap((sid - 1) % 10), markersize=9)
        for sid, name in sorted(id_to_desc.items())
    ]
    ax2.legend(handles=handles, loc="lower left", fontsize=8.5, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_step_assembly_pipeline(
    step_path: Path,
    output_dir: Path,
    docs_dir: Path,
    feature_mode: str = "v2",
    n_shape_clusters: Optional[int] = None,
) -> Tuple[Dict[str, float], Path, Path]:
    """Full v3 pipeline: Single .STEP Assembly -> Individual .STEP parts -> AI Subtitle Folders."""
    work_dir = output_dir / "step_workspace"
    organized_root = output_dir / "disassembled_parts"
    docs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 0] Disassembling STEP assembly: {step_path}")
    step_parts_dir, stl_parts_dir, solid_infos = disassemble_step_assembly(step_path, work_dir)
    print(f"          Extracted {len(solid_infos)} lossless .step solids + .stl meshes.")

    print("[Stage 1~2] Running v2 Unsupervised Shape & Size Clustering...")
    records, annotations, metrics, X_shape_scaled = run_unsupervised_annotation(
        stl_parts_dir,
        n_shape_clusters=n_shape_clusters,
        feature_mode=feature_mode,
    )

    print(f"[Stage 3] Organizing individual .step files into subtitle folders at: {organized_root}")
    folder_manifest = organize_step_parts_into_subfolders(step_parts_dir, annotations, organized_root)

    # Save reports, scripts, and visual plots
    payload = build_bridge_payload(annotations, metrics)
    payload["source_step"] = str(step_path)
    payload["solid_metadata"] = [asdict(s) for s in solid_infos]
    payload["organized_folders"] = folder_manifest
    (output_dir / "step_disassembly_result.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_bom_markdown(annotations, metrics, organized_root / "DISASSEMBLY_BOM.md")
    (output_dir / "annotated_spaceclaim_script.py").write_text(
        generate_annotated_spaceclaim_script(annotations), encoding="utf-8"
    )

    save_before_after_assembly_plot(
        stl_parts_dir, records, annotations, docs_dir / "step_disassembly_result.png"
    )
    save_clustering_overview_plot(
        records, annotations, X_shape_scaled, docs_dir / "step_clustering_overview.png"
    )
    save_annotated_gallery(
        stl_parts_dir, annotations, docs_dir / "step_annotated_gallery.png"
    )

    sim_html = output_dir / "spaceclaim_sim_viewer.html"
    save_spaceclaim_simulator_html(
        stl_parts_dir,
        records,
        annotations,
        metrics,
        sim_html,
        assembly_title=f"{step_path.name} (Disassembled .STEP -> AI Subtitle Folders)",
    )
    return metrics, organized_root, sim_html


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    sample_step = project_root / "data" / "sample_industrial_assembly.step"
    if not sample_step.exists():
        path, count = generate_sample_step_assembly(sample_step)
        print(f"Created sample STEP assembly ({count} solids): {path}")

    metrics, organized_dir, viewer = run_step_assembly_pipeline(
        sample_step,
        project_root / "outputs",
        project_root / "docs",
    )
    print("\n=== v3 STEP Disassembly Summary ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"Organized .step folders : {organized_dir}")
    print(f"Interactive 3D simulator: {viewer}")
