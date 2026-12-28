"""Universal CAD importer & complex mechanical assembly generator (v2).

Capabilities:
1. Universal import: Loads individual .stl/.obj/.ply files from any folder OR
   splits a single multi-body assembly mesh into separate body files.
2. Complex CAD test suite: Generates 6 realistic industrial part families not
   present in v1 (Washer, Multi-Hole Flange, U-Channel Bracket, 90-deg Elbow Pipe,
   Toothed Spur Gear, T-Valve Body), with random 3D rotations, size tiers,
   anonymized names, and optional non-watertight mesh damage to test robustness.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon

from src.cad_generator import _random_rotation_matrix, _regular_polygon_pts

COMPLEX_CATEGORIES = [
    "Washer",
    "Flange",
    "U_Bracket",
    "Elbow_Pipe",
    "Spur_Gear",
    "T_Valve",
]


def make_washer(rng: np.random.Generator) -> trimesh.Trimesh:
    """Thin circular flat washer (genus=1, very flat)."""
    inner_r = rng.uniform(5.0, 16.0)
    outer_r = inner_r * rng.uniform(1.8, 2.4)
    thickness = rng.uniform(1.2, 3.0)

    outer = _regular_polygon_pts(32, outer_r)
    hole = _regular_polygon_pts(28, inner_r)[::-1]
    poly = Polygon(outer, [hole])
    mesh = trimesh.creation.extrude_polygon(poly, height=thickness)
    mesh.apply_translation(-mesh.center_mass)
    return mesh


def make_flange(rng: np.random.Generator) -> trimesh.Trimesh:
    """Circular pipe flange with central bore and 4~6 perimeter bolt holes."""
    outer_r = rng.uniform(45.0, 105.0)
    bore_r = outer_r * rng.uniform(0.32, 0.48)
    thickness = outer_r * rng.uniform(0.14, 0.24)
    n_bolts = int(rng.choice([4, 6]))
    pcd_r = (outer_r + bore_r) * 0.52
    bolt_r = outer_r * rng.uniform(0.065, 0.09)

    outer = Point(0, 0).buffer(outer_r, quad_segs=16)
    shape = outer.difference(Point(0, 0).buffer(bore_r, quad_segs=12))
    for k in range(n_bolts):
        ang = 2.0 * math.pi * k / n_bolts
        bx, by = pcd_r * math.cos(ang), pcd_r * math.sin(ang)
        shape = shape.difference(Point(bx, by).buffer(bolt_r, quad_segs=8))

    mesh = trimesh.creation.extrude_polygon(shape, height=thickness)
    mesh.apply_translation(-mesh.center_mass)
    return mesh


def make_u_bracket(rng: np.random.Generator) -> trimesh.Trimesh:
    """U-channel structural mounting bracket (deep concave profile, flat faces)."""
    base_w = rng.uniform(55.0, 130.0)
    leg_h = rng.uniform(40.0, 95.0)
    thick = rng.uniform(5.0, 11.0)
    depth = rng.uniform(35.0, 85.0)

    pts = [
        (0.0, 0.0),
        (base_w, 0.0),
        (base_w, leg_h),
        (base_w - thick, leg_h),
        (base_w - thick, thick),
        (thick, thick),
        (thick, leg_h),
        (0.0, leg_h),
    ]
    poly = Polygon(pts)
    mesh = trimesh.creation.extrude_polygon(poly, height=depth)
    mesh.apply_translation(-mesh.center_mass)
    return mesh


def make_elbow_pipe(rng: np.random.Generator) -> trimesh.Trimesh:
    """90-degree curved pipe elbow built by sweeping a circular ring along an arc."""
    outer_r = rng.uniform(12.0, 30.0)
    wall = outer_r * rng.uniform(0.14, 0.24)
    inner_r = outer_r - wall
    bend_r = outer_r * rng.uniform(2.6, 4.2)

    n_arc = 18
    n_ring = 20
    angles_arc = np.linspace(0.0, math.pi / 2.0, n_arc)
    angles_ring = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)

    verts: List[List[float]] = []
    faces: List[List[int]] = []

    def add_ring(theta: float, radius: float) -> int:
        start_idx = len(verts)
        ct, st = math.cos(theta), math.sin(theta)
        for phi in angles_ring:
            cp, sp = math.cos(phi), math.sin(phi)
            r_local = bend_r + radius * cp
            x = r_local * ct
            y = r_local * st
            z = radius * sp
            verts.append([x, y, z])
        return start_idx

    outer_rings = [add_ring(t, outer_r) for t in angles_arc]
    inner_rings = [add_ring(t, inner_r) for t in angles_arc]

    # Connect outer wall
    for i in range(n_arc - 1):
        r0, r1 = outer_rings[i], outer_rings[i + 1]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])

    # Connect inner wall (reversed winding)
    for i in range(n_arc - 1):
        r0, r1 = inner_rings[i], inner_rings[i + 1]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append([r0 + j, r1 + jn, r1 + j])
            faces.append([r0 + j, r0 + jn, r1 + jn])

    # Connect start and end annular caps
    for cap_idx, flip in [(0, True), (n_arc - 1, False)]:
        ro, ri = outer_rings[cap_idx], inner_rings[cap_idx]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            if flip:
                faces.append([ro + j, ro + jn, ri + jn])
                faces.append([ro + j, ri + jn, ri + j])
            else:
                faces.append([ro + j, ri + jn, ro + jn])
                faces.append([ro + j, ri + j, ri + jn])

    mesh = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    trimesh.repair.fix_normals(mesh)
    mesh.apply_translation(-mesh.centroid)
    return mesh


def make_spur_gear(rng: np.random.Generator) -> trimesh.Trimesh:
    """Toothed spur gear with central shaft bore (periodic radial teeth profile)."""
    n_teeth = int(rng.integers(12, 22))
    pitch_r = rng.uniform(22.0, 62.0)
    addendum = pitch_r * rng.uniform(0.08, 0.13)
    dedendum = pitch_r * rng.uniform(0.08, 0.12)
    bore_r = pitch_r * rng.uniform(0.24, 0.38)
    face_w = pitch_r * rng.uniform(0.22, 0.42)

    pts: List[Tuple[float, float]] = []
    step = 2.0 * math.pi / n_teeth
    r_out = pitch_r + addendum
    r_in = pitch_r - dedendum

    for k in range(n_teeth):
        a0 = k * step
        for frac, rad in [
            (0.00, r_in),
            (0.18, r_in),
            (0.28, r_out),
            (0.55, r_out),
            (0.65, r_in),
        ]:
            ang = a0 + frac * step
            pts.append((rad * math.cos(ang), rad * math.sin(ang)))

    bore = _regular_polygon_pts(20, bore_r)[::-1]
    poly = Polygon(pts, [bore])
    mesh = trimesh.creation.extrude_polygon(poly, height=face_w)
    mesh.apply_translation(-mesh.center_mass)
    return mesh


def make_t_valve(rng: np.random.Generator) -> trimesh.Trimesh:
    """T-junction valve body combining main cylindrical body, side port, and end flanges."""
    main_r = rng.uniform(16.0, 38.0)
    main_len = main_r * rng.uniform(4.2, 6.2)
    branch_r = main_r * rng.uniform(0.75, 0.95)
    branch_len = main_r * rng.uniform(2.2, 3.2)
    flange_r = main_r * 1.45
    flange_t = main_r * 0.35

    main_cyl = trimesh.creation.cylinder(radius=main_r, height=main_len, sections=24)
    rot_x = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0])
    branch_cyl = trimesh.creation.cylinder(radius=branch_r, height=branch_len, sections=24)
    branch_cyl.apply_transform(rot_x)
    branch_cyl.apply_translation([0.0, branch_len / 2.0, 0.0])

    flange_top = trimesh.creation.cylinder(radius=flange_r, height=flange_t, sections=24)
    flange_top.apply_translation([0.0, 0.0, main_len / 2.0 - flange_t / 2.0])
    flange_bot = trimesh.creation.cylinder(radius=flange_r, height=flange_t, sections=24)
    flange_bot.apply_translation([0.0, 0.0, -main_len / 2.0 + flange_t / 2.0])

    mesh = trimesh.util.concatenate([main_cyl, branch_cyl, flange_top, flange_bot])
    mesh.apply_translation(-mesh.centroid)
    return mesh


COMPLEX_BUILDERS = {
    "Washer": make_washer,
    "Flange": make_flange,
    "U_Bracket": make_u_bracket,
    "Elbow_Pipe": make_elbow_pipe,
    "Spur_Gear": make_spur_gear,
    "T_Valve": make_t_valve,
}


def generate_complex_dataset(
    output_dir: Path,
    samples_per_class: int = 25,
    seed: int = 2026,
    non_watertight_ratio: float = 0.15,
) -> Path:
    """Generate a complex, messy CAD dataset with unseen industrial shapes & mesh defects."""
    rng = np.random.default_rng(seed)
    mesh_dir = output_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale STL files if regenerating
    for old in mesh_dir.glob("*.stl"):
        old.unlink()

    labels: List[str] = []
    for cat in COMPLEX_CATEGORIES:
        labels.extend([cat] * samples_per_class)
    rng.shuffle(labels)

    rows: List[Dict[str, str]] = []
    for idx, label in enumerate(labels, start=1):
        mesh = COMPLEX_BUILDERS[label](rng)
        mesh.apply_transform(_random_rotation_matrix(rng))

        # Optionally remove 1-2 faces to simulate real-world non-watertight STEP/STL exports
        damaged = False
        if rng.random() < non_watertight_ratio and len(mesh.faces) > 20:
            keep_mask = np.ones(len(mesh.faces), dtype=bool)
            drop_idx = rng.choice(len(mesh.faces), size=min(2, len(mesh.faces) // 20), replace=False)
            keep_mask[drop_idx] = False
            mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[keep_mask], process=False)
            damaged = True

        prefix = rng.choice(["CAD_Body", "ASM_Solid", "StepPart", "Imported_Geo", "Unknown"])
        filename = f"{prefix}_{idx:04d}.stl"
        mesh.export(mesh_dir / filename)

        rows.append({
            "filename": filename,
            "relative_path": f"meshes/{filename}",
            "label": label,
            "damaged_mesh": str(damaged),
        })

    csv_path = output_dir / "metadata.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "relative_path", "label", "damaged_mesh"]
        )
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def import_cad_source(input_path: Path, staging_dir: Path) -> Path:
    """Normalize any supported CAD input (folder of meshes or single multi-body mesh) into STL folder.

    Supported inputs:
    - Directory containing .stl / .obj / .ply files (returned directly if all .stl,
      or converted into staging_dir).
    - Single multi-body .stl / .obj / .ply assembly file (auto-split into individual .stl bodies).
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input CAD path does not exist: {input_path}")

    if input_path.is_dir():
        stl_files = list(input_path.glob("*.stl"))
        other_meshes = list(input_path.glob("*.obj")) + list(input_path.glob("*.ply"))
        if stl_files and not other_meshes:
            return input_path
        if not stl_files and not other_meshes:
            raise FileNotFoundError(
                f"No .stl/.obj/.ply mesh files found in {input_path}. "
                "For .scdoc files, run spaceclaim/run_ai_substructuring_bridge.py in SpaceClaim."
            )
        staging_dir.mkdir(parents=True, exist_ok=True)
        for f in stl_files + other_meshes:
            m = trimesh.load(f, force="mesh")
            if isinstance(m, trimesh.Scene):
                m = trimesh.util.concatenate(list(m.geometry.values()))
            m.export(staging_dir / f"{f.stem}.stl")
        return staging_dir

    # Single assembly file -> split disconnected components into individual STL bodies
    loaded = trimesh.load(input_path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        bodies = list(loaded.geometry.values())
    else:
        bodies = loaded.split(only_watertight=False)
        if not bodies:
            bodies = [loaded]

    staging_dir.mkdir(parents=True, exist_ok=True)
    for old in staging_dir.glob("*.stl"):
        old.unlink()
    for i, body in enumerate(bodies, start=1):
        body.export(staging_dir / f"{input_path.stem}_Body_{i:04d}.stl")
    return staging_dir


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    out = project_root / "data" / "complex_cad_dataset"
    csv_file = generate_complex_dataset(out, samples_per_class=25, seed=2026)
    print(f"Generated complex CAD dataset at: {csv_file}")
