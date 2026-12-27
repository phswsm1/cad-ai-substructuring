"""Procedural 3D CAD mesh (.stl) generator for AI substructuring practice.

Generates watertight 3D mechanical parts across 6 categories inspired by
ANSYS SpaceClaim substructuring workflows:
- Bolt
- Nut
- Pipe
- Bracket
- Frame
- Tank

Each generated mesh is randomly rotated in 3D space and optionally assigned an
anonymized filename (e.g., Solid_0001.stl) to simulate real-world messy CAD
assemblies where rule-based name matching fails.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh
from shapely.geometry import Polygon

CATEGORIES = ["Bolt", "Nut", "Pipe", "Bracket", "Frame", "Tank"]


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Return a uniform random 4x4 3D rotation matrix."""
    u1, u2, u3 = rng.random(3)
    q = np.array([
        math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2),
        math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2),
        math.sqrt(u1) * math.sin(2.0 * math.pi * u3),
        math.sqrt(u1) * math.cos(2.0 * math.pi * u3),
    ])
    x, y, z, w = q
    rot = np.eye(4)
    rot[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return rot


def _regular_polygon_pts(n_sides: int, radius: float) -> List[Tuple[float, float]]:
    angles = np.linspace(0, 2 * math.pi, n_sides, endpoint=False)
    return [(radius * math.cos(a), radius * math.sin(a)) for a in angles]


def make_bolt(rng: np.random.Generator) -> trimesh.Trimesh:
    """Create a hex-head bolt (single watertight solid)."""
    shaft_r = rng.uniform(3.0, 8.0)
    shaft_len = shaft_r * rng.uniform(4.5, 9.0)
    head_r = shaft_r * rng.uniform(1.6, 2.0)
    head_h = shaft_r * rng.uniform(0.9, 1.3)

    head_poly = Polygon(_regular_polygon_pts(6, head_r))
    head = trimesh.creation.extrude_polygon(head_poly, height=head_h)

    shaft = trimesh.creation.cylinder(radius=shaft_r, height=shaft_len, sections=24)
    shaft.apply_translation([0.0, 0.0, -shaft_len / 2.0 + 0.05])

    bolt = trimesh.util.concatenate([head, shaft])
    bolt.apply_translation(-bolt.center_mass)
    return bolt


def make_nut(rng: np.random.Generator) -> trimesh.Trimesh:
    """Create a hex nut with a circular through-hole (genus = 1)."""
    hole_r = rng.uniform(3.0, 8.0)
    outer_r = hole_r * rng.uniform(1.75, 2.2)
    thickness = hole_r * rng.uniform(0.9, 1.4)

    outer = _regular_polygon_pts(6, outer_r)
    hole = _regular_polygon_pts(24, hole_r)[::-1]
    poly = Polygon(outer, [hole])
    nut = trimesh.creation.extrude_polygon(poly, height=thickness)
    nut.apply_translation(-nut.center_mass)
    return nut


def make_pipe(rng: np.random.Generator) -> trimesh.Trimesh:
    """Create a long hollow cylindrical pipe (genus = 1, high aspect ratio)."""
    outer_r = rng.uniform(10.0, 28.0)
    wall = outer_r * rng.uniform(0.10, 0.22)
    inner_r = outer_r - wall
    length = outer_r * rng.uniform(8.0, 18.0)

    outer = _regular_polygon_pts(28, outer_r)
    inner = _regular_polygon_pts(28, inner_r)[::-1]
    poly = Polygon(outer, [inner])
    pipe = trimesh.creation.extrude_polygon(poly, height=length)
    pipe.apply_translation(-pipe.center_mass)
    return pipe


def make_bracket(rng: np.random.Generator) -> trimesh.Trimesh:
    """Create an L-shaped mounting bracket (concave solid, low solidity)."""
    leg_a = rng.uniform(45.0, 110.0)
    leg_b = rng.uniform(40.0, 100.0)
    thickness = rng.uniform(4.0, 10.0)
    width = rng.uniform(25.0, 70.0)

    l_pts = [
        (0.0, 0.0),
        (leg_a, 0.0),
        (leg_a, thickness),
        (thickness, thickness),
        (thickness, leg_b),
        (0.0, leg_b),
    ]
    poly = Polygon(l_pts)
    bracket = trimesh.creation.extrude_polygon(poly, height=width)
    bracket.apply_translation(-bracket.center_mass)
    return bracket


def make_frame(rng: np.random.Generator) -> trimesh.Trimesh:
    """Create a rectangular hollow structural frame (genus = 1, large & open)."""
    outer_w = rng.uniform(140.0, 320.0)
    outer_h = rng.uniform(90.0, 240.0)
    beam = rng.uniform(12.0, 24.0)
    depth = rng.uniform(15.0, 35.0)

    outer = [
        (-outer_w / 2, -outer_h / 2),
        (outer_w / 2, -outer_h / 2),
        (outer_w / 2, outer_h / 2),
        (-outer_w / 2, outer_h / 2),
    ]
    inner = [
        (-outer_w / 2 + beam, -outer_h / 2 + beam),
        (-outer_w / 2 + beam, outer_h / 2 - beam),
        (outer_w / 2 - beam, outer_h / 2 - beam),
        (outer_w / 2 - beam, -outer_h / 2 + beam),
    ]
    poly = Polygon(outer, [inner])
    frame = trimesh.creation.extrude_polygon(poly, height=depth)
    frame.apply_translation(-frame.center_mass)
    return frame


def make_tank(rng: np.random.Generator) -> trimesh.Trimesh:
    """Create a large closed cylindrical tank/vessel (convex, high volume)."""
    radius = rng.uniform(55.0, 120.0)
    height = radius * rng.uniform(1.6, 3.0)
    tank = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
    tank.apply_translation(-tank.center_mass)
    return tank


BUILDERS = {
    "Bolt": make_bolt,
    "Nut": make_nut,
    "Pipe": make_pipe,
    "Bracket": make_bracket,
    "Frame": make_frame,
    "Tank": make_tank,
}


def generate_dataset(
    output_dir: Path,
    samples_per_class: int = 40,
    seed: int = 42,
    corrupt_name_ratio: float = 0.85,
) -> Path:
    """Generate a labeled STL dataset with anonymized/corrupted CAD filenames.

    Returns the path to the generated metadata CSV file.
    """
    rng = np.random.default_rng(seed)
    mesh_dir = output_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    part_idx = 1

    # Build a shuffled list of category labels
    labels = []
    for cat in CATEGORIES:
        labels.extend([cat] * samples_per_class)
    rng.shuffle(labels)

    for label in labels:
        mesh = BUILDERS[label](rng)
        mesh.apply_transform(_random_rotation_matrix(rng))

        # Simulate messy CAD export names vs rare clean names
        if rng.random() < corrupt_name_ratio:
            prefix = rng.choice(["Solid", "Body", "Part", "ASM_Comp", "Imported"])
            filename = f"{prefix}_{part_idx:04d}.stl"
        else:
            filename = f"{label}_{part_idx:04d}.stl"

        filepath = mesh_dir / filename
        mesh.export(filepath)

        rows.append({
            "filename": filename,
            "relative_path": f"meshes/{filename}",
            "label": label,
            "is_corrupted_name": str(not filename.startswith(label)),
        })
        part_idx += 1

    csv_path = output_dir / "metadata.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "relative_path", "label", "is_corrupted_name"]
        )
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "data" / "cad_dataset"
    csv_file = generate_dataset(out_dir, samples_per_class=40, seed=42)
    print(f"Generated CAD dataset metadata at: {csv_file}")
