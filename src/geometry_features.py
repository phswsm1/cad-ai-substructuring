"""3D CAD geometric feature extraction module (Hands-on Challenge: TODO 1 ~ 3).

Extracts scale- and rotation-invariant mechanical & topological descriptors
from 3D STL meshes so an AI classifier can identify parts even when CAD body
names are missing or corrupted (e.g., 'Solid_0042.stl').
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

FEATURE_NAMES: List[str] = [
    "log_volume",
    "log_area",
    "obb_ratio_max_mid",
    "obb_ratio_mid_min",
    "obb_ratio_max_min",
    "solidity",
    "sphericity",
    "inertia_ratio_min_max",
    "inertia_ratio_mid_max",
    "euler_number",
]

_EPS = 1e-9


def load_mesh(filepath: Path) -> trimesh.Trimesh:
    """Load an STL mesh and ensure it is a single Trimesh object."""
    loaded = trimesh.load(filepath, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    return loaded


def get_principal_extents(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return rotation-invariant sorted extents [d_max, d_mid, d_min] along principal inertia axes."""
    aligned = mesh.copy()
    aligned.apply_transform(mesh.principal_inertia_transform)
    return np.sort(np.asarray(aligned.extents, dtype=np.float64))[::-1]


def compute_obb_ratios(mesh: trimesh.Trimesh) -> Tuple[float, float, float]:
    """Compute rotation-invariant Principal-Axis Bounding Box aspect ratios.

    Returns:
        (ratio_max_mid, ratio_mid_min, ratio_max_min)
        where d_max >= d_mid >= d_min are the sorted edge lengths in the
        body's principal inertia frame.
    """
    extents = get_principal_extents(mesh)
    d_max = max(float(extents[0]), _EPS)
    d_mid = max(float(extents[1]), _EPS)
    d_min = max(float(extents[2]), _EPS)
    return (float(d_max / d_mid), float(d_mid / d_min), float(d_max / d_min))


def compute_shape_compactness(mesh: trimesh.Trimesh) -> Tuple[float, float]:
    """Compute Solidity and Sphericity of a 3D mesh.

    - Solidity = Volume / ConvexHull_Volume
      (Convex shapes like Tank ~ 1.0; concave L-brackets or hollow pipes < 0.6)
    - Sphericity = (pi^(1/3) * (6 * Volume)^(2/3)) / Surface_Area
      (1.0 for a perfect sphere; lower for thin/elongated/hollow parts)
    """
    volume = abs(float(mesh.volume))
    area = max(float(mesh.area), _EPS)
    hull_vol = max(abs(float(mesh.convex_hull.volume)), _EPS)
    solidity = volume / hull_vol
    sphericity = (math.pi ** (1.0 / 3.0) * (6.0 * volume) ** (2.0 / 3.0)) / area
    return (float(solidity), float(sphericity))


def compute_inertia_and_topology(mesh: trimesh.Trimesh) -> Tuple[float, float, float]:
    """Compute principal moment-of-inertia ratios and Euler characteristic.

    - Principal inertia ratios describe mass distribution along principal axes
      independently of rotation or uniform scale.
    - Euler number (V - E + F = 2 - 2*genus for a single watertight shell)
      separates parts with through-holes (Nut, Pipe, Frame -> 0) from solid parts
      (Bracket, Tank -> 2) or multi-shell parts (Bolt -> 4).
    """
    inertia = np.sort(
        np.abs(np.asarray(mesh.principal_inertia_components, dtype=np.float64))
    )[::-1]
    i_max = max(float(inertia[0]), _EPS)
    ratio_min_max = float(inertia[2]) / i_max
    ratio_mid_max = float(inertia[1]) / i_max
    euler = float(mesh.euler_number)
    return (ratio_min_max, ratio_mid_max, euler)


def extract_features(mesh: trimesh.Trimesh) -> np.ndarray:
    """Extract the 10-dimensional geometric feature vector for one mesh."""
    volume = max(abs(float(mesh.volume)), _EPS)
    area = max(float(mesh.area), _EPS)
    log_volume = math.log10(volume)
    log_area = math.log10(area)

    r_max_mid, r_mid_min, r_max_min = compute_obb_ratios(mesh)
    solidity, sphericity = compute_shape_compactness(mesh)
    inertia_min_max, inertia_mid_max, euler = compute_inertia_and_topology(mesh)

    return np.array(
        [
            log_volume,
            log_area,
            r_max_mid,
            r_mid_min,
            r_max_min,
            solidity,
            sphericity,
            inertia_min_max,
            inertia_mid_max,
            euler,
        ],
        dtype=np.float64,
    )


def extract_dataset_features(
    dataset_dir: Path, rows: List[Dict[str, str]]
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract features for all rows listed in metadata.csv."""
    features: List[np.ndarray] = []
    labels: List[str] = []
    filenames: List[str] = []

    for row in rows:
        mesh_path = dataset_dir / row["relative_path"]
        mesh = load_mesh(mesh_path)
        features.append(extract_features(mesh))
        labels.append(row["label"])
        filenames.append(row["filename"])

    return np.vstack(features), np.array(labels), filenames
