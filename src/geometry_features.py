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
from scipy.spatial.distance import pdist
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

D2_BINS = 16
V2_FEATURE_NAMES: List[str] = (
    FEATURE_NAMES
    + [f"d2_bin_{i:02d}" for i in range(D2_BINS)]
    + [
        "axial_planarity",
        "curved_edge_ratio",
        "sharp_edge_ratio",
        "is_watertight_flag",
    ]
)

_EPS = 1e-9


def load_mesh(filepath: Path) -> trimesh.Trimesh:
    """Load an STL mesh and ensure it is a single Trimesh object."""
    loaded = trimesh.load(filepath, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    return loaded


def get_principal_extents(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return rotation-invariant sorted extents [d_max, d_mid, d_min] along principal axes.

    Uses analytic rigid-body principal inertia axes for watertight meshes, and
    gracefully falls back to surface-point PCA for damaged/non-watertight CAD exports.
    """
    if mesh.is_watertight and abs(float(mesh.volume)) > _EPS:
        try:
            aligned = mesh.copy()
            aligned.apply_transform(mesh.principal_inertia_transform)
            ext = np.sort(np.asarray(aligned.extents, dtype=np.float64))[::-1]
            if np.all(np.isfinite(ext)) and ext[0] > _EPS:
                return ext
        except Exception:
            pass

    # Fallback: PCA on vertices/surface points (robust on open/non-watertight shells)
    pts = np.asarray(mesh.vertices, dtype=np.float64)
    centered = pts - np.mean(pts, axis=0)
    cov = np.cov(centered.T)
    _, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    ext = np.sort(np.ptp(proj, axis=0))[::-1]
    return np.maximum(ext, _EPS)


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


def _safe_repaired_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Attempt light hole filling on non-watertight CAD exports without mutating input."""
    if mesh.is_watertight:
        return mesh
    repaired = mesh.copy()
    try:
        trimesh.repair.fill_holes(repaired)
        trimesh.repair.fix_normals(repaired)
    except Exception:
        pass
    return repaired


def compute_d2_shape_distribution(
    mesh: trimesh.Trimesh,
    n_points: int = 384,
    n_bins: int = D2_BINS,
    seed: int = 42,
) -> np.ndarray:
    """Compute Osada's D2 Shape Distribution (normalized pairwise surface distance histogram).

    Fully invariant to 3D rotation, translation, scale, and resilient to missing/open faces,
    making it ideal for complex industrial shapes (gears, elbows, valves, flanges).
    """
    pts, _ = trimesh.sample.sample_surface(mesh, n_points, seed=seed)
    dists = pdist(pts)
    max_d = max(float(np.max(dists)), _EPS)
    norm_dists = dists / max_d
    hist, _ = np.histogram(norm_dists, bins=n_bins, range=(0.0, 1.0), density=False)
    total = max(float(np.sum(hist)), 1.0)
    return (hist / total).astype(np.float64)


def compute_normal_descriptors(mesh: trimesh.Trimesh) -> Tuple[float, float, float]:
    """Compute surface-normal planarity & dihedral edge curvature descriptors.

    Returns:
        (axial_planarity, curved_edge_ratio, sharp_edge_ratio)
        - axial_planarity: surface area fraction aligned with principal axes
          (high for brackets/frames/plates, low for pipes/gears/elbows)
        - curved_edge_ratio: fraction of smooth curved adjacent face pairs (~1~43 deg)
        - sharp_edge_ratio: fraction of sharp corner edges (>= 43 deg)
    """
    aligned = mesh.copy()
    try:
        if mesh.is_watertight and abs(float(mesh.volume)) > _EPS:
            aligned.apply_transform(mesh.principal_inertia_transform)
        else:
            pts = np.asarray(mesh.vertices, dtype=np.float64)
            centered = pts - np.mean(pts, axis=0)
            _, eigvecs = np.linalg.eigh(np.cov(centered.T))
            rot = np.eye(4)
            rot[:3, :3] = eigvecs.T
            aligned.apply_transform(rot)
    except Exception:
        pass

    normals = np.asarray(aligned.face_normals, dtype=np.float64)
    areas = np.asarray(aligned.area_faces, dtype=np.float64)
    total_area = max(float(np.sum(areas)), _EPS)
    if len(normals) > 0:
        max_axis_align = np.max(np.abs(normals), axis=1)
        axial_planarity = float(np.sum(areas[max_axis_align >= 0.95]) / total_area)
    else:
        axial_planarity = 0.0

    angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
    if len(angles) > 0:
        curved_ratio = float(np.mean((angles > 0.02) & (angles < 0.75)))
        sharp_ratio = float(np.mean(angles >= 0.75))
    else:
        curved_ratio = 0.0
        sharp_ratio = 0.0

    return (axial_planarity, curved_ratio, sharp_ratio)


def extract_features_v2(mesh: trimesh.Trimesh, seed: int = 42) -> np.ndarray:
    """Extract 30-dimensional robust geometric + D2 + surface-normal feature vector.

    Safely handles non-watertight/damaged CAD meshes by repairing holes when possible
    and falling back to PCA/convex-hull approximations when shells remain open.
    """
    was_watertight = 1.0 if mesh.is_watertight else 0.0
    work = _safe_repaired_mesh(mesh)

    hull_vol = max(abs(float(work.convex_hull.volume)), _EPS)
    raw_vol = abs(float(work.volume)) if work.is_watertight else 0.0
    volume = raw_vol if raw_vol > _EPS else max(hull_vol * 0.5, _EPS)
    area = max(float(work.area), _EPS)

    log_volume = math.log10(volume)
    log_area = math.log10(area)

    r_max_mid, r_mid_min, r_max_min = compute_obb_ratios(work)
    solidity = min(volume / hull_vol, 1.05)
    sphericity = min((math.pi ** (1.0 / 3.0) * (6.0 * volume) ** (2.0 / 3.0)) / area, 1.05)

    if work.is_watertight and raw_vol > _EPS:
        inertia_min_max, inertia_mid_max, euler = compute_inertia_and_topology(work)
    else:
        # Fallback inertia from PCA variance ratios; clamp unstable open-shell Euler
        pts, _ = trimesh.sample.sample_surface(work, 384, seed=seed)
        centered = pts - np.mean(pts, axis=0)
        eigvals = np.sort(np.maximum(np.linalg.eigvalsh(np.cov(centered.T)), _EPS))[::-1]
        inertia_min_max = float(eigvals[2] / eigvals[0])
        inertia_mid_max = float(eigvals[1] / eigvals[0])
        euler = float(np.clip(work.euler_number, -20, 10))

    d2_hist = compute_d2_shape_distribution(work, seed=seed)
    axial_planarity, curved_ratio, sharp_ratio = compute_normal_descriptors(work)

    base = np.array(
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
    normals_and_flag = np.array(
        [axial_planarity, curved_ratio, sharp_ratio, was_watertight],
        dtype=np.float64,
    )
    return np.concatenate([base, d2_hist, normals_and_flag])
