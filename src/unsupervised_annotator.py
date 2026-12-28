"""Unsupervised 3D CAD Shape/Size Clustering & Auto-Annotation System.

Pipeline (works WITHOUT ground-truth labels or clean filenames):
1. Extract 3D geometric & topological features from raw .stl meshes.
2. Stage 1 (Shape Clustering): Cluster parts using ONLY scale-invariant
   shape + topology descriptors (OBB aspect ratios, Solidity, Sphericity,
   Principal Inertia ratios, Euler number), auto-selecting cluster count
   via Silhouette Score.
3. Stage 2 (Size Sub-clustering): Within each shape cluster, inspect physical
   size spread (longest OBB dimension d_max & log10 volume) and split into
   size tiers (Small / Medium / Large) when significant scale variation exists.
4. Auto-Subtitle & Annotation: Infer human-readable mechanical descriptors
   (e.g., "Elongated Hollow Tube", "Compact Hollow Ring", "Concave Plate")
   and attach quantitative engineering annotations (count, mean L x W x H mm,
   volume, Euler/Solidity).
5. Export:
   - outputs/cad_annotations.json & outputs/cad_bom_report.md
   - outputs/annotated_spaceclaim_script.py (SpaceClaim V23 auto-grouping)
   - outputs/cad_cluster_viewer.html (Offline interactive 3D HTML viewer)
   - docs/clustering_overview.png & docs/annotated_cad_gallery.png
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.geometry_features import (
    D2_BINS,
    FEATURE_NAMES,
    V2_FEATURE_NAMES,
    extract_features,
    extract_features_v2,
    get_principal_extents,
    load_mesh,
)

# Indices inside the 10-D v1 feature vector:
# [0] log_volume, [1] log_area  --> Size features
# [2..9] obb_ratios(3), solidity, sphericity, inertia_ratios(2), euler_number --> Shape+Topology
SIZE_FEATURE_IDX = [0, 1]
SHAPE_FEATURE_IDX = [2, 3, 4, 5, 6, 7, 8, 9]

# Indices inside the 30-D v2 feature vector (excludes size & watertight flag for pure shape clustering):
# [2..9] base shape+topology, [10..25] D2 shape distribution (16 bins), [26..28] normal planarity/curvature
V2_SHAPE_FEATURE_IDX = list(range(2, 10 + D2_BINS + 3))


@dataclass
class PartRecord:
    filename: str
    filepath: str
    features: np.ndarray
    obb_extents: np.ndarray  # sorted [d_max, d_mid, d_min] in mm
    volume: float
    area: float
    shape_cluster_id: int = -1
    size_tier: str = "Standard"
    group_code: str = ""
    subtitle: str = ""


@dataclass
class GroupAnnotation:
    group_code: str
    shape_cluster_id: int
    size_tier: str
    shape_descriptor: str
    subtitle: str
    annotation: str
    count: int
    mean_dims_mm: List[float]
    min_dmax_mm: float
    max_dmax_mm: float
    mean_volume_mm3: float
    mean_solidity: float
    mean_sphericity: float
    median_euler: float
    representative_file: str
    members: List[str]


def extract_part_records(mesh_dir: Path, feature_mode: str = "v1") -> List[PartRecord]:
    """Load all .stl files in mesh_dir and compute features + physical dimensions."""
    stl_files = sorted(mesh_dir.glob("*.stl"))
    if not stl_files:
        raise FileNotFoundError(f"No .stl files found in {mesh_dir}")

    records: List[PartRecord] = []
    for stl_path in stl_files:
        mesh = load_mesh(stl_path)
        feat = extract_features_v2(mesh) if feature_mode == "v2" else extract_features(mesh)
        extents = get_principal_extents(mesh)
        raw_vol = abs(float(mesh.volume)) if mesh.is_watertight else 0.0
        vol = raw_vol if raw_vol > 1e-9 else abs(float(mesh.convex_hull.volume)) * 0.5
        records.append(
            PartRecord(
                filename=stl_path.name,
                filepath=str(stl_path),
                features=feat,
                obb_extents=extents,
                volume=vol,
                area=float(mesh.area),
            )
        )
    return records


def cluster_by_shape(
    records: List[PartRecord],
    n_clusters: Optional[int] = None,
    k_min: int = 2,
    k_max: int = 9,
    feature_mode: str = "v1",
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Stage 1: Unsupervised clustering using ONLY scale-invariant shape & topology features.

    In v2 mode, avoids the curse of dimensionality on 16 raw D2 histogram bins by:
      - log1p-compressing OBB ratios (prevents ultra-thin washers from dominating distance)
      - signed-log compressing Euler characteristic (keeps 4-hole & 6-hole flanges coherent)
      - compressing 16-bin D2 histogram to top-3 PCA shape-curve components
      - block-balancing base geometry, topology, D2 curve, and surface normal descriptors.

    Returns:
        (shape_labels, best_silhouette, scaled_shape_features)
    """
    X_full = np.vstack([r.features for r in records])
    n_samples = len(records)

    if feature_mode == "v2" and X_full.shape[1] >= 29 and n_samples >= 4:
        obb_log = np.log1p(np.maximum(X_full[:, 2:5], 0.0))
        shape_rest = X_full[:, 5:9]
        euler_log = np.sign(X_full[:, 9:10]) * np.log1p(np.abs(X_full[:, 9:10]))
        d2_raw = X_full[:, 10 : 10 + D2_BINS]
        n_d2_comp = min(3, n_samples - 1, d2_raw.shape[1])
        d2_pca = PCA(n_components=n_d2_comp, random_state=42).fit_transform(d2_raw)
        normals = X_full[:, 10 + D2_BINS : 10 + D2_BINS + 3]

        X_scaled = np.hstack([
            StandardScaler().fit_transform(obb_log),
            StandardScaler().fit_transform(shape_rest),
            StandardScaler().fit_transform(euler_log) * 1.2,
            StandardScaler().fit_transform(d2_pca) * 1.2,
            StandardScaler().fit_transform(normals) * 1.3,
        ])
    else:
        X_shape = X_full[:, SHAPE_FEATURE_IDX]
        X_scaled = StandardScaler().fit_transform(X_shape)

    if n_samples < 3:
        labels = np.zeros(n_samples, dtype=int)
        return labels, 0.0, X_scaled

    if n_clusters is not None:
        k = min(max(2, n_clusters), n_samples - 1)
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(X_scaled)
        score = float(silhouette_score(X_scaled, labels))
        return labels, score, X_scaled

    upper_k = min(k_max, n_samples - 1)
    best_score = -1.0
    best_labels = np.zeros(n_samples, dtype=int)

    for k in range(max(2, k_min), upper_k + 1):
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        cand_labels = model.fit_predict(X_scaled)
        score = float(silhouette_score(X_scaled, cand_labels))
        if score > best_score:
            best_score = score
            best_labels = cand_labels

    return best_labels, best_score, X_scaled


def subcluster_by_size(
    cluster_records: List[PartRecord],
    ratio_threshold: float = 1.65,
    min_group_size: int = 6,
) -> List[str]:
    """Stage 2: Subdivide a shape cluster into size tiers when physical size varies widely.

    Uses longest OBB edge (d_max) and log10(volume). If max/min d_max exceeds
    ratio_threshold and silhouette score supports splitting, splits into 2 or 3 tiers
    ordered from Small -> (Medium) -> Large.
    """
    n = len(cluster_records)
    if n < min_group_size:
        return ["Standard"] * n

    d_max_vals = np.array([r.obb_extents[0] for r in cluster_records], dtype=np.float64)
    size_ratio = float(np.max(d_max_vals) / max(np.min(d_max_vals), 1e-9))
    if size_ratio < ratio_threshold:
        return ["Standard"] * n

    size_feats = np.column_stack([
        np.log10(np.maximum(d_max_vals, 1e-9)),
        np.array([r.features[0] for r in cluster_records], dtype=np.float64),
    ])
    X_size_scaled = StandardScaler().fit_transform(size_feats)

    best_k = 1
    best_score = 0.42  # minimum silhouette required to justify size split
    best_raw_labels = np.zeros(n, dtype=int)

    for k in (2, 3):
        if n < k * 3:
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        cand = km.fit_predict(X_size_scaled)
        if len(set(cand)) < k:
            continue
        score = float(silhouette_score(X_size_scaled, cand))
        if score > best_score:
            best_score = score
            best_k = k
            best_raw_labels = cand

    if best_k == 1:
        return ["Standard"] * n

    # Order clusters by mean physical d_max so labels are monotonically Small -> Large
    cluster_means = {
        c: float(np.mean(d_max_vals[best_raw_labels == c])) for c in range(best_k)
    }
    ordered_ids = sorted(cluster_means.keys(), key=lambda c: cluster_means[c])
    tier_names = ["Small", "Large"] if best_k == 2 else ["Small", "Medium", "Large"]
    id_to_tier = {cid: tier_names[idx] for idx, cid in enumerate(ordered_ids)}

    return [id_to_tier[int(c)] for c in best_raw_labels]


def describe_geometry_semantics(
    mean_obb_ratios: Tuple[float, float, float],
    mean_solidity: float,
    mean_sphericity: float,
    median_euler: float,
    normal_stats: Optional[Tuple[float, float, float]] = None,
) -> str:
    """Generate a domain-meaningful mechanical shape name purely from geometry, topology & normals."""
    r_max_mid, r_mid_min, r_max_min = mean_obb_ratios
    planarity, curved_ratio, sharp_ratio = normal_stats if normal_stats else (0.5, 0.2, 0.2)

    # Multi-hole parts (e.g. bolted flange: central bore + 4~6 bolt holes => Euler <= -4)
    if median_euler <= -3.5:
        return "Multi-Hole Disc (Flange-like)"

    # Multi-shell assemblies (e.g. T-valve with 4 shells => Euler >= 6; Bolt with 2 shells => Euler ~ 4)
    if median_euler >= 6.0:
        return "Multi-Port Valve Body (T-Valve-like)"
    if median_euler >= 3.5:
        return "Multi-Shell Fastener (Bolt-like)"

    # Single through-hole topology (genus = 1, Euler ~ 0)
    if abs(median_euler) < 0.8:
        if curved_ratio >= 0.40 and mean_solidity < 0.45:
            return "Curved Hollow Elbow (Elbow-Pipe-like)"
        if r_max_mid >= 3.0 and mean_solidity < 0.50:
            return "Elongated Hollow Tube (Pipe-like)"
        if r_mid_min >= 5.5 and planarity >= 0.80 and mean_solidity >= 0.58:
            return "Thin Flat Ring (Washer-like)"
        if sharp_ratio >= 0.38 and mean_solidity >= 0.55 and planarity < 0.82:
            return "Toothed Hollow Disc (Spur-Gear-like)"
        if r_mid_min >= 2.2 and mean_solidity >= 0.60:
            return "Compact Hollow Ring (Nut-like)"
        return "Open Hollow Frame (Frame-like)"

    # Single watertight solid without through-hole (euler == 2)
    if mean_solidity >= 0.85:
        if r_max_min >= 3.0:
            return "Solid Shaft / Rod"
        return "Solid Cylindrical Vessel (Tank-like)"
    if 0.55 <= mean_solidity <= 0.82 and r_max_mid >= 1.9 and r_mid_min <= 1.35:
        return "Stepped Fastener (Bolt-like)"
    if mean_solidity < 0.30 and planarity >= 0.90 and sharp_ratio >= 0.45:
        return "Deep Concave Channel (U-Bracket-like)"
    if mean_solidity < 0.68:
        return "Concave Structural Plate (Bracket-like)"
    return "General Solid Component"


def run_unsupervised_annotation(
    mesh_dir: Path,
    n_shape_clusters: Optional[int] = None,
    feature_mode: str = "v1",
) -> Tuple[List[PartRecord], List[GroupAnnotation], Dict[str, float], np.ndarray]:
    """Run full 2-stage unsupervised clustering and automatic annotation."""
    records = extract_part_records(mesh_dir, feature_mode=feature_mode)
    shape_labels, shape_sil, X_shape_scaled = cluster_by_shape(
        records, n_clusters=n_shape_clusters, feature_mode=feature_mode
    )

    for rec, cid in zip(records, shape_labels):
        rec.shape_cluster_id = int(cid)

    # Order shape clusters deterministically by mean volume (small -> large)
    unique_cids = sorted(
        set(int(c) for c in shape_labels),
        key=lambda c: float(np.mean([r.volume for r in records if r.shape_cluster_id == c])),
    )
    cid_remap = {old: idx + 1 for idx, old in enumerate(unique_cids)}
    for rec in records:
        rec.shape_cluster_id = cid_remap[rec.shape_cluster_id]

    annotations: List[GroupAnnotation] = []

    for shape_id in sorted(set(r.shape_cluster_id for r in records)):
        cluster_recs = [r for r in records if r.shape_cluster_id == shape_id]
        tiers = subcluster_by_size(cluster_recs)
        for rec, tier in zip(cluster_recs, tiers):
            rec.size_tier = tier

        # Compute shape semantics at the shape-cluster level for consistent naming
        feats_arr = np.vstack([r.features for r in cluster_recs])
        mean_ratios = (
            float(np.mean(feats_arr[:, 2])),
            float(np.mean(feats_arr[:, 3])),
            float(np.mean(feats_arr[:, 4])),
        )
        normal_stats = None
        if feature_mode == "v2" and feats_arr.shape[1] >= 29:
            normal_stats = (
                float(np.mean(feats_arr[:, 26])),
                float(np.mean(feats_arr[:, 27])),
                float(np.mean(feats_arr[:, 28])),
            )
        shape_desc = describe_geometry_semantics(
            mean_ratios,
            float(np.mean(feats_arr[:, 5])),
            float(np.mean(feats_arr[:, 6])),
            float(np.median(feats_arr[:, 9])),
            normal_stats=normal_stats,
        )

        tier_order = ["Small", "Medium", "Large", "Standard"]
        present_tiers = [t for t in tier_order if any(r.size_tier == t for r in cluster_recs)]

        for tier in present_tiers:
            sub_recs = [r for r in cluster_recs if r.size_tier == tier]
            tier_tag = tier[0].upper()  # S / M / L
            group_code = f"G{shape_id}-{tier_tag}"
            subtitle = f"[{group_code}] {shape_desc} — {tier} ({len(sub_recs)} pcs)"

            dims_mat = np.vstack([r.obb_extents for r in sub_recs])
            mean_dims = [round(float(x), 1) for x in np.mean(dims_mat, axis=0)]
            min_dmax = round(float(np.min(dims_mat[:, 0])), 1)
            max_dmax = round(float(np.max(dims_mat[:, 0])), 1)
            mean_vol = float(np.mean([r.volume for r in sub_recs]))
            mean_sol = round(float(np.mean([r.features[5] for r in sub_recs])), 3)
            mean_sph = round(float(np.mean([r.features[6] for r in sub_recs])), 3)
            med_euler = float(np.median([r.features[9] for r in sub_recs]))

            # Pick representative part closest to subgroup centroid in feature space
            sub_feats = np.vstack([r.features for r in sub_recs])
            centroid = np.mean(sub_feats, axis=0)
            rep_idx = int(np.argmin(np.linalg.norm(sub_feats - centroid, axis=1)))
            rep_file = sub_recs[rep_idx].filename

            annotation_text = (
                f"Avg OBB: {mean_dims[0]:.1f} x {mean_dims[1]:.1f} x {mean_dims[2]:.1f} mm "
                f"(L range: {min_dmax:.1f}~{max_dmax:.1f} mm) | "
                f"Avg Vol: {mean_vol:,.0f} mm^3 | "
                f"Euler={med_euler:.0f}, Solidity={mean_sol:.2f}, Sphericity={mean_sph:.2f}"
            )

            for r in sub_recs:
                r.group_code = group_code
                r.subtitle = subtitle

            annotations.append(
                GroupAnnotation(
                    group_code=group_code,
                    shape_cluster_id=shape_id,
                    size_tier=tier,
                    shape_descriptor=shape_desc,
                    subtitle=subtitle,
                    annotation=annotation_text,
                    count=len(sub_recs),
                    mean_dims_mm=mean_dims,
                    min_dmax_mm=min_dmax,
                    max_dmax_mm=max_dmax,
                    mean_volume_mm3=round(mean_vol, 1),
                    mean_solidity=mean_sol,
                    mean_sphericity=mean_sph,
                    median_euler=med_euler,
                    representative_file=rep_file,
                    members=[r.filename for r in sub_recs],
                )
            )

    summary_metrics = {
        "total_parts": len(records),
        "discovered_shape_clusters": len(unique_cids),
        "total_annotated_subgroups": len(annotations),
        "shape_silhouette_score": round(shape_sil, 4),
    }
    return records, annotations, summary_metrics, X_shape_scaled


def save_clustering_overview_plot(
    records: List[PartRecord],
    annotations: List[GroupAnnotation],
    X_shape_scaled: np.ndarray,
    out_path: Path,
) -> None:
    """Save 2-panel visualization: (Left) Shape PCA clusters, (Right) Size sub-clustering."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_shape_scaled)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))
    cmap = plt.get_cmap("tab10")

    shape_ids = sorted(set(r.shape_cluster_id for r in records))
    id_to_desc = {}
    for a in annotations:
        id_to_desc[a.shape_cluster_id] = a.shape_descriptor

    # Panel 1: Shape clusters in PCA space
    for idx, sid in enumerate(shape_ids):
        mask = np.array([r.shape_cluster_id == sid for r in records])
        color = cmap(idx % 10)
        short_name = id_to_desc[sid].split("(")[0].strip()
        ax1.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=36,
            alpha=0.82,
            color=color,
            label=f"G{sid}: {short_name}",
            edgecolors="white",
            linewidths=0.4,
        )
        cx, cy = np.mean(coords[mask, 0]), np.mean(coords[mask, 1])
        ax1.annotate(
            f"G{sid}",
            (cx, cy),
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.9),
        )

    ax1.set_title("Stage 1: Unsupervised Shape Clustering (PCA on Scale-Invariant Features)", fontweight="bold")
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(fontsize=8, loc="best")

    # Panel 2: Size separation (d_max vs Volume, log-log) with tier markers
    tier_markers = {"Small": "o", "Medium": "s", "Large": "^", "Standard": "D"}
    for idx, sid in enumerate(shape_ids):
        color = cmap(idx % 10)
        for tier, marker in tier_markers.items():
            sub = [r for r in records if r.shape_cluster_id == sid and r.size_tier == tier]
            if not sub:
                continue
            xs = [r.obb_extents[0] for r in sub]
            ys = [r.volume for r in sub]
            ax2.scatter(
                xs,
                ys,
                s=40,
                alpha=0.82,
                color=color,
                marker=marker,
                edgecolors="black",
                linewidths=0.35,
            )

    # Custom marker legend for size tiers
    for tier, marker in tier_markers.items():
        ax2.scatter([], [], c="#334155", marker=marker, s=50, label=f"Size Tier: {tier}")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("Stage 2: Size Sub-Clustering (Max Dimension vs. Volume)", fontweight="bold")
    ax2.set_xlabel("Longest OBB Dimension d_max (mm, log scale)")
    ax2.set_ylabel("Volume (mm^3, log scale)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.28)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_annotated_gallery(
    mesh_dir: Path,
    annotations: List[GroupAnnotation],
    out_path: Path,
) -> None:
    """Render a 3D gallery showing each auto-discovered (Shape, Size) group with its subtitle & annotation."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_groups = len(annotations)
    ncols = 3
    nrows = math.ceil(n_groups / ncols)
    fig = plt.figure(figsize=(14, 4.3 * nrows))
    cmap = plt.get_cmap("tab10")

    for i, ann in enumerate(annotations):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        mesh = load_mesh(mesh_dir / ann.representative_file)
        verts = mesh.vertices - mesh.centroid
        faces = mesh.faces
        color = cmap((ann.shape_cluster_id - 1) % 10)
        poly = Poly3DCollection(
            verts[faces], alpha=0.88, facecolor=color, edgecolor="#0f172a", linewidths=0.2
        )
        ax.add_collection3d(poly)
        lim = max(float(np.max(np.abs(verts))), 1.0) * 1.08
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect([1, 1, 1])
        ax.set_axis_off()

        title_line = f"[{ann.group_code}] {ann.shape_descriptor.split('(')[0].strip()} ({ann.size_tier})"
        detail_line = (
            f"{ann.count} pcs | OBB: {ann.mean_dims_mm[0]:.0f}x{ann.mean_dims_mm[1]:.0f}x{ann.mean_dims_mm[2]:.0f}mm\n"
            f"Euler={ann.median_euler:.0f}, Sol={ann.mean_solidity:.2f} | Rep: {ann.representative_file}"
        )
        ax.set_title(f"{title_line}\n{detail_line}", fontsize=9.2, fontweight="bold", pad=6)

    fig.suptitle(
        "Unsupervised CAD Auto-Grouping & Engineering Annotations (Zero Labels Required)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_annotated_spaceclaim_script(annotations: List[GroupAnnotation]) -> str:
    """Generate SpaceClaim V23 script that groups parts under auto-generated subtitles."""
    group_map: Dict[str, List[str]] = {}
    summary_notes: Dict[str, str] = {}
    for ann in annotations:
        clean_desc = (
            ann.shape_descriptor.split("(")[0]
            .strip()
            .replace(" ", "_")
            .replace("/", "_")
            .replace("-", "_")
        )
        comp_name = f"{ann.group_code}_{clean_desc}_{ann.size_tier}_{ann.count}pcs"
        group_map[comp_name] = [Path(m).stem for m in ann.members]
        summary_notes[comp_name] = f"{ann.subtitle} | {ann.annotation}"

    return f'''# Python Script, API Version = V23
# Auto-generated by Unsupervised CAD Shape/Size Clustering & Annotator

ANNOTATED_GROUPS = {repr(group_map)}
GROUP_ANNOTATIONS = {repr(summary_notes)}


def Apply_Annotated_Substructuring(group_map, notes_map):
    root = GetRootPart()
    all_bodies = root.GetAllBodies()
    body_map = {{b.GetName(): b for b in all_bodies}}

    print("=== CAD Auto-Annotation Summary ===")
    for comp_name, body_names in group_map.items():
        selection = PartSelection.Create(root)
        ComponentHelper.CreateNewComponent(selection, None)
        last_idx = root.Components.Count - 1
        selection_part = PartSelection.Create(root.Components[last_idx].Content)
        RenameObject.Execute(selection_part, comp_name)

        group_sel = [body_map[n] for n in body_names if n in body_map]
        if group_sel:
            selections = Selection.Create(group_sel)
            component = Selection.Create(root.GetAllComponents(comp_name))
            ComponentHelper.MoveBodiesToComponent(selections, component, False, None)

        print("  " + notes_map[comp_name])

    print("============ Annotated Substructuring Complete ============")


Apply_Annotated_Substructuring(ANNOTATED_GROUPS, GROUP_ANNOTATIONS)
'''


def save_bom_markdown(
    annotations: List[GroupAnnotation],
    metrics: Dict[str, float],
    out_path: Path,
) -> None:
    """Save a readable Markdown BOM & engineering annotation report."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CAD Auto-Clustering & Annotation Report",
        "",
        f"- **Total Parts Analyzed:** `{metrics['total_parts']}`",
        f"- **Discovered Shape Clusters:** `{metrics['discovered_shape_clusters']}` "
        f"(Silhouette Score: `{metrics['shape_silhouette_score']:.4f}`)",
        f"- **Total Annotated Subgroups (Shape × Size):** `{metrics['total_annotated_subgroups']}`",
        "",
        "## Auto-Generated Subtitles & Engineering Annotations",
        "",
        "| Group | Auto Subtitle | Qty | Avg OBB (mm) | Euler / Solidity | Sample Files |",
        "| :--- | :--- | ---: | :--- | :--- | :--- |",
    ]
    for a in annotations:
        dims_str = f"{a.mean_dims_mm[0]:.1f} × {a.mean_dims_mm[1]:.1f} × {a.mean_dims_mm[2]:.1f}"
        sample_str = ", ".join(a.members[:3]) + (f" (+{a.count - 3})" if a.count > 3 else "")
        lines.append(
            f"| `{a.group_code}` | **{a.shape_descriptor}** ({a.size_tier}) | {a.count} | "
            f"{dims_str} | `χ={a.median_euler:.0f}`, `Sol={a.mean_solidity:.2f}` | `{sample_str}` |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_interactive_html_viewer(
    mesh_dir: Path,
    annotations: List[GroupAnnotation],
    metrics: Dict[str, float],
    out_path: Path,
) -> None:
    """Generate a self-contained offline HTML 3D viewer with auto-subtitles & annotations."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette = ["#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed", "#059669", "#db2777", "#4f46e5"]

    viewer_groups = []
    for ann in annotations:
        mesh = load_mesh(mesh_dir / ann.representative_file)
        verts = mesh.vertices - mesh.centroid
        scale = max(float(np.max(np.abs(verts))), 1e-6)
        verts_norm = np.round(verts / scale, 4).tolist()
        # Extract unique wireframe edges for crisp fast 3D rotation on HTML canvas
        edges = mesh.edges_unique
        if len(edges) > 650:
            step = max(1, len(edges) // 650)
            edges = edges[::step]
        viewer_groups.append({
            "group_code": ann.group_code,
            "shape_cluster_id": ann.shape_cluster_id,
            "size_tier": ann.size_tier,
            "shape_descriptor": ann.shape_descriptor,
            "subtitle": ann.subtitle,
            "annotation": ann.annotation,
            "count": ann.count,
            "mean_dims_mm": ann.mean_dims_mm,
            "mean_volume_mm3": ann.mean_volume_mm3,
            "mean_solidity": ann.mean_solidity,
            "mean_sphericity": ann.mean_sphericity,
            "median_euler": ann.median_euler,
            "representative_file": ann.representative_file,
            "members": ann.members,
            "color": palette[(ann.shape_cluster_id - 1) % len(palette)],
            "vertices": verts_norm,
            "edges": edges.tolist(),
        })

    data_json = json.dumps({"metrics": metrics, "groups": viewer_groups}, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CAD Auto-Clustering & Annotation Viewer</title>
<style>
  * {{ box-sizing: border-box; font-family: 'Segoe UI', -apple-system, sans-serif; }}
  body {{ margin: 0; background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }}
  header {{ padding: 14px 22px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }}
  header h1 {{ margin: 0; font-size: 18px; color: #f8fafc; }}
  .stats {{ display: flex; gap: 12px; font-size: 13px; }}
  .badge {{ background: #334155; padding: 5px 10px; border-radius: 6px; color: #93c5fd; font-weight: 600; }}
  .layout {{ display: flex; flex: 1; overflow: hidden; }}
  .sidebar {{ width: 390px; overflow-y: auto; border-right: 1px solid #334155; padding: 14px; background: #111827; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-left: 5px solid #2563eb; border-radius: 8px; padding: 11px 13px; margin-bottom: 10px; cursor: pointer; transition: transform 0.12s, background 0.12s; }}
  .card:hover {{ background: #26354d; transform: translateX(2px); }}
  .card.active {{ background: #1d3557; border-color: #60a5fa; }}
  .card-title {{ font-weight: 700; font-size: 13.5px; color: #f8fafc; margin-bottom: 4px; }}
  .card-meta {{ font-size: 12px; color: #cbd5e1; line-height: 1.45; }}
  .main {{ flex: 1; display: flex; flex-direction: column; padding: 16px 22px; overflow-y: auto; }}
  .viewer-box {{ position: relative; background: radial-gradient(circle at center, #1e293b 0%, #0b1120 100%); border: 1px solid #334155; border-radius: 12px; height: 420px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  canvas {{ width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .callout {{ position: absolute; top: 14px; left: 14px; background: rgba(15, 23, 42, 0.88); border: 1px solid #475569; border-radius: 8px; padding: 10px 14px; max-width: 78%; pointer-events: none; }}
  .callout .sub {{ font-size: 15px; font-weight: 700; color: #38bdf8; margin-bottom: 4px; }}
  .callout .ann {{ font-size: 12.5px; color: #e2e8f0; }}
  .hint {{ position: absolute; bottom: 10px; right: 14px; font-size: 11.5px; color: #94a3b8; pointer-events: none; }}
  .details {{ margin-top: 14px; background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; }}
  .details h2 {{ margin: 0 0 8px 0; font-size: 15px; color: #f8fafc; }}
  .members {{ display: flex; flex-wrap: wrap; gap: 6px; max-height: 150px; overflow-y: auto; margin-top: 8px; }}
  .chip {{ background: #0f172a; border: 1px solid #334155; border-radius: 5px; padding: 3px 8px; font-size: 11.5px; color: #cbd5e1; font-family: Consolas, monospace; }}
</style>
</head>
<body>
<header>
  <h1>3D CAD Auto-Clustering &amp; Engineering Annotation Viewer</h1>
  <div class="stats" id="stats"></div>
</header>
<div class="layout">
  <div class="sidebar" id="sidebar"></div>
  <div class="main">
    <div class="viewer-box">
      <canvas id="canvas"></canvas>
      <div class="callout">
        <div class="sub" id="calloutSub"></div>
        <div class="ann" id="calloutAnn"></div>
      </div>
      <div class="hint">마우스로 드래그하여 3D 부품 회전</div>
    </div>
    <div class="details">
      <h2 id="detailTitle">소속 부품 목록</h2>
      <div id="detailMeta" style="font-size:13px; color:#cbd5e1;"></div>
      <div class="members" id="members"></div>
    </div>
  </div>
</div>
<script>
const DATA = {data_json};
const statsEl = document.getElementById('stats');
statsEl.innerHTML = `
  <span class="badge">총 부품: ${{DATA.metrics.total_parts}}개</span>
  <span class="badge">자동 발견 모양 그룹: ${{DATA.metrics.discovered_shape_clusters}}종</span>
  <span class="badge">크기 세분화 소제목: ${{DATA.metrics.total_annotated_subgroups}}개</span>
  <span class="badge">Silhouette: ${{DATA.metrics.shape_silhouette_score}}</span>
`;

let activeIdx = 0;
let rotX = 0.55, rotY = 0.65;
let dragging = false, lastX = 0, lastY = 0;
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

function resizeCanvas() {{
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width * window.devicePixelRatio;
  canvas.height = rect.height * window.devicePixelRatio;
  drawMesh();
}}
window.addEventListener('resize', resizeCanvas);

canvas.addEventListener('mousedown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  rotY += (e.clientX - lastX) * 0.01;
  rotX += (e.clientY - lastY) * 0.01;
  lastX = e.clientX; lastY = e.clientY;
  drawMesh();
}});

function drawMesh() {{
  const g = DATA.groups[activeIdx];
  if (!g) return;
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2 + 18 * window.devicePixelRatio;
  const scale = Math.min(w, h) * 0.34;
  const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
  const cosY = Math.cos(rotY), sinY = Math.sin(rotY);

  const proj = g.vertices.map(([x, y, z]) => {{
    const x1 = x * cosY - z * sinY;
    const z1 = x * sinY + z * cosY;
    const y2 = y * cosX - z1 * sinX;
    const z2 = y * sinX + z1 * cosX;
    const persp = 3.2 / (3.2 - z2 * 0.45);
    return [cx + x1 * scale * persp, cy - y2 * scale * persp];
  }});

  ctx.strokeStyle = g.color;
  ctx.lineWidth = 1.25 * window.devicePixelRatio;
  ctx.globalAlpha = 0.88;
  ctx.beginPath();
  for (const [i, j] of g.edges) {{
    const p1 = proj[i], p2 = proj[j];
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
  }}
  ctx.stroke();
  ctx.globalAlpha = 1.0;
}}

function selectGroup(idx) {{
  activeIdx = idx;
  const g = DATA.groups[idx];
  document.querySelectorAll('.card').forEach((el, i) => el.classList.toggle('active', i === idx));
  document.getElementById('calloutSub').textContent = g.subtitle;
  document.getElementById('calloutAnn').textContent = g.annotation;
  document.getElementById('detailTitle').textContent = `${{g.subtitle}} — 대표 파일: ${{g.representative_file}}`;
  document.getElementById('detailMeta').textContent = `평균 치수: ${{g.mean_dims_mm.join(' × ')}} mm | 평균 체적: ${{g.mean_volume_mm3.toLocaleString()}} mm³ | Euler=${{g.median_euler}}, Solidity=${{g.mean_solidity}}, Sphericity=${{g.mean_sphericity}}`;
  document.getElementById('members').innerHTML = g.members.map(m => `<span class="chip">${{m}}</span>`).join('');
  drawMesh();
}}

const sidebar = document.getElementById('sidebar');
DATA.groups.forEach((g, idx) => {{
  const div = document.createElement('div');
  div.className = 'card';
  div.style.borderLeftColor = g.color;
  div.innerHTML = `<div class="card-title">${{g.subtitle}}</div><div class="card-meta">${{g.annotation}}</div>`;
  div.onclick = () => selectGroup(idx);
  sidebar.appendChild(div);
}});

setInterval(() => {{ if (!dragging) {{ rotY += 0.008; drawMesh(); }} }}, 30);
resizeCanvas();
selectGroup(0);
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    mesh_dir = project_root / "data" / "cad_dataset" / "meshes"
    output_dir = project_root / "outputs"
    docs_dir = project_root / "docs"
    output_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    records, annotations, metrics, X_shape_scaled = run_unsupervised_annotation(mesh_dir)

    print("=== Unsupervised CAD Shape/Size Clustering & Auto-Annotation ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("\n=== Auto-Generated Subtitles & Annotations ===")
    for ann in annotations:
        print(f"  {ann.subtitle}")
        print(f"    -> {ann.annotation}")

    # Save structured JSON & Markdown BOM report
    (output_dir / "cad_annotations.json").write_text(
        json.dumps(
            {"metrics": metrics, "groups": [asdict(a) for a in annotations]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    save_bom_markdown(annotations, metrics, output_dir / "cad_bom_report.md")

    # Save SpaceClaim V23 annotated script
    sc_script = generate_annotated_spaceclaim_script(annotations)
    (output_dir / "annotated_spaceclaim_script.py").write_text(sc_script, encoding="utf-8")

    # Save static figures to outputs/ and docs/
    save_clustering_overview_plot(records, annotations, X_shape_scaled, output_dir / "clustering_overview.png")
    save_clustering_overview_plot(records, annotations, X_shape_scaled, docs_dir / "clustering_overview.png")
    save_annotated_gallery(mesh_dir, annotations, output_dir / "annotated_cad_gallery.png")
    save_annotated_gallery(mesh_dir, annotations, docs_dir / "annotated_cad_gallery.png")

    # Save interactive offline 3D HTML viewer
    viewer_path = output_dir / "cad_cluster_viewer.html"
    save_interactive_html_viewer(mesh_dir, annotations, metrics, viewer_path)
    print(f"\nSaved interactive 3D viewer at: {viewer_path}")
    print(f"Saved BOM report at: {output_dir / 'cad_bom_report.md'}")
    print(f"Saved SpaceClaim script at: {output_dir / 'annotated_spaceclaim_script.py'}")


if __name__ == "__main__":
    main()
