"""Local ANSYS SpaceClaim Real-Time Bridge Backend & Interactive Simulator (v2).

Dual purpose:
1. Real Bridge Backend (--bridge-input <stl_dir> --bridge-output <json>):
   Called by spaceclaim/run_ai_substructuring_bridge.py from inside ANSYS SpaceClaim.
2. Local SpaceClaim UI Simulator:
   When running on a laptop without ANSYS SpaceClaim installed, generates an
   interactive offline SpaceClaim-styled HTML simulator (outputs/spaceclaim_sim_viewer.html)
   where clicking "Run AI Script" animates live Structure Tree component creation,
   body sorting, 3D part inspection, and SpaceClaim API console logs.
3. v1 vs v2 Feature Ablation Benchmark:
   Quantitatively compares v1 (10 base features) vs v2 (30 features: D2 Shape
   Distribution + Surface Normal Planarity/Curvature + Non-watertight guard) on
   complex industrial CAD meshes (including damaged open shells).
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.cad_importer import generate_complex_dataset, import_cad_source
from src.geometry_features import load_mesh
from src.unsupervised_annotator import (
    GroupAnnotation,
    PartRecord,
    generate_annotated_spaceclaim_script,
    run_unsupervised_annotation,
    save_annotated_gallery,
    save_bom_markdown,
    save_clustering_overview_plot,
)


def _make_component_name(ann: GroupAnnotation) -> str:
    clean_desc = (
        ann.shape_descriptor.split("(")[0]
        .strip()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
    )
    return f"{ann.group_code}_{clean_desc}_{ann.size_tier}_{ann.count}pcs"


def build_bridge_payload(
    annotations: List[GroupAnnotation],
    metrics: Dict[str, float],
) -> Dict:
    """Create the JSON contract consumed by spaceclaim/run_ai_substructuring_bridge.py."""
    groups_out = []
    for ann in annotations:
        d = asdict(ann)
        d["spaceclaim_component"] = _make_component_name(ann)
        groups_out.append(d)
    return {"metrics": metrics, "groups": groups_out}


def compute_cluster_purity(true_labels: List[str], pred_clusters: List[int]) -> float:
    """Compute unsupervised clustering purity against ground-truth labels."""
    total = len(true_labels)
    if total == 0:
        return 0.0
    correct = 0
    for cid in set(pred_clusters):
        members = [t for t, c in zip(true_labels, pred_clusters) if c == cid]
        counts: Dict[str, int] = {}
        for m in members:
            counts[m] = counts.get(m, 0) + 1
        correct += max(counts.values())
    return correct / total


def run_v1_vs_v2_ablation(
    dataset_dir: Path,
    out_plot_paths: List[Path],
) -> Dict[str, Dict[str, float]]:
    """Compare v1 (10 base features) vs v2 (30 D2+Normal+Guard features) on complex CAD."""
    mesh_dir = dataset_dir / "meshes"
    meta_path = dataset_dir / "metadata.csv"
    label_map: Dict[str, str] = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label_map[row["filename"]] = row["label"]

    results: Dict[str, Dict[str, float]] = {}
    for mode in ("v1", "v2"):
        recs, _, metrics, _ = run_unsupervised_annotation(mesh_dir, feature_mode=mode)
        true_y = [label_map[r.filename] for r in recs]
        pred_c = [r.shape_cluster_id for r in recs]
        ari = float(adjusted_rand_score(true_y, pred_c))
        purity = float(compute_cluster_purity(true_y, pred_c))
        results[mode] = {
            "ari": round(ari, 4),
            "purity": round(purity, 4),
            "silhouette": float(metrics["shape_silhouette_score"]),
            "discovered_clusters": float(metrics["discovered_shape_clusters"]),
        }

    # Plot side-by-side ablation chart
    metric_keys = ["ari", "purity", "silhouette"]
    metric_labels = ["Adjusted Rand Index\n(Cluster Accuracy)", "Cluster Purity\n(Homogeneity)", "Silhouette Score\n(Separation)"]
    v1_vals = [results["v1"][k] * 100.0 for k in metric_keys]
    v2_vals = [results["v2"][k] * 100.0 for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    b1 = ax.bar(x - width / 2, v1_vals, width, label="v1 (10 Base Features)", color="#94a3b8")
    b2 = ax.bar(x + width / 2, v2_vals, width, label="v2 (30 Features: +D2 +Normals +Repair)", color="#0d9488")

    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        f"Complex CAD Unsupervised Ablation (v1: {int(results['v1']['discovered_clusters'])} clusters vs "
        f"v2: {int(results['v2']['discovered_clusters'])} clusters)",
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 2.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.tight_layout()
    for p in out_plot_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
    plt.close(fig)
    return results


def save_spaceclaim_simulator_html(
    mesh_dir: Path,
    records: List[PartRecord],
    annotations: List[GroupAnnotation],
    metrics: Dict[str, float],
    out_path: Path,
    assembly_title: str = "Complex_Industrial_Assembly.scdoc (Simulated)",
) -> None:
    """Generate a SpaceClaim-styled offline local simulator HTML page."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette = ["#38bdf8", "#34d399", "#fbbf24", "#f87171", "#a78bfa", "#fb7185", "#2dd4bf", "#818cf8"]

    # Build lightweight wireframe geometry for representative part of each subgroup
    # plus lookup from filename -> group index
    sim_groups = []
    file_to_group: Dict[str, int] = {}

    for g_idx, ann in enumerate(annotations):
        mesh = load_mesh(mesh_dir / ann.representative_file)
        verts = mesh.vertices - mesh.centroid
        scale = max(float(np.max(np.abs(verts))), 1e-6)
        verts_norm = np.round(verts / scale, 4).tolist()
        edges = mesh.edges_unique
        if len(edges) > 650:
            step = max(1, len(edges) // 650)
            edges = edges[::step]

        comp_name = _make_component_name(ann)
        for m in ann.members:
            file_to_group[m] = g_idx

        sim_groups.append({
            "group_code": ann.group_code,
            "spaceclaim_component": comp_name,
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

    unsorted_bodies = [
        {
            "filename": r.filename,
            "stem": Path(r.filename).stem,
            "group_idx": file_to_group.get(r.filename, 0),
            "dims": [round(float(x), 1) for x in r.obb_extents],
            "watertight": bool(r.features[29] > 0.5) if len(r.features) >= 30 else True,
        }
        for r in records
    ]

    sim_data = json.dumps(
        {
            "assembly_title": assembly_title,
            "metrics": metrics,
            "unsorted_bodies": unsorted_bodies,
            "groups": sim_groups,
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ANSYS SpaceClaim Local Simulator — AI Auto-Substructuring</title>
<style>
  * {{ box-sizing: border-box; font-family: 'Segoe UI', -apple-system, sans-serif; }}
  body {{ margin: 0; background: #0b1120; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }}
  .toolbar {{ background: #1e293b; border-bottom: 1px solid #334155; padding: 10px 18px; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .brand-tag {{ background: #f59e0b; color: #0f172a; font-weight: 800; font-size: 11px; padding: 3px 7px; border-radius: 4px; letter-spacing: 0.4px; }}
  .brand h1 {{ margin: 0; font-size: 15.5px; color: #f8fafc; }}
  .controls {{ display: flex; align-items: center; gap: 8px; }}
  button {{ border: none; border-radius: 6px; padding: 8px 14px; font-weight: 700; font-size: 13px; cursor: pointer; transition: filter 0.15s, transform 0.1s; }}
  button:hover {{ filter: brightness(1.1); }}
  button:active {{ transform: scale(0.98); }}
  .btn-run {{ background: #10b981; color: #052e16; }}
  .btn-run:disabled {{ background: #334155; color: #94a3b8; cursor: not-allowed; }}
  .btn-reset {{ background: #334155; color: #e2e8f0; }}
  .pill {{ background: #0f172a; border: 1px solid #334155; color: #7dd3fc; padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; }}
  .workspace {{ display: flex; flex: 1; overflow: hidden; }}
  .tree-pane {{ width: 380px; background: #111827; border-right: 1px solid #334155; display: flex; flex-direction: column; }}
  .pane-hdr {{ padding: 9px 14px; background: #1f2937; border-bottom: 1px solid #334155; font-size: 12px; font-weight: 700; color: #93c5fd; display: flex; justify-content: space-between; }}
  .tree-scroll {{ flex: 1; overflow-y: auto; padding: 10px; font-size: 12.5px; }}
  .root-node {{ font-weight: 700; color: #f8fafc; padding: 6px 8px; background: #1e293b; border-radius: 6px; margin-bottom: 6px; }}
  .body-item {{ padding: 4px 10px 4px 22px; color: #cbd5e1; border-radius: 4px; cursor: pointer; display: flex; justify-content: space-between; font-family: Consolas, monospace; font-size: 11.5px; }}
  .body-item:hover {{ background: #1e293b; }}
  .comp-folder {{ margin: 6px 0; border-radius: 7px; border: 1px solid #334155; background: #1e293b; overflow: hidden; animation: slideIn 0.25s ease-out; }}
  @keyframes slideIn {{ from {{ opacity: 0; transform: translateX(-8px); }} to {{ opacity: 1; transform: translateX(0); }} }}
  .comp-hdr {{ padding: 8px 10px; cursor: pointer; display: flex; align-items: center; justify-content: space-between; border-left: 4px solid #38bdf8; }}
  .comp-hdr:hover {{ background: #26354d; }}
  .comp-hdr.active {{ background: #1d3557; }}
  .comp-name {{ font-weight: 700; font-size: 12.5px; color: #f8fafc; }}
  .comp-sub {{ font-size: 11px; color: #94a3b8; margin-top: 2px; }}
  .comp-badge {{ background: #0f172a; color: #38bdf8; border-radius: 10px; padding: 2px 7px; font-size: 11px; font-weight: 700; }}
  .comp-children {{ display: none; padding: 4px 8px 8px 18px; background: #0f172a; max-height: 120px; overflow-y: auto; }}
  .comp-folder.open .comp-children {{ display: block; }}
  .right-pane {{ flex: 1; display: flex; flex-direction: column; overflow: hidden; }}
  .viewport {{ flex: 1; position: relative; background: radial-gradient(circle at center, #1e293b 0%, #090e1a 100%); display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  canvas {{ width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .callout {{ position: absolute; top: 14px; left: 16px; background: rgba(15, 23, 42, 0.90); border: 1px solid #475569; border-radius: 9px; padding: 11px 15px; max-width: 78%; }}
  .callout .title {{ font-size: 15px; font-weight: 700; color: #38bdf8; }}
  .callout .desc {{ font-size: 12.5px; color: #e2e8f0; margin-top: 4px; line-height: 1.45; }}
  .status-chip {{ position: absolute; top: 14px; right: 16px; padding: 6px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; background: #334155; color: #f8fafc; }}
  .status-chip.done {{ background: #065f46; color: #a7f3d0; }}
  .console-pane {{ height: 175px; background: #020617; border-top: 1px solid #334155; display: flex; flex-direction: column; }}
  .console-log {{ flex: 1; overflow-y: auto; padding: 10px 14px; font-family: Consolas, monospace; font-size: 12px; color: #86efac; line-height: 1.5; white-space: pre-wrap; }}
</style>
</head>
<body>
<div class="toolbar">
  <div class="brand">
    <span class="brand-tag">SPACECLAIM SIM</span>
    <h1 id="asmTitle"></h1>
  </div>
  <div class="controls">
    <span class="pill" id="metricPill"></span>
    <button class="btn-run" id="btnRun">▶ Run AI Script (run_ai_substructuring_bridge.py)</button>
    <button class="btn-reset" id="btnReset">↺ Reset Tree</button>
  </div>
</div>

<div class="workspace">
  <div class="tree-pane">
    <div class="pane-hdr">
      <span>Structure Tree (구조 트리)</span>
      <span id="treeCount"></span>
    </div>
    <div class="tree-scroll" id="treeScroll"></div>
  </div>

  <div class="right-pane">
    <div class="viewport">
      <canvas id="canvas"></canvas>
      <div class="callout">
        <div class="title" id="calloutTitle">실행 대기 중 — 상단 [▶ Run AI Script] 버튼을 눌러보세요</div>
        <div class="desc" id="calloutDesc">이름이 깨진 복잡한 CAD 바디들이 모양(D2 + 법선 + 오일러 지표)과 크기별로 자동 분류되어 왼쪽 구조 트리에 실시간으로 정렬됩니다.</div>
      </div>
      <div class="status-chip" id="statusChip">BEFORE: Unsorted</div>
    </div>
    <div class="console-pane">
      <div class="pane-hdr">
        <span>SpaceClaim IronPython Script Console (API V23 Bridge Log)</span>
        <span>External Engine: Python 3.11 + v2 Geometry AI</span>
      </div>
      <div class="console-log" id="consoleLog">>>> Ready. Loaded script: spaceclaim/run_ai_substructuring_bridge.py\n>>> Click [▶ Run AI Script] to simulate real-time Structure Tree substructuring...</div>
    </div>
  </div>
</div>

<script>
const SIM = {sim_data};
document.getElementById('asmTitle').textContent = SIM.assembly_title;
document.getElementById('metricPill').textContent =
  `Parts: ${{SIM.metrics.total_parts}} | Shapes: ${{SIM.metrics.discovered_shape_clusters}} | Subgroups: ${{SIM.metrics.total_annotated_subgroups}} | Sil: ${{SIM.metrics.shape_silhouette_score}}`;

let activeGroupIdx = 0;
let rotX = 0.52, rotY = 0.65;
let dragging = false, lastX = 0, lastY = 0;
let animTimer = null;

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const treeScroll = document.getElementById('treeScroll');
const consoleLog = document.getElementById('consoleLog');
const btnRun = document.getElementById('btnRun');
const btnReset = document.getElementById('btnReset');
const statusChip = document.getElementById('statusChip');

function appendLog(line) {{
  consoleLog.textContent += "\\n" + line;
  consoleLog.scrollTop = consoleLog.scrollHeight;
}}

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
  const g = SIM.groups[activeGroupIdx];
  if (!g) return;
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2 + 24 * window.devicePixelRatio;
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
  ctx.globalAlpha = 0.90;
  ctx.beginPath();
  for (const [i, j] of g.edges) {{
    const p1 = proj[i], p2 = proj[j];
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
  }}
  ctx.stroke();
  ctx.globalAlpha = 1.0;
}}

function focusGroup(idx, bodyNameOverride) {{
  activeGroupIdx = idx;
  const g = SIM.groups[idx];
  document.querySelectorAll('.comp-hdr').forEach((el, i) => el.classList.toggle('active', i === idx));
  document.getElementById('calloutTitle').textContent = bodyNameOverride
    ? `${{bodyNameOverride}}  →  ${{g.subtitle}}`
    : g.subtitle;
  document.getElementById('calloutDesc').textContent =
    `${{g.annotation}} | SpaceClaim Component: ${{g.spaceclaim_component}}`;
  drawMesh();
}}

function renderUnsortedTree() {{
  if (animTimer) {{ clearInterval(animTimer); animTimer = null; }}
  btnRun.disabled = false;
  statusChip.textContent = "BEFORE: Unsorted";
  statusChip.classList.remove("done");
  document.getElementById('treeCount').textContent = `${{SIM.unsorted_bodies.length}} raw bodies`;
  treeScroll.innerHTML = `<div class="root-node">📦 RootPart (${{SIM.assembly_title}})</div>`;
  SIM.unsorted_bodies.forEach(b => {{
    const el = document.createElement('div');
    el.className = 'body-item';
    const wtBadge = b.watertight ? '' : ' ⚠️open';
    el.innerHTML = `<span>🧊 ${{b.stem}}${{wtBadge}}</span><span style="color:#64748b">${{b.dims[0]}}mm</span>`;
    el.onclick = () => focusGroup(b.group_idx, b.filename);
    treeScroll.appendChild(el);
  }});
  consoleLog.textContent = ">>> Ready. Loaded script: spaceclaim/run_ai_substructuring_bridge.py\\n>>> Click [▶ Run AI Script] to simulate real-time Structure Tree substructuring...";
}}

function runSimulation() {{
  btnRun.disabled = true;
  statusChip.textContent = "RUNNING AI BRIDGE...";
  statusChip.classList.remove("done");
  treeScroll.innerHTML = `<div class="root-node">📦 RootPart (${{SIM.assembly_title}})</div>`;
  consoleLog.textContent = ">>> [1/3] Exporting " + SIM.unsorted_bodies.length + " bodies from SpaceClaim RootPart to temp STL...";
  appendLog(">>> [2/3] Invoking external Python v2 Geometry AI (D2 + Normals + Principal-Axis OBB + Hole Repair)...");
  appendLog(">>>       Discovered " + SIM.metrics.discovered_shape_clusters + " shape clusters (Silhouette=" + SIM.metrics.shape_silhouette_score + ") -> " + SIM.groups.length + " annotated size subgroups.");
  appendLog(">>> [3/3] Creating components & sorting bodies in Structure Tree...");

  let idx = 0;
  let movedTotal = 0;
  animTimer = setInterval(() => {{
    if (idx >= SIM.groups.length) {{
      clearInterval(animTimer);
      animTimer = null;
      statusChip.textContent = "DONE: Auto-Annotated (" + SIM.groups.length + " groups)";
      statusChip.classList.add("done");
      appendLog(">>> ============ Real-time AI Substructuring Finished ============");
      btnRun.disabled = false;
      return;
    }}
    const g = SIM.groups[idx];
    movedTotal += g.count;
    document.getElementById('treeCount').textContent = `${{idx + 1}}/${{SIM.groups.length}} groups (${{movedTotal}} bodies)`;

    const folder = document.createElement('div');
    folder.className = 'comp-folder';
    folder.innerHTML = `
      <div class="comp-hdr" style="border-left-color:${{g.color}}">
        <div>
          <div class="comp-name">📁 ${{g.spaceclaim_component}}</div>
          <div class="comp-sub">${{g.subtitle}}</div>
        </div>
        <span class="comp-badge">${{g.count}}</span>
      </div>
      <div class="comp-children">
        ${{g.members.map(m => `<div class="body-item" style="padding-left:6px"><span>🧊 ${{m}}</span></div>`).join('')}}
      </div>
    `;
    const curIdx = idx;
    folder.querySelector('.comp-hdr').onclick = () => {{
      folder.classList.toggle('open');
      focusGroup(curIdx);
    }};
    treeScroll.appendChild(folder);
    treeScroll.scrollTop = treeScroll.scrollHeight;

    appendLog(`>>> ComponentHelper.CreateNewComponent(root) -> RenameObject.Execute("${{g.spaceclaim_component}}")`);
    appendLog(`    MoveBodiesToComponent(${{g.count}} bodies) | ${{g.annotation}}`);
    focusGroup(curIdx);
    idx += 1;
  }}, 420);
}}

btnRun.onclick = runSimulation;
btnReset.onclick = renderUnsortedTree;
setInterval(() => {{ if (!dragging) {{ rotY += 0.008; drawMesh(); }} }}, 30);
resizeCanvas();
renderUnsortedTree();
focusGroup(0);
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def run_local_simulation(
    input_path: Path,
    output_dir: Path,
    docs_dir: Path,
    feature_mode: str = "v2",
    assembly_title: str = "Complex_Industrial_Assembly.scdoc (Simulated)",
    n_shape_clusters: Optional[int] = None,
) -> Tuple[Dict[str, float], Path]:
    """Run universal CAD import + v2 clustering + SpaceClaim local simulator export."""
    staging = output_dir / "imported_stl"
    mesh_dir = import_cad_source(input_path, staging)

    records, annotations, metrics, X_shape_scaled = run_unsupervised_annotation(
        mesh_dir,
        n_shape_clusters=n_shape_clusters,
        feature_mode=feature_mode,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    payload = build_bridge_payload(annotations, metrics)
    (output_dir / "bridge_result.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_bom_markdown(annotations, metrics, output_dir / "complex_bom_report.md")
    (output_dir / "annotated_spaceclaim_script.py").write_text(
        generate_annotated_spaceclaim_script(annotations), encoding="utf-8"
    )

    save_clustering_overview_plot(
        records, annotations, X_shape_scaled, docs_dir / "complex_clustering_overview.png"
    )
    save_annotated_gallery(
        mesh_dir, annotations, docs_dir / "complex_annotated_gallery.png"
    )

    sim_html = output_dir / "spaceclaim_sim_viewer.html"
    save_spaceclaim_simulator_html(
        mesh_dir, records, annotations, metrics, sim_html, assembly_title=assembly_title
    )
    return metrics, sim_html


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SpaceClaim AI Bridge Backend & Local Interactive Simulator"
    )
    parser.add_argument("--bridge-input", type=str, default=None, help="STL folder exported by SpaceClaim")
    parser.add_argument("--bridge-output", type=str, default=None, help="Output JSON path for SpaceClaim bridge")
    parser.add_argument("--input", type=str, default=None, help="Custom CAD folder or multi-body STL file")
    parser.add_argument("--mode", choices=["complex", "basic"], default="complex")
    parser.add_argument("--feature-mode", choices=["v1", "v2"], default="v2")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    # Mode 1: Invoked directly by SpaceClaim IronPython bridge script
    if args.bridge_input and args.bridge_output:
        mesh_dir = Path(args.bridge_input)
        _, annotations, metrics, _ = run_unsupervised_annotation(
            mesh_dir, feature_mode=args.feature_mode
        )
        payload = build_bridge_payload(annotations, metrics)
        out_json = Path(args.bridge_output)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Bridge complete: {metrics}")
        return

    # Mode 2: Local SpaceClaim Simulator
    output_dir = project_root / "outputs"
    docs_dir = project_root / "docs"

    if args.input:
        in_path = Path(args.input)
        title = f"{in_path.name} (Local SpaceClaim Sim)"
    elif args.mode == "basic":
        in_path = project_root / "data" / "cad_dataset" / "meshes"
        title = "Basic_6Class_Assembly.scdoc (Simulated)"
    else:
        complex_dir = project_root / "data" / "complex_cad_dataset"
        if not (complex_dir / "metadata.csv").exists():
            generate_complex_dataset(complex_dir, samples_per_class=25, seed=2026)
        in_path = complex_dir / "meshes"
        title = "Complex_Industrial_Assembly.scdoc (Simulated)"

        # Run v1 vs v2 ablation on complex dataset
        ablation = run_v1_vs_v2_ablation(
            complex_dir,
            [output_dir / "v1_vs_v2_ablation.png", docs_dir / "v1_vs_v2_ablation.png"],
        )
        print("=== v1 vs v2 Feature Ablation (Complex CAD + 15% Damaged Meshes) ===")
        for m_name, m_stats in ablation.items():
            print(f"  {m_name}: {m_stats}")

    metrics, sim_html = run_local_simulation(
        in_path, output_dir, docs_dir, feature_mode=args.feature_mode, assembly_title=title
    )
    print("\n=== Local SpaceClaim Simulation Summary ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"\nInteractive SpaceClaim Simulator HTML: {sim_html}")


if __name__ == "__main__":
    main()
