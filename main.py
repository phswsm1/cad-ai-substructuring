"""Main entry point: Run CAD Unsupervised Clustering, Auto-Annotation & Viewer."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path even if executed directly via VS Code Run button
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cad_generator import generate_dataset
from src.unsupervised_annotator import main as run_annotator


def main() -> None:
    dataset_dir = PROJECT_ROOT / "data" / "cad_dataset"
    mesh_dir = dataset_dir / "meshes"

    if not mesh_dir.exists() or not any(mesh_dir.glob("*.stl")):
        print("Generating synthetic 3D CAD dataset...")
        generate_dataset(dataset_dir, samples_per_class=40, seed=42)

    run_annotator()
    viewer = PROJECT_ROOT / "outputs" / "cad_cluster_viewer.html"
    print("\nTip: Open the interactive 3D viewer in your browser:")
    print(f"  start \"{viewer}\"")


if __name__ == "__main__":
    main()
