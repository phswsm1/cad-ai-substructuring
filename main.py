"""Main entry point: Run Complex CAD v2 AI Auto-Annotation & SpaceClaim Local Simulator.

Examples:
    python main.py                              # Complex 6-part industrial CAD + SpaceClaim Simulator
    python main.py --mode basic                 # Original 6-part basic CAD dataset
    python main.py --input "C:\\path\\to\\cad"  # Any custom STL/OBJ folder or multi-body STL file
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path even if executed directly via VS Code Run button
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cad_generator import generate_dataset
from src.cad_importer import generate_complex_dataset
from src.spaceclaim_simulator import run_local_simulation, run_v1_vs_v2_ablation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-Driven 3D CAD Auto-Substructuring & SpaceClaim Local Simulator"
    )
    parser.add_argument(
        "--mode",
        choices=["complex", "basic"],
        default="complex",
        help="Built-in dataset to simulate when --input is not specified (default: complex)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a custom folder of .stl/.obj files or a single multi-body .stl assembly",
    )
    parser.add_argument(
        "--feature-mode",
        choices=["v1", "v2"],
        default="v2",
        help="Feature engine version: v1 (10 base) or v2 (30 D2+Normal+Guard, default)",
    )
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / "outputs"
    docs_dir = PROJECT_ROOT / "docs"

    if args.input:
        input_path = Path(args.input)
        title = f"{input_path.name} (Custom CAD — SpaceClaim Sim)"
    elif args.mode == "basic":
        ds_dir = PROJECT_ROOT / "data" / "cad_dataset"
        if not (ds_dir / "meshes").exists() or not any((ds_dir / "meshes").glob("*.stl")):
            print("Generating basic 6-part CAD dataset...")
            generate_dataset(ds_dir, samples_per_class=40, seed=42)
        input_path = ds_dir / "meshes"
        title = "Basic_6Class_Assembly.scdoc (Simulated)"
    else:
        ds_dir = PROJECT_ROOT / "data" / "complex_cad_dataset"
        if not (ds_dir / "metadata.csv").exists():
            print("Generating complex industrial CAD dataset (with 15% non-watertight defects)...")
            generate_complex_dataset(ds_dir, samples_per_class=25, seed=2026)
        input_path = ds_dir / "meshes"
        title = "Complex_Industrial_Assembly.scdoc (Simulated)"

        ablation = run_v1_vs_v2_ablation(
            ds_dir,
            [output_dir / "v1_vs_v2_ablation.png", docs_dir / "v1_vs_v2_ablation.png"],
        )
        print("=== v1 vs v2 Ablation Study (Complex CAD) ===")
        for ver, stats in ablation.items():
            print(f"  {ver}: {stats}")

    metrics, sim_html = run_local_simulation(
        input_path,
        output_dir,
        docs_dir,
        feature_mode=args.feature_mode,
        assembly_title=title,
    )
    print("\n=== Auto-Annotation Summary ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\nOpen the interactive SpaceClaim Local Simulator in your browser:")
    print(f'  start "{sim_html}"')


if __name__ == "__main__":
    main()
