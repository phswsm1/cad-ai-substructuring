"""Main entry point: v3 STEP Assembly Disassembler + v2 AI Substructuring + Local Simulator.

Examples:
    python main.py                                    # v3: Single .STEP assembly -> individual .step parts in subtitle folders
    python main.py --input "C:\\path\\assembly.step"  # Disassemble & annotate ANY .step/.stp assembly file
    python main.py --mode complex                     # v2: 150 complex STL parts (15% damaged) + v1/v2 ablation
    python main.py --mode basic                       # v1: 240 basic 6-class STL parts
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
from src.step_disassembler import generate_sample_step_assembly, run_step_assembly_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-Driven 3D CAD Assembly Disassembler & Auto-Annotation System (v3)"
    )
    parser.add_argument(
        "--mode",
        choices=["step", "complex", "basic"],
        default="step",
        help="Built-in workflow when --input is omitted (default: step)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a .step/.stp assembly file, a multi-body .stl, or a folder of meshes",
    )
    parser.add_argument(
        "--feature-mode",
        choices=["v1", "v2"],
        default="v2",
        help="Geometry feature engine version (default: v2)",
    )
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / "outputs"
    docs_dir = PROJECT_ROOT / "docs"

    # Case 1: Custom .step/.stp file or default --mode step
    if args.input and Path(args.input).suffix.lower() in (".step", ".stp"):
        step_path = Path(args.input)
        metrics, organized_dir, sim_html = run_step_assembly_pipeline(
            step_path, output_dir, docs_dir, feature_mode=args.feature_mode
        )
        print("\n=== v3 STEP Disassembly & Auto-Annotation Summary ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        print(f"\nOrganized individual .step folders:\n  explorer \"{organized_dir}\"")
        print(f"Interactive SpaceClaim Local Simulator:\n  start \"{sim_html}\"")
        return

    if not args.input and args.mode == "step":
        sample_step = PROJECT_ROOT / "data" / "sample_industrial_assembly.step"
        if not sample_step.exists():
            _, count = generate_sample_step_assembly(sample_step)
            print(f"Generated realistic 3D STEP assembly ({count} B-Rep solids): {sample_step}")
        metrics, organized_dir, sim_html = run_step_assembly_pipeline(
            sample_step, output_dir, docs_dir, feature_mode=args.feature_mode
        )
        print("\n=== v3 STEP Disassembly & Auto-Annotation Summary ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        print(f"\nOrganized individual .step folders:\n  explorer \"{organized_dir}\"")
        print(f"Interactive SpaceClaim Local Simulator:\n  start \"{sim_html}\"")
        return

    # Case 2: STL folder / multi-body STL / complex or basic modes
    if args.input:
        input_path = Path(args.input)
        title = f"{input_path.name} (Custom CAD — SpaceClaim Sim)"
    elif args.mode == "basic":
        ds_dir = PROJECT_ROOT / "data" / "cad_dataset"
        if not (ds_dir / "meshes").exists() or not any((ds_dir / "meshes").glob("*.stl")):
            generate_dataset(ds_dir, samples_per_class=40, seed=42)
        input_path = ds_dir / "meshes"
        title = "Basic_6Class_Assembly.scdoc (Simulated)"
    else:
        ds_dir = PROJECT_ROOT / "data" / "complex_cad_dataset"
        if not (ds_dir / "metadata.csv").exists():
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
    print(f'\nOpen the interactive SpaceClaim Local Simulator:\n  start "{sim_html}"')


if __name__ == "__main__":
    main()
