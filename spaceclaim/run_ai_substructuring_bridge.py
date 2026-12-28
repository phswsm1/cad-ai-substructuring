# Python Script, API Version = V23
# =============================================================================
# ANSYS SpaceClaim <-> External Python AI Bridge (Real-time Auto-Substructuring)
# =============================================================================
# Usage inside ANSYS SpaceClaim (Lab PC):
#   1. Open any complex CAD assembly (.scdoc / .step / .igs).
#   2. Set PYTHON_EXE and PROJECT_ROOT below to match your PC path.
#   3. Open Script Editor and click Run (Play).
#   4. Watch Structure Tree auto-populate with shape/size subtitle components!
# =============================================================================

import json
import os
import tempfile
import System
from System.Diagnostics import Process, ProcessStartInfo

# ---- Configure paths for your workstation ----
PROJECT_ROOT = r"C:\Users\박경민\.gemini\antigravity\scratch\cad-ai-substructuring"
PYTHON_EXE = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")


def export_all_bodies_to_stl(temp_dir):
    """Export every solid body in the active SpaceClaim RootPart as an individual STL."""
    root = GetRootPart()
    bodies = root.GetAllBodies()
    exported = {}

    for idx, body in enumerate(bodies):
        raw_name = body.GetName()
        safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in raw_name)
        if not safe_name:
            safe_name = "Body_{0:04d}".format(idx + 1)
        # Keep unique filename even when SpaceClaim has duplicate body names
        stl_stem = "{0}__{1:04d}".format(safe_name, idx)
        stl_path = os.path.join(temp_dir, stl_stem + ".stl")

        # Select single body and export STL
        sel = Selection.Create(body)
        options = ExportOptions.Create()
        DocumentSave.Execute(stl_path, options)
        exported[stl_stem] = body

    return exported


def invoke_external_ai_engine(stl_dir, result_json_path):
    """Invoke external CPython 3.11 AI engine via .NET Process and wait for result.json."""
    psi = ProcessStartInfo()
    psi.FileName = PYTHON_EXE
    psi.Arguments = '-m src.spaceclaim_simulator --bridge-input "{0}" --bridge-output "{1}"'.format(
        stl_dir, result_json_path
    )
    psi.WorkingDirectory = PROJECT_ROOT
    psi.UseShellExecute = False
    psi.RedirectStandardOutput = True
    psi.RedirectStandardError = True
    psi.CreateNoWindow = True

    proc = Process.Start(psi)
    stdout = proc.StandardOutput.ReadToEnd()
    stderr = proc.StandardError.ReadToEnd()
    proc.WaitForExit()

    if stdout:
        print(stdout)
    if proc.ExitCode != 0:
        raise RuntimeError("External AI Engine failed:\n" + stderr)


def apply_ai_groups_realtime(result_json_path, stem_to_body):
    """Create auto-annotated subtitle components and move SpaceClaim bodies in real time."""
    with open(result_json_path, "r") as f:
        payload = json.load(f)

    root = GetRootPart()
    print("=== Real-time SpaceClaim AI Substructuring ===")
    for group in payload.get("groups", []):
        comp_name = group["spaceclaim_component"]
        subtitle = group["subtitle"]
        members = group["members"]

        selection = PartSelection.Create(root)
        ComponentHelper.CreateNewComponent(selection, None)
        last_idx = root.Components.Count - 1
        selection_part = PartSelection.Create(root.Components[last_idx].Content)
        RenameObject.Execute(selection_part, comp_name)

        matched_bodies = []
        for fname in members:
            stem = os.path.splitext(fname)[0]
            if stem in stem_to_body:
                matched_bodies.append(stem_to_body[stem])

        if matched_bodies:
            selections = Selection.Create(matched_bodies)
            target_comp = Selection.Create(root.GetAllComponents(comp_name))
            ComponentHelper.MoveBodiesToComponent(selections, target_comp, False, None)

        print("  [OK] " + subtitle + " -> " + comp_name)

    print("============ Real-time AI Substructuring Finished ============")


def main():
    work_dir = tempfile.mkdtemp(prefix="sc_ai_bridge_")
    stl_dir = os.path.join(work_dir, "bodies_stl")
    os.makedirs(stl_dir)
    result_json = os.path.join(work_dir, "ai_result.json")

    print("[1/3] Exporting SpaceClaim bodies to temporary STL folder...")
    stem_to_body = export_all_bodies_to_stl(stl_dir)
    print("      Exported {0} bodies.".format(len(stem_to_body)))

    print("[2/3] Running External Python v2 Geometry AI Engine...")
    invoke_external_ai_engine(stl_dir, result_json)

    print("[3/3] Building annotated component tree in SpaceClaim...")
    apply_ai_groups_realtime(result_json, stem_to_body)


main()
