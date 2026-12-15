#!/usr/bin/env python3
"""Render transparent PyMOL 3D overlays for P71447 (beta-PGM) into figures_manuscript/assets/.

Crystal pair (conformation_screening/data_external/): 2WFA.cif (open) & 2WF5.cif (closed).
Selected AF3 pair (local extracted_structures/ or Downloads zip):
  seed-139_sample-2.cif (open) & seed-115_sample-3.cif (closed).
Both overlays share identical Core-domain alignment (residues 1-15, 89-221), camera view, and crop.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from PIL import Image

CS_ROOT = Path(__file__).resolve().parents[2]
AF3_ROOT = CS_ROOT.parent
OUT_ASSETS = CS_ROOT / "results" / "budget_screening" / "figures_manuscript" / "assets"
PYMOL_BIN = Path(
    os.environ.get("PYMOL_BIN")
    or shutil.which("pymol")
    or "/Applications/PyMOL.app/Contents/MacOS/PyMOL"
)
ZIP_PATH = Path(
    os.environ.get("AF3_SELECTED_PREDICTIONS_ZIP")
    or (Path.home() / "Downloads" / "selected_structure_predictions (1).zip")
)


def main() -> None:
    OUT_ASSETS.mkdir(parents=True, exist_ok=True)
    if not PYMOL_BIN.exists():
        raise FileNotFoundError(f"PyMOL binary not found: {PYMOL_BIN}")

    c_open = CS_ROOT / "data_external" / "2WFA.cif"
    c_closed = CS_ROOT / "data_external" / "2WF5.cif"
    p_open_local = AF3_ROOT / "results" / "pymol" / "extracted_structures" / "seed-139_sample-2.cif"
    p_closed_local = AF3_ROOT / "results" / "pymol" / "extracted_structures" / "seed-115_sample-3.cif"

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        p_open, p_closed = p_open_local, p_closed_local
        if not (p_open.exists() and p_closed.exists()):
            with zipfile.ZipFile(ZIP_PATH) as zf:
                if not p_open.exists():
                    p_open = tmp / "seed-139_sample-2.cif"
                    p_open.write_bytes(
                        zf.read("selected_structure_predictions/beta_phosphoglucomutase/2wfa_A/unperturbed_af3/seed-139_sample-2.cif")
                    )
                if not p_closed.exists():
                    p_closed = tmp / "seed-115_sample-3.cif"
                    p_closed.write_bytes(
                        zf.read("selected_structure_predictions/beta_phosphoglucomutase/2wf5_A/unperturbed_af3/seed-115_sample-3.cif")
                    )

        out_cryst = OUT_ASSETS / "p71447_crystal_overlay.png"
        out_af3 = OUT_ASSETS / "p71447_af3_overlay.png"

        pml_script = f"""
reinitialize
bg_color white
set ray_opaque_background, 0
set orthoscopic, 1
set antialias, 2
set ray_shadow, 0
set ray_trace_mode, 1
set ray_trace_gain, 0.06
set ray_trace_color, grey25
set ambient, 0.40
set direct, 0.50
set spec_reflect, 0.16
set spec_power, 200
set cartoon_fancy_helices, 1
set cartoon_flat_sheets, 1
set cartoon_smooth_loops, 1
set cartoon_highlight_color, grey90
set cartoon_oval_length, 1.15
set cartoon_oval_width, 0.25

load "{c_closed}", exp_closed
load "{c_open}", exp_open
load "{p_closed}", af3_closed
load "{p_open}", af3_open

remove not polymer.protein
remove (exp_closed or exp_open) and not chain A
remove (exp_closed or exp_open) and not (alt ""+A)
alter (exp_closed or exp_open), alt=""

align exp_open and (resi 1-15+89-221) and name CA, exp_closed and (resi 1-15+89-221) and name CA
align af3_closed and (resi 1-15+89-221) and name CA, exp_closed and (resi 1-15+89-221) and name CA
align af3_open and (resi 1-15+89-221) and name CA, exp_closed and (resi 1-15+89-221) and name CA

set_color npg_core, [0.815, 0.845, 0.875]
set_color npg_closed, [0.235, 0.329, 0.533]
set_color npg_open, [0.902, 0.294, 0.208]
set_color npg_teal, [0.000, 0.627, 0.529]

hide everything
color npg_core, (exp_closed or exp_open or af3_closed or af3_open) and (resi 1-15+89-221)
color npg_closed, (exp_closed or af3_closed) and resi 16-88
color npg_open, (exp_open or af3_open) and resi 16-88

set sphere_scale, 0.75
set dash_width, 3.2
set dash_gap, 0.30
set dash_radius, 0.16

orient (exp_closed or exp_open or af3_closed or af3_open)
turn z, 14
turn y, -20
turn x, 6
zoom (exp_closed or exp_open or af3_closed or af3_open), 0.8

python
from pymol import cmd
shared_view = cmd.get_view()
cmd.distance("cryst_cleft_open", "exp_open and resi 54 and name CA", "exp_open and resi 145 and name CA")
cmd.distance("cryst_cleft_closed", "exp_closed and resi 54 and name CA", "exp_closed and resi 145 and name CA")
cmd.distance("af3_cleft_open", "af3_open and resi 54 and name CA", "af3_open and resi 145 and name CA")
cmd.distance("af3_cleft_closed", "af3_closed and resi 54 and name CA", "af3_closed and resi 145 and name CA")
cmd.hide("labels", "cryst_cleft_open cryst_cleft_closed af3_cleft_open af3_cleft_closed")
cmd.color("npg_open", "cryst_cleft_open af3_cleft_open")
cmd.color("npg_closed", "cryst_cleft_closed af3_cleft_closed")

cmd.disable("all")
cmd.enable("exp_closed"); cmd.enable("exp_open")
cmd.enable("cryst_cleft_open"); cmd.enable("cryst_cleft_closed")
cmd.show("cartoon", "exp_closed exp_open")
cmd.show("spheres", "(exp_closed or exp_open) and (resi 54+145) and name CA")
cmd.color("npg_open", "exp_open and resi 54 and name CA")
cmd.color("npg_closed", "exp_closed and resi 54 and name CA")
cmd.color("npg_teal", "(exp_closed or exp_open) and resi 145 and name CA")
cmd.set_view(shared_view)
cmd.ray(1600, 1280)
cmd.png("{out_cryst}", dpi=450)

cmd.disable("all")
cmd.enable("af3_closed"); cmd.enable("af3_open")
cmd.enable("af3_cleft_open"); cmd.enable("af3_cleft_closed")
cmd.show("cartoon", "af3_closed af3_open")
cmd.show("spheres", "(af3_closed or af3_open) and (resi 54+145) and name CA")
cmd.color("npg_open", "af3_open and resi 54 and name CA")
cmd.color("npg_closed", "af3_closed and resi 54 and name CA")
cmd.color("npg_teal", "(af3_closed or af3_open) and resi 145 and name CA")
cmd.set_view(shared_view)
cmd.ray(1600, 1280)
cmd.png("{out_af3}", dpi=450)
python end
quit
"""
        pml_path = tmp / "render_p71447.pml"
        pml_path.write_text(pml_script, encoding="utf-8")
        subprocess.run([str(PYMOL_BIN), "-cq", str(pml_path)], capture_output=True, text=True, check=True)

        # Shared tight crop across crystal & AF3 overlays to guarantee 100% identical scale
        imgs = [Image.open(out_cryst).convert("RGBA"), Image.open(out_af3).convert("RGBA")]
        bboxes = [im.getbbox() for im in imgs]
        pad = 28
        x0 = max(0, min(b[0] for b in bboxes if b) - pad)
        y0 = max(0, min(b[1] for b in bboxes if b) - pad)
        x1 = min(imgs[0].width, max(b[2] for b in bboxes if b) + pad)
        y1 = min(imgs[0].height, max(b[3] for b in bboxes if b) + pad)
        for p, im in zip((out_cryst, out_af3), imgs):
            im.crop((x0, y0, x1, y1)).save(p, dpi=(450, 450))
            print(f"Rendered: {p.name} ({x1 - x0}x{y1 - y0}, {p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
