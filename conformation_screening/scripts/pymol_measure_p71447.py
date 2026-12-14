"""Headless PyMOL worker script for Task 14 P71447 measurements.
Invoked via: /Applications/PyMOL.app/Contents/MacOS/PyMOL -c -q -r scripts/pymol_measure_p71447.py -- <input_json> <output_json>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from pymol import cmd

OBS7 = [8, 10, 16, 49, 116, 145, 170]
OBS8 = [8, 10, 16, 49, 114, 116, 145, 170]
CHECK_RES = [8, 10, 16, 49, 54, 114, 115, 116, 145, 170]
CAP_RANGE = set(range(16, 89))
CORE_RANGE = set(range(1, 16)) | set(range(89, 222))


def get_clean_atom_keys(obj_name: str, sel: str) -> set[tuple[int, str]]:
    atoms = cmd.get_model(f"{obj_name} and ({sel})").atom
    return {(int(a.resi), a.name) for a in atoms if a.resi.lstrip("-").isdigit()}


def measure_one_structure(
    path: str,
    label: str,
    alt_choice: str = "A",
    common_atoms: set[tuple[int, str]] | None = None,
) -> dict:
    """Measure pre-superposition intact-monomer SASA (density 3 & 4), domain-occlusion SASA,
    21 pairwise CA distances among OBS7, Gln54-Lys145 CA distance, and cap-core geometry.
    """
    cmd.reinitialize()
    cmd.load(path, "raw_obj")

    # Select chain A, state 1, polymer protein heavy atoms only (exclude H, HOH, ligands, metals)
    # Keep alt '' or alt_choice (for crystal altlocs)
    base_sel = f"raw_obj and chain A and polymer.protein and not hydro and (alt ''+{alt_choice})"
    cmd.create("monomer", base_sel, 1, 1)
    cmd.delete("raw_obj")

    # Audit missing / extra atoms vs common_atoms if requested
    all_atoms = cmd.get_model("monomer").atom
    res_set = sorted({int(a.resi) for a in all_atoms if a.resi.lstrip("-").isdigit()})
    atom_keys = {(int(a.resi), a.name) for a in all_atoms if a.resi.lstrip("-").isdigit()}

    # If common_atoms restriction is active, remove atoms not in common_atoms
    if common_atoms is not None:
        keep_resis = sorted({r for r, _ in common_atoms})
        # Remove any atom whose (resi, name) is not in common_atoms
        drop_indices = []
        for a in all_atoms:
            ri = int(a.resi) if a.resi.lstrip("-").isdigit() else -999
            if (ri, a.name) not in common_atoms:
                drop_indices.append(a.index)
        if drop_indices:
            # Remove in chunks to avoid giant selection strings
            for s in range(0, len(drop_indices), 200):
                chunk = "+".join(str(x) for x in drop_indices[s : s + 200])
                cmd.remove(f"monomer and index {chunk}")

    # Verify residue names & heavy atom counts for observed residues
    res_audit = {}
    for r in CHECK_RES:
        ratoms = cmd.get_model(f"monomer and resi {r}").atom
        rns = sorted({a.resn for a in ratoms})
        res_audit[str(r)] = {"resn": rns[0] if rns else "MISSING", "n_heavy": len(ratoms)}

    # SASA protocol: dot_solvent=1, solvent_radius=1.4, dot_density=3 and 4, load_b=0 (preserves B-factor)
    cmd.set("dot_solvent", 1)
    cmd.set("solvent_radius", 1.4)

    sasa_res: dict[str, dict] = {}
    for dens in (3, 4):
        cmd.set("dot_density", dens)
        per_res = {}
        for r in sorted(set(OBS8 + [54])):
            per_res[str(r)] = float(cmd.get_area(f"monomer and resi {r}", state=1, load_b=0))
        sel7 = "+".join(str(r) for r in OBS7)
        sel8 = "+".join(str(r) for r in OBS8)
        sum7_direct = float(cmd.get_area(f"monomer and resi {sel7}", state=1, load_b=0))
        sum7_parts = sum(per_res[str(r)] for r in OBS7)
        sum8_direct = float(cmd.get_area(f"monomer and resi {sel8}", state=1, load_b=0))
        sum8_parts = sum(per_res[str(r)] for r in OBS8)
        if abs(sum7_direct - sum7_parts) > 1e-2 or abs(sum8_direct - sum8_parts) > 1e-2:
            raise AssertionError(f"SASA additivity mismatch in {label} dens={dens}: {sum7_direct} vs {sum7_parts}")
        sasa_res[f"d{dens}"] = {
            "per_res": {k: round(v, 4) for k, v in per_res.items()},
            "sum7_direct": round(sum7_direct, 4),
            "sum7_parts": round(sum7_parts, 4),
            "sum8_with_Ser114_direct": round(sum8_direct, 4),
            "sum8_with_Ser114_parts": round(sum8_parts, 4),
        }

    # Optional domain-occlusion SASA (coordinates fixed; isolated own-domain SASA minus intact-monomer SASA at density 3)
    cmd.set("dot_density", 3)
    cmd.create("cap_only", "monomer and resi 16-88", 1, 1)
    cmd.create("core_only", "monomer and (resi 1-15 or resi 89-221)", 1, 1)
    occ_per_res = {}
    for r in OBS8:
        dom_obj = "cap_only" if r in CAP_RANGE else "core_only"
        iso_a = float(cmd.get_area(f"{dom_obj} and resi {r}", state=1, load_b=0))
        intact_a = sasa_res["d3"]["per_res"][str(r)]
        occ_per_res[str(r)] = round(iso_a - intact_a, 4)
    occ_sum7 = round(sum(occ_per_res[str(r)] for r in OBS7), 4)
    occ_sum8 = round(sum(occ_per_res[str(r)] for r in OBS8), 4)
    cmd.delete("cap_only")
    cmd.delete("core_only")

    # CA coordinates & pairwise distances
    ca_atoms = cmd.get_model("monomer and name CA").atom
    ca_map = {int(a.resi): (float(a.coord[0]), float(a.coord[1]), float(a.coord[2])) for a in ca_atoms if a.resi.lstrip("-").isdigit()}

    def dist3(r1: int, r2: int) -> float:
        p1, p2 = ca_map[r1], ca_map[r2]
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)

    pairs21 = {}
    for i_idx, ri in enumerate(OBS7):
        for rj in OBS7[i_idx + 1 :]:
            pairs21[f"{ri}-{rj}"] = round(dist3(ri, rj), 4)
    q54_k145 = round(dist3(54, 145), 4)

    # Cap/core centroid distance & hinge angle (using common core residues available)
    cap_pts = [ca_map[r] for r in sorted(CAP_RANGE) if r in ca_map]
    core_pts = [ca_map[r] for r in sorted(CORE_RANGE) if r in ca_map]
    hinge_pts = [ca_map[r] for r in (15, 16, 88, 89) if r in ca_map]

    def centroid(pts: list[tuple[float, float, float]]) -> tuple[float, float, float]:
        n = float(len(pts))
        return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n, sum(p[2] for p in pts) / n)

    c_cap = centroid(cap_pts)
    c_core = centroid(core_pts)
    c_hng = centroid(hinge_pts)
    cent_dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(c_cap, c_core)))
    v1 = [a - b for a, b in zip(c_cap, c_hng)]
    v2 = [a - b for a, b in zip(c_core, c_hng)]
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    cos_a = max(-1.0, min(1.0, sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)))
    hinge_deg = math.degrees(math.acos(cos_a))

    return {
        "label": label,
        "alt_choice": alt_choice,
        "common_atoms_restricted": common_atoms is not None,
        "n_residues_present": len(res_set),
        "residue_range": [min(res_set), max(res_set)],
        "n_heavy_atoms": len(cmd.get_model("monomer").atom),
        "res_audit": res_audit,
        "sasa": sasa_res,
        "domain_occlusion_d3_per_res": occ_per_res,
        "domain_occlusion_d3_sum7": occ_sum7,
        "domain_occlusion_d3_sum8": occ_sum8,
        "pairs21_ca_A": pairs21,
        "Gln54_Lys145_ca_A": q54_k145,
        "Asp8_Arg49_ca_A": pairs21["8-49"],
        "cap_core_centroid_dist_A": round(cent_dist, 4),
        "cap_hinge_core_angle_deg": round(hinge_deg, 3),
        "atom_keys_count": len(atom_keys),
    }


def measure_core_alignment_rmsd(path_open: str, path_closed: str, alt_choice: str = "A") -> dict:
    """Align chain A core domain (1-15, 89-221) reporting BOTH full-Calpha (cycles=0) and
    iterative outlier-rejected (cycles=5, default PyMOL align) RMSDs.
    """
    cmd.reinitialize()
    cmd.load(path_open, "s_open")
    cmd.load(path_closed, "s_closed")
    sel_o = f"s_open and chain A and polymer.protein and (resi 1-15 or resi 89-221) and name CA and (alt ''+{alt_choice})"
    sel_c = f"s_closed and chain A and polymer.protein and (resi 1-15 or resi 89-221) and name CA and (alt ''+{alt_choice})"
    res_all = cmd.align(sel_o, sel_c, cycles=0)
    cmd.reinitialize()
    cmd.load(path_open, "s_open")
    cmd.load(path_closed, "s_closed")
    res_iter = cmd.align(sel_o, sel_c, cycles=5)
    return {
        "full_core_rmsd_A": round(float(res_all[0]), 4),
        "full_core_n_ca": int(res_all[1]),
        "iter_core_rmsd_A": round(float(res_iter[0]), 4),
        "iter_core_n_ca": int(res_iter[1]),
    }


def inspect_nearby_altlocs_and_missing(path_2wfa: str, path_2wf5: str) -> dict:
    """Audit sequence mapping, missing residues/atoms, and altlocs near observed residues (<= 8 A)."""
    cmd.reinitialize()
    cmd.load(path_2wfa, "wfa")
    cmd.load(path_2wf5, "wfs")
    sel_a = "wfa and chain A and polymer.protein and not hydro and (alt ''+A)"
    sel_b = "wfs and chain A and polymer.protein and not hydro and (alt ''+A)"
    keys_a = get_clean_atom_keys("wfa", "chain A and polymer.protein and not hydro and (alt ''+A)")
    keys_b = get_clean_atom_keys("wfs", "chain A and polymer.protein and not hydro and (alt ''+A)")
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)
    common = keys_a & keys_b

    obs_sel = "+".join(str(r) for r in sorted(set(OBS8 + [54])))
    near_alts = {}
    for nm in ("wfa", "wfs"):
        near = cmd.get_model(f"byres ({nm} and chain A and polymer.protein within 8.0 of ({nm} and chain A and resi {obs_sel}))").atom
        alt_res = sorted({(int(a.resi), a.resn, a.alt) for a in near if a.alt})
        near_alts[nm] = alt_res

    return {
        "n_heavy_2WFA_altA": len(keys_a),
        "n_heavy_2WF5_altA": len(keys_b),
        "n_common_heavy_atoms": len(common),
        "atoms_only_in_2WFA_count": len(only_a),
        "atoms_only_in_2WFA_resis": sorted({r for r, _ in only_a}),
        "atoms_only_in_2WF5_count": len(only_b),
        "atoms_only_in_2WF5_resis": sorted({r for r, _ in only_b}),
        "nearby_altlocs_within_8A": near_alts,
        "common_atoms_list": sorted(common),
    }


def main() -> None:
    # Arguments after "--"
    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1 :]
    else:
        args = sys.argv[1:]
    in_json, out_json = Path(args[0]), Path(args[1])
    req = json.loads(in_json.read_text(encoding="utf-8"))

    exp_2wfa = req["exp_2wfa"]
    exp_2wf5 = req["exp_2wf5"]
    audit_exp = inspect_nearby_altlocs_and_missing(exp_2wfa, exp_2wf5)
    common_atoms = {(int(r), str(an)) for r, an in audit_exp["common_atoms_list"]}

    results = {
        "experimental_atom_audit": {k: v for k, v in audit_exp.items() if k != "common_atoms_list"},
        "exp_2WFA_altA": measure_one_structure(exp_2wfa, "2WFA_exp_altA", alt_choice="A", common_atoms=None),
        "exp_2WF5_altA": measure_one_structure(exp_2wf5, "2WF5_exp_altA", alt_choice="A", common_atoms=None),
        "exp_2WFA_altB": measure_one_structure(exp_2wfa, "2WFA_exp_altB", alt_choice="B", common_atoms=None),
        "exp_2WF5_altB": measure_one_structure(exp_2wf5, "2WF5_exp_altB", alt_choice="B", common_atoms=None),
        "exp_2WFA_common_atoms": measure_one_structure(exp_2wfa, "2WFA_exp_common", alt_choice="A", common_atoms=common_atoms),
        "exp_2WF5_common_atoms": measure_one_structure(exp_2wf5, "2WF5_exp_common", alt_choice="A", common_atoms=common_atoms),
        "rmsd_exp_2WFA_vs_2WF5": measure_core_alignment_rmsd(exp_2wfa, exp_2wf5, alt_choice="A"),
        "rmsd_example_open_vs_closed": measure_core_alignment_rmsd(req["example_open"], req["example_closed"], alt_choice="A"),
        "rmsd_example_open_vs_2WFA": measure_core_alignment_rmsd(req["example_open"], exp_2wfa, alt_choice="A"),
        "rmsd_example_closed_vs_2WF5": measure_core_alignment_rmsd(req["example_closed"], exp_2wf5, alt_choice="A"),
        "selected_predictions": [],
    }

    for item in req["selected_predictions"]:
        m_full = measure_one_structure(item["path"], item["name"], alt_choice="A", common_atoms=None)
        m_full["archive_dir_state"] = item["archive_dir_state"]
        m_full["seed"] = item["seed"]
        m_full["sample"] = item["sample"]
        m_full["sha256"] = item["sha256"]
        results["selected_predictions"].append(m_full)

    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
