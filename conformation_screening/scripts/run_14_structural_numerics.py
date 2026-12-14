#!/usr/bin/env python3
"""Task 14 (Numerical Part):
1. P71447 (Lactococcus lactis beta-PGM):
   - Same-group scoring verification of vanilla seed-139 (5 candidates).
   - 20 selected unperturbed_af3 predictions (10 in 2wfa_A, 10 in 2wf5_A): key & SHA-256 dedup,
     disjoint seed check, main-protocol re-classification.
   - Headless PyMOL SASA (density 3 & 4, intact monomer, no H/ligand/metal, 7-res + Ser114 8-res
     sensitivity + domain occlusion), 21 pairwise CA distances + Gln54-Lys145 + core RMSD on:
     (a) experimental 2WFA vs 2WF5 (alt A, alt B, and common-atom sensitivity),
     (b) cross-seed example pair (seed-139_sample-2 open vs seed-115_sample-3 closed),
     (c) all 20 selected predictions (median/IQR open - closed, plus leave-2-examples-out check).
2. Extra experimental states (2/107 proteins only: DDX21 / Q9NR30 and SPCA1 / P98194) across ALL 4 modes:
   - Unit 1 (Single candidate): within max(t1,t2)<=0.8, count unique candidates hitting any extra ref
     at TM>0.9, per-ref hits, intersections, union, and remainder.
   - Unit 2 (5-candidate groups & actual selected pairs): fix t3 (DDX21=6L5N, SPCA1=8IWP), verify
     t3 similarity to designated refs & experimental CIF chain/range; evaluate supplementary event H
     at BOTH t3>0.9 (primary) and t3>tau (sensitivity); report G_ext = G or H, H fraction in G=0,
     and newly retained vs missed counts for r1+r2, r1+r5, r1+far.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import DOWNLOADS_DIR, append_run_log, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL, load_raw_proteins

PYMOL_BIN = Path("/Applications/PyMOL.app/Contents/MacOS/PyMOL")
OBS7 = [8, 10, 16, 49, 116, 145, 170]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_p71447_part(cache_dir: Path, tbl_dir: Path) -> dict:
    # 1. Verify P71447 vanilla seed-139 5 candidates from cache
    d_van = np.load(cache_dir / "mode_vanilla_float64.npz", allow_pickle=False)
    uids = d_van["uniprot_ids"]
    p_idx_p7 = int(np.where(uids == "P71447")[0][0])
    offs = d_van["protein_offsets"]
    s0, s1 = int(offs[p_idx_p7]), int(offs[p_idx_p7 + 1])

    seeds_p7 = d_van["group_seed"][s0:s1]
    g_139_local = int(np.where(seeds_p7 == 139)[0][0])
    g_139 = s0 + g_139_local
    rank_ord = d_van["rank_order"][g_139]
    r1_s = int(rank_ord[0])
    far_s = int(d_van["far_idx_clip"][g_139])

    seed139_rows = []
    for rk_pos, samp in enumerate(rank_ord, start=1):
        si = int(samp)
        seed139_rows.append(
            {
                "protein": "P71447",
                "mode": "vanilla",
                "seed": 139,
                "plddt_rank": rk_pos,
                "sample_id": si,
                "is_far_from_r1": int(si == far_s),
                "average_pLDDT": round(float(d_van["plddt64"][g_139, si]), 4),
                "pTM": round(float(d_van["ptm64"][g_139, si]), 4),
                "average_PAE": round(float(d_van["pae64"][g_139, si]), 4),
                "molprobity": round(float(d_van["molprobity64"][g_139, si]), 4),
                "D_from_r1_clip": round(float(d_van["d_clip64"][g_139, r1_s, si]), 5),
                "TM_2WFA_open": round(float(d_van["tm_ref1_64"][g_139, si]), 5),
                "TM_2WF5_closed": round(float(d_van["tm_ref2_64"][g_139, si]), 5),
                "matched_state_d000": int(d_van["state_d000"][g_139, si]),
            }
        )
    write_csv(tbl_dir / "14_p71447_vanilla_seed139_5candidates.csv", seed139_rows)

    # 2. Extract 20 selected unperturbed_af3 CIFs into temp dir & verify dedup + main-protocol state
    struct_zip = DOWNLOADS_DIR / "selected_structure_predictions (1).zip"
    ext_dir = CS_ROOT / "data_external"
    exp_2wfa = ext_dir / "2WFA.cif"
    exp_2wf5 = ext_dir / "2WF5.cif"

    # Log experimental CIF checksums
    cif_manifest = []
    for code in ("2WFA", "2WF5", "6L5N", "8IWP", "8IWR"):
        cp = ext_dir / f"{code}.cif"
        cif_manifest.append(
            {
                "pdb_id": code,
                "path": str(cp),
                "size_bytes": cp.stat().st_size,
                "sha256": sha256_file(cp),
            }
        )
    write_csv(tbl_dir / "14_experimental_cifs_manifest.csv", cif_manifest)

    seed_to_g = {int(seeds_p7[i]): s0 + i for i in range(s1 - s0)}
    pat = re.compile(r"seed-(\d+)_sample-(\d+)\.cif$")

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        sel_items = []
        open_seeds = set()
        closed_seeds = set()
        seen_hashes = set()
        with zipfile.ZipFile(struct_zip, "r") as zf:
            members = sorted(
                n for n in zf.namelist()
                if "beta_phosphoglucomutase" in n and "unperturbed_af3" in n and n.endswith(".cif")
            )
            assert len(members) == 20, f"Expected 20 P71447 vanilla CIFs, got {len(members)}"
            for mem in members:
                parts = mem.split("/")
                dir_state = parts[2]  # 2wfa_A or 2wf5_A
                fname = parts[-1]
                m = pat.search(fname)
                assert m is not None
                sd, sp = int(m.group(1)), int(m.group(2))
                raw_bytes = zf.read(mem)
                h = hashlib.sha256(raw_bytes).hexdigest()
                assert h not in seen_hashes, f"Duplicate CIF content in P71447 vanilla: {mem}"
                seen_hashes.add(h)
                if dir_state == "2wfa_A":
                    open_seeds.add(sd)
                else:
                    closed_seeds.add(sd)
                out_p = tmp_path / f"{dir_state}_{fname}"
                out_p.write_bytes(raw_bytes)
                g_i = seed_to_g[sd]
                sel_items.append(
                    {
                        "name": f"{dir_state}/{fname}",
                        "archive_dir_state": dir_state,
                        "seed": sd,
                        "sample": sp,
                        "sha256": h,
                        "path": str(out_p),
                        "average_pLDDT": float(d_van["plddt64"][g_i, sp]),
                        "pTM": float(d_van["ptm64"][g_i, sp]),
                        "TM_2WFA_open": float(d_van["tm_ref1_64"][g_i, sp]),
                        "TM_2WF5_closed": float(d_van["tm_ref2_64"][g_i, sp]),
                        "reclassified_state_d000": int(d_van["state_d000"][g_i, sp]),
                    }
                )

        assert len(open_seeds & closed_seeds) == 0, f"Unexpected seed overlap between 2wfa_A and 2wf5_A dirs: {open_seeds & closed_seeds}"

        ex_open = next(x["path"] for x in sel_items if x["seed"] == 139 and x["sample"] == 2)
        ex_closed = next(x["path"] for x in sel_items if x["seed"] == 115 and x["sample"] == 3)

        req_json = tmp_path / "pymol_req.json"
        res_json = cache_dir / "p71447_pymol_raw.json"
        req_json.write_text(
            json.dumps(
                {
                    "exp_2wfa": str(exp_2wfa),
                    "exp_2wf5": str(exp_2wf5),
                    "example_open": ex_open,
                    "example_closed": ex_closed,
                    "selected_predictions": sel_items,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        cmd = [str(PYMOL_BIN), "-c", "-q", "-r", str(CS_ROOT / "scripts" / "pymol_measure_p71447.py"), "--", str(req_json), str(res_json)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"PyMOL measurement failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        pymol_res = json.loads(res_json.read_text(encoding="utf-8"))

    # Merge main-protocol scores into selected_predictions records
    score_by_name = {x["name"]: x for x in sel_items}
    sel_pred_rows = []
    sel_21pair_rows = []
    for rec in pymol_res["selected_predictions"]:
        rec_name = rec["label"]
        sc = score_by_name[rec_name]
        is_example = int((rec["seed"] == 139 and rec["sample"] == 2) or (rec["seed"] == 115 and rec["sample"] == 3))
        sel_pred_rows.append(
            {
                "name": rec_name,
                "archive_dir_state": rec["archive_dir_state"],
                "reclassified_state_d000": "open_2WFA" if sc["reclassified_state_d000"] == 1 else ("closed_2WF5" if sc["reclassified_state_d000"] == 2 else "unclassified"),
                "is_cross_seed_example": is_example,
                "seed": rec["seed"],
                "sample": rec["sample"],
                "average_pLDDT": round(sc["average_pLDDT"], 4),
                "pTM": round(sc["pTM"], 4),
                "TM_2WFA": round(sc["TM_2WFA_open"], 5),
                "TM_2WF5": round(sc["TM_2WF5_closed"], 5),
                "SASA7_d3": rec["sasa"]["d3"]["sum7_direct"],
                "SASA7_d4": rec["sasa"]["d4"]["sum7_direct"],
                "SASA8_with_Ser114_d3": rec["sasa"]["d3"]["sum8_with_Ser114_direct"],
                "SASA8_with_Ser114_d4": rec["sasa"]["d4"]["sum8_with_Ser114_direct"],
                "SASA_Ser114_d3": rec["sasa"]["d3"]["per_res"]["114"],
                "SASA_Ser116_d3": rec["sasa"]["d3"]["per_res"]["116"],
                "SASA_Lys145_d3": rec["sasa"]["d3"]["per_res"]["145"],
                "SASA_Asp8_d3": rec["sasa"]["d3"]["per_res"]["8"],
                "domain_occlusion_sum7_d3": rec["domain_occlusion_d3_sum7"],
                "domain_occlusion_sum8_d3": rec["domain_occlusion_d3_sum8"],
                "Asp8_Arg49_ca_A": rec["Asp8_Arg49_ca_A"],
                "Gln54_Lys145_ca_A": rec["Gln54_Lys145_ca_A"],
                "cap_core_centroid_dist_A": rec["cap_core_centroid_dist_A"],
                "cap_hinge_core_angle_deg": rec["cap_hinge_core_angle_deg"],
            }
        )
        sel_21pair_rows.append({"structure": rec_name, "group": sc["archive_dir_state"], **rec["pairs21_ca_A"], "Gln54-Lys145": rec["Gln54_Lys145_ca_A"]})

    # Add experimental structures to 21-pair table too
    for k_exp, lbl_exp in [("exp_2WFA_altA", "2WFA_exp_open"), ("exp_2WF5_altA", "2WF5_exp_closed")]:
        re_e = pymol_res[k_exp]
        sel_21pair_rows.append({"structure": lbl_exp, "group": "experimental", **re_e["pairs21_ca_A"], "Gln54-Lys145": re_e["Gln54_Lys145_ca_A"]})

    write_csv(tbl_dir / "14_p71447_20selected_predictions_metrics.csv", sel_pred_rows)
    write_csv(tbl_dir / "14_p71447_21pairs_ca_distances.csv", sel_21pair_rows)

    # Build side-by-side comparison table: experimental (altA, altB, common_atoms) vs example pair vs 20-selected median(IQR) vs 18-excl-examples
    open_rows = [r for r in sel_pred_rows if r["reclassified_state_d000"] == "open_2WFA"]
    closed_rows = [r for r in sel_pred_rows if r["reclassified_state_d000"] == "closed_2WF5"]
    open_noex = [r for r in open_rows if r["is_cross_seed_example"] == 0]
    closed_noex = [r for r in closed_rows if r["is_cross_seed_example"] == 0]
    ex_o_row = next(r for r in open_rows if r["is_cross_seed_example"] == 1)
    ex_c_row = next(r for r in closed_rows if r["is_cross_seed_example"] == 1)

    metrics_compare = [
        ("SASA7_d3", lambda x: x["sasa"]["d3"]["sum7_direct"], "SASA7_d3", "A^2"),
        ("SASA7_d4", lambda x: x["sasa"]["d4"]["sum7_direct"], "SASA7_d4", "A^2"),
        ("SASA8_with_Ser114_d3", lambda x: x["sasa"]["d3"]["sum8_with_Ser114_direct"], "SASA8_with_Ser114_d3", "A^2"),
        ("SASA8_with_Ser114_d4", lambda x: x["sasa"]["d4"]["sum8_with_Ser114_direct"], "SASA8_with_Ser114_d4", "A^2"),
        ("SASA_Ser114_d3", lambda x: x["sasa"]["d3"]["per_res"]["114"], "SASA_Ser114_d3", "A^2"),
        ("SASA_Ser116_d3", lambda x: x["sasa"]["d3"]["per_res"]["116"], "SASA_Ser116_d3", "A^2"),
        ("SASA_Lys145_d3", lambda x: x["sasa"]["d3"]["per_res"]["145"], "SASA_Lys145_d3", "A^2"),
        ("SASA_Asp8_d3", lambda x: x["sasa"]["d3"]["per_res"]["8"], "SASA_Asp8_d3", "A^2"),
        ("domain_occlusion_sum7_d3", lambda x: x["domain_occlusion_d3_sum7"], "domain_occlusion_sum7_d3", "A^2"),
        ("domain_occlusion_sum8_d3", lambda x: x["domain_occlusion_d3_sum8"], "domain_occlusion_sum8_d3", "A^2"),
        ("Asp8_Arg49_ca_A", lambda x: x["Asp8_Arg49_ca_A"], "Asp8_Arg49_ca_A", "A"),
        ("Gln54_Lys145_ca_A", lambda x: x["Gln54_Lys145_ca_A"], "Gln54_Lys145_ca_A", "A"),
        ("cap_core_centroid_dist_A", lambda x: x["cap_core_centroid_dist_A"], "cap_core_centroid_dist_A", "A"),
        ("cap_hinge_core_angle_deg", lambda x: x["cap_hinge_core_angle_deg"], "cap_hinge_core_angle_deg", "deg"),
    ]

    comp_rows = []
    for m_nm, exp_fn, row_key, unit in metrics_compare:
        e_o_a = float(exp_fn(pymol_res["exp_2WFA_altA"]))
        e_c_a = float(exp_fn(pymol_res["exp_2WF5_altA"]))
        e_o_b = float(exp_fn(pymol_res["exp_2WFA_altB"]))
        e_c_b = float(exp_fn(pymol_res["exp_2WF5_altB"]))
        e_o_cm = float(exp_fn(pymol_res["exp_2WFA_common_atoms"]))
        e_c_cm = float(exp_fn(pymol_res["exp_2WF5_common_atoms"]))

        vo = np.array([float(r[row_key]) for r in open_rows])
        vc = np.array([float(r[row_key]) for r in closed_rows])
        vo_ne = np.array([float(r[row_key]) for r in open_noex])
        vc_ne = np.array([float(r[row_key]) for r in closed_noex])

        med_o, iqr_o = float(np.median(vo)), float(np.quantile(vo, 0.75) - np.quantile(vo, 0.25))
        med_c, iqr_c = float(np.median(vc)), float(np.quantile(vc, 0.75) - np.quantile(vc, 0.25))
        med_o_ne = float(np.median(vo_ne))
        med_c_ne = float(np.median(vc_ne))

        ex_o = float(ex_o_row[row_key])
        ex_c = float(ex_c_row[row_key])

        comp_rows.append(
            {
                "metric": m_nm,
                "unit": unit,
                "exp_2WFA_open_altA": round(e_o_a, 4),
                "exp_2WF5_closed_altA": round(e_c_a, 4),
                "exp_diff_open_minus_closed_altA": round(e_o_a - e_c_a, 4),
                "exp_diff_altB": round(e_o_b - e_c_b, 4),
                "exp_diff_common_atoms": round(e_o_cm - e_c_cm, 4),
                "pred_example_open": round(ex_o, 4),
                "pred_example_closed": round(ex_c, 4),
                "pred_example_diff": round(ex_o - ex_c, 4),
                "pred_sel10_open_median": round(med_o, 4),
                "pred_sel10_open_IQR": round(iqr_o, 4),
                "pred_sel10_closed_median": round(med_c, 4),
                "pred_sel10_closed_IQR": round(iqr_c, 4),
                "pred_sel_median_diff": round(med_o - med_c, 4),
                "pred_excl_examples_median_diff": round(med_o_ne - med_c_ne, 4),
                "pred_minus_exp_diff_bias": round((med_o - med_c) - (e_o_a - e_c_a), 4),
            }
        )

    write_csv(tbl_dir / "14_p71447_exp_vs_pred_comparison.csv", comp_rows)
    (tbl_dir / "14_p71447_pymol_full_audit.json").write_text(
        json.dumps(
            {
                "experimental_atom_audit": pymol_res["experimental_atom_audit"],
                "rmsd_exp_2WFA_vs_2WF5": pymol_res["rmsd_exp_2WFA_vs_2WF5"],
                "rmsd_example_open_vs_closed": pymol_res["rmsd_example_open_vs_closed"],
                "rmsd_example_open_vs_2WFA": pymol_res["rmsd_example_open_vs_2WFA"],
                "rmsd_example_closed_vs_2WF5": pymol_res["rmsd_example_closed_vs_2WF5"],
                "n_selected_open_reclassified": len(open_rows),
                "n_selected_closed_reclassified": len(closed_rows),
                "open_closed_seed_intersection": len(open_seeds & closed_seeds),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"comparison": comp_rows, "rmsd_ex": pymol_res["rmsd_example_open_vs_closed"], "rmsd_exp": pymol_res["rmsd_exp_2WFA_vs_2WF5"]}


def run_extra_states_part(cache_dir: Path, tbl_dir: Path) -> dict:
    """Task 14 Extra experimental states (2/107 proteins: Q9NR30 DDX21 and P98194 SPCA1) across ALL 4 modes."""
    proteins = load_raw_proteins()
    by_uid = {str(p.uniprot_id): p for p in proteins}
    ex_npz = np.load(cache_dir / "extra_refs_float64.npz", allow_pickle=False)

    # Record similarity of extra references to designated references + spot-check against raw pickle
    ref_meta_rows = []
    spot_checks = []
    for uid, prot_label, fixed_t3 in [("Q9NR30", "DDX21", "6l5n"), ("P98194", "SPCA1", "8iwp")]:
        p = by_uid[uid]
        tau = max(0.8, float(p.reference_tm_score_to_each_other[0]), float(p.reference_tm_score_to_each_other[1]))
        for rcode, (tm_s1, tm_s2) in sorted(p.other_references_tm_scores_to_designated_refs.items()):
            ref_meta_rows.append(
                {
                    "uniprot_id": uid,
                    "protein_name": prot_label,
                    "state_1_id": str(p.state_1_id),
                    "state_2_id": str(p.state_2_id),
                    "tau_designated": round(tau, 5),
                    "extra_ref_pdb": rcode.upper(),
                    "is_fixed_t3": int(rcode.lower() == fixed_t3),
                    "tm_extra_to_state1": round(float(tm_s1), 5),
                    "tm_extra_to_state2": round(float(tm_s2), 5),
                }
            )
    write_csv(tbl_dir / "14_extra_refs_similarity_to_designated.csv", ref_meta_rows)

    single_cand_rows = []
    per_ref_breakdown_rows = []
    group_h_rows = []

    for uid, prot_label, fixed_t3 in [("Q9NR30", "DDX21", "6l5n"), ("P98194", "SPCA1", "8iwp")]:
        p = by_uid[uid]
        extra_ref_names = sorted(p.other_references_mode_data.keys())
        tau = max(0.8, float(p.reference_tm_score_to_each_other[0]), float(p.reference_tm_score_to_each_other[1]))

        for mode in MODES_ALL:
            d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
            p_idx_u = int(np.where(d["uniprot_ids"] == uid)[0][0])
            offs = d["protein_offsets"]
            sl = slice(int(offs[p_idx_u]), int(offs[p_idx_u + 1]))

            t1 = d["tm_ref1_64"][sl]  # [n_g, 5]
            t2 = d["tm_ref2_64"][sl]
            state = d["state_d000"][sl]
            g_lbl = d["G_d000"][sl]
            rank_ord = d["rank_order"][sl]
            r1 = rank_ord[:, 0]
            r2 = rank_ord[:, 1]
            r5 = rank_ord[:, 4]
            far = d["far_idx_clip"][sl]
            n_g = t1.shape[0]
            n_cand = n_g * 5

            # Load all extra refs for this (uid, mode)
            extra_mats = {rname: ex_npz[f"{uid}_{mode}_{rname}"] for rname in extra_ref_names}
            assert all(mat.shape == (n_g, 5) for mat in extra_mats.values())

            # Spot-check sum & max against raw pickle dict to verify 1-to-1 alignment
            raw_vals = np.array(list(p.other_references_mode_data[fixed_t3][mode].tm_score_per_input_and_subdir.values()), dtype=np.float64)
            arr_vals = extra_mats[fixed_t3].ravel()
            assert abs(float(np.sum(raw_vals)) - float(np.sum(arr_vals))) < 1e-9
            assert abs(float(np.max(raw_vals)) - float(np.max(arr_vals))) < 1e-12
            spot_checks.append(f"{uid}|{mode}|{fixed_t3}: sum_match_OK (n={len(arr_vals)})")

            # --- UNIT 1: Single-candidate analysis in max(t1, t2) <= 0.8 ---
            low_desig = np.maximum(t1, t2) <= 0.8
            n_low_desig = int(np.sum(low_desig))

            hit_by_ref = {rname: low_desig & (mat > 0.9) for rname, mat in extra_mats.items()}
            union_hit = np.zeros_like(low_desig, dtype=bool)
            hit_count_per_cand = np.zeros_like(low_desig, dtype=np.int32)
            for rname, hmat in hit_by_ref.items():
                union_hit |= hmat
                hit_count_per_cand += hmat.astype(np.int32)

            n_union = int(np.sum(union_hit))
            n_multi_ref_overlap = int(np.sum(hit_count_per_cand >= 2))
            n_remainder = n_low_desig - n_union

            # Intersection combo counts (which exact set of extra refs each candidate hits)
            combo_counts: Counter = Counter()
            for gi in range(n_g):
                for si in range(5):
                    if low_desig[gi, si]:
                        hits_here = tuple(r.upper() for r in extra_ref_names if hit_by_ref[r][gi, si])
                        if hits_here:
                            combo_counts["+".join(hits_here)] += 1

            for rname in extra_ref_names:
                per_ref_breakdown_rows.append(
                    {
                        "uniprot_id": uid,
                        "protein_name": prot_label,
                        "mode": mode,
                        "extra_ref_pdb": rname.upper(),
                        "n_total_candidates": n_cand,
                        "n_max_t1_t2_le_0p8": n_low_desig,
                        "n_hit_this_ref_gt_0p9_in_low_desig": int(np.sum(hit_by_ref[rname])),
                        "n_exclusive_this_ref": int(np.sum(hit_by_ref[rname] & (hit_count_per_cand == 1))),
                    }
                )

            single_cand_rows.append(
                {
                    "uniprot_id": uid,
                    "protein_name": prot_label,
                    "mode": mode,
                    "n_extra_refs": len(extra_ref_names),
                    "n_total_candidates": n_cand,
                    "n_max_t1_t2_le_0p8": n_low_desig,
                    "frac_max_t1_t2_le_0p8": round(n_low_desig / n_cand, 5),
                    "n_union_any_extra_gt_0p9": n_union,
                    "frac_union_within_low_desig": round(n_union / n_low_desig, 5) if n_low_desig > 0 else "NA",
                    "n_multi_ref_intersection": n_multi_ref_overlap,
                    "n_remainder_unmatched_in_low_desig": n_remainder,
                    "top_hit_combinations": "; ".join(f"{k}:{v}" for k, v in combo_counts.most_common(6)),
                }
            )

            # --- UNIT 2: 5-candidate group event H & actual selected pairs (fixed t3) ---
            t3 = extra_mats[fixed_t3]
            # Candidate A condition: matches designated state under Task 04 (delta=0) AND winning designated score > t3
            t_desig_win = np.where(state == 1, t1, np.where(state == 2, t2, -1.0))
            cond_a = (state > 0) & (t_desig_win > t3)

            for thr_lbl, thr_val in [("primary_t3_gt_0p9", 0.9), ("sensitivity_t3_gt_tau", tau)]:
                cond_b = (np.maximum(t1, t2) <= 0.8) & (t3 > thr_val)

                # Group event H: exists distinct a != b with cond_a[a] and cond_b[b]
                # Since cond_a requires t_desig > tau >= 0.8 and cond_b requires max(t1,t2) <= 0.8, cond_a & cond_b are mutually exclusive!
                assert not np.any(cond_a & cond_b), "cond_a and cond_b must be disjoint!"
                h_grp = (np.any(cond_a, axis=1) & np.any(cond_b, axis=1)).astype(np.uint8)
                g_ext = np.maximum(g_lbl, h_grp)
                g0_mask = g_lbl == 0
                n_g0 = int(np.sum(g0_mask))
                n_h_in_g0 = int(np.sum(h_grp[g0_mask]))

                # Check selected pairs r1+r2, r1+r5, r1+far
                rows_g = np.arange(n_g)
                pair_stats = {}
                for p_lbl, c2_arr in [("r1+r2", r2), ("r1+r5", r5), ("r1+far", far)]:
                    a1, b1 = cond_a[rows_g, r1], cond_b[rows_g, r1]
                    a2, b2 = cond_a[rows_g, c2_arr], cond_b[rows_g, c2_arr]
                    pair_h = ((a1 & b2) | (a2 & b1)).astype(np.uint8)
                    # Newly retained inside G=0 & H=1
                    new_ret_in_g0 = int(np.sum(pair_h[g0_mask]))
                    missed_in_g0 = n_h_in_g0 - new_ret_in_g0
                    pair_stats[p_lbl] = (new_ret_in_g0, missed_in_g0)

                group_h_rows.append(
                    {
                        "uniprot_id": uid,
                        "protein_name": prot_label,
                        "mode": mode,
                        "fixed_t3_pdb": fixed_t3.upper(),
                        "t3_threshold_mode": thr_lbl,
                        "t3_threshold_val": round(thr_val, 5),
                        "n_groups": n_g,
                        "n_G1": int(np.sum(g_lbl)),
                        "n_G0": n_g0,
                        "n_H_all": int(np.sum(h_grp)),
                        "n_H_in_G0": n_h_in_g0,
                        "frac_H_in_G0": round(n_h_in_g0 / n_g0, 5) if n_g0 > 0 else "NA",
                        "cov_G_before": round(float(np.mean(g_lbl)), 5),
                        "cov_G_ext_after": round(float(np.mean(g_ext)), 5),
                        "r1_r2_new_retained_in_G0": pair_stats["r1+r2"][0],
                        "r1_r2_missed_H_in_G0": pair_stats["r1+r2"][1],
                        "r1_r5_new_retained_in_G0": pair_stats["r1+r5"][0],
                        "r1_r5_missed_H_in_G0": pair_stats["r1+r5"][1],
                        "r1_far_new_retained_in_G0": pair_stats["r1+far"][0],
                        "r1_far_missed_H_in_G0": pair_stats["r1+far"][1],
                    }
                )

    write_csv(tbl_dir / "14_extra_states_single_candidate.csv", single_cand_rows)
    write_csv(tbl_dir / "14_extra_states_per_ref_breakdown.csv", per_ref_breakdown_rows)
    write_csv(tbl_dir / "14_extra_states_group_H_and_pairs.csv", group_h_rows)
    return {"single_cand": single_cand_rows, "group_h": group_h_rows, "spot_checks": spot_checks}


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    cache_dir = CS_ROOT / "results" / "cache"
    tbl_dir = CS_ROOT / "results" / "tables"

    p7 = run_p71447_part(cache_dir, tbl_dir)
    ex = run_extra_states_part(cache_dir, tbl_dir)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_run_log(
        "run_14_structural_numerics.py",
        f"{sys.executable} scripts/run_14_structural_numerics.py",
        elapsed,
        peak_mb,
        {"extra_ref_spot_checks": ex["spot_checks"]},
    )
    print(f"Task 14 (numerical part) completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")
    print("\n--- P71447 Core Alignment RMSD ---")
    print("  Experimental 2WFA vs 2WF5:", p7["rmsd_exp"])
    print("  Example open vs closed   :", p7["rmsd_ex"])
    print("\n--- P71447 Exp vs Pred Open-Closed Comparison ---")
    for r in p7["comparison"]:
        if r["metric"] in ("SASA7_d3", "SASA7_d4", "SASA8_with_Ser114_d3", "SASA_Ser114_d3", "SASA_Lys145_d3", "SASA_Asp8_d3", "Asp8_Arg49_ca_A", "Gln54_Lys145_ca_A", "domain_occlusion_sum7_d3"):
            print(
                f"  {r['metric']:24s} ({r['unit']:3s}): exp Δ={r['exp_diff_open_minus_closed_altA']:+7.2f} "
                f"(common={r['exp_diff_common_atoms']:+7.2f}) | ex Δ={r['pred_example_diff']:+7.2f} "
                f"| sel10 med Δ={r['pred_sel_median_diff']:+7.2f} (noEx={r['pred_excl_examples_median_diff']:+7.2f})"
            )
    print("\n--- Extra Experimental States (DDX21 & SPCA1, 4 modes) ---")
    for r in ex["single_cand"]:
        print(
            f"  [Unit 1] {r['protein_name']:5s} {r['mode']:15s}: low_desig={r['n_max_t1_t2_le_0p8']:4d}/{r['n_total_candidates']:4d} "
            f"| union>0.9={r['n_union_any_extra_gt_0p9']:4d} | rem={r['n_remainder_unmatched_in_low_desig']:4d} | {r['top_hit_combinations']}"
        )
    for r in ex["group_h"]:
        if r["t3_threshold_mode"] == "primary_t3_gt_0p9":
            print(
                f"  [Unit 2, >0.9] {r['protein_name']:5s} {r['mode']:15s} (t3={r['fixed_t3_pdb']}): "
                f"H_in_G0={r['n_H_in_G0']:3d}/{r['n_G0']:3d} ({100*r['frac_H_in_G0']:5.1f}%) | "
                f"G:{100*r['cov_G_before']:4.1f}%->G_ext:{100*r['cov_G_ext_after']:4.1f}% | "
                f"ret(1+2/1+5/1+far)={r['r1_r2_new_retained_in_G0']}/{r['r1_r5_new_retained_in_G0']}/{r['r1_far_new_retained_in_G0']}"
            )


if __name__ == "__main__":
    main()
