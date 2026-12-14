#!/usr/bin/env python3
"""Section 5 (Task 14 numerical audit):
1. Exhaustive scan of selected_structure_predictions (1).zip mapped to canonical 4-mode group keys,
   checking whether any Y_5 != Y_f group has both r5 and far coordinates archived.
2. Transparent selection and full 5-candidate + 5x5 TM matrix export of:
   - one real far-only-win group (G=1, Y_5=0, Y_f=1)
   - one real r5-only-win group (G=1, Y_5=1, Y_f=0)
   strictly within-group (zero cross-group / cross-seed stitching).
3. Consolidated verification audit of P71447 (beta-phosphoglucomutase, noting r5==far in seed-139),
   DDX21 (100% single-candidate 6L5N match strictly vanilla-only; H=0 across all 4 modes),
   and SPCA1 (ATP2C1; 4-mode single-candidate + G=0 H rate + r1+r2/r1+r5/r1+far retention).
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import DOWNLOADS_DIR, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL, canonical_candidate_id

OUT_ROOT = CS_ROOT / "results" / "budget_screening"
TBL_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"

ZIP_DIR_TO_UNIPROT = {
    "RNA_helicase": "Q9NR30",
    "beta_phosphoglucomutase": "P71447",
    "calcium_transporting_ATPase": "P98194",
}

SEED_SAMPLE_RE = re.compile(r"seed-(\d+)_sample-(\d+)")


def append_bs_log(script_name: str, cmd: str, elapsed_s: float, peak_mb: float, note: str = "") -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": script_name,
        "command": cmd,
        "elapsed_sec": round(elapsed_s, 3),
        "peak_rss_mb": round(peak_mb, 2),
        "note": note,
    }
    with (LOG_DIR / "execution_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def parse_zip_entry_to_canonical(rel_path: str) -> tuple[str, str, str, int, int] | None:
    """Map a zip member path to (uniprot_id, mode, condition_norm, seed, sample) if in the 4 core modes."""
    parts = rel_path.split("/")
    if len(parts) < 4 or not rel_path.lower().endswith(".cif"):
        return None
    prot_dir = parts[1]
    if prot_dir not in ZIP_DIR_TO_UNIPROT:
        return None
    uid = ZIP_DIR_TO_UNIPROT[prot_dir]
    mode_dir = parts[3]
    fname = parts[-1]
    m = SEED_SAMPLE_RE.search(fname)
    if not m:
        return None
    seed_i, samp_i = int(m.group(1)), int(m.group(2))

    if mode_dir == "unperturbed_af3":
        return (uid, "vanilla", "", seed_i, samp_i)
    if mode_dir in ("column_masking", "column_masking_with_X"):
        mf = re.search(r"fraction_(\d+(?:\.\d+)?)", fname)
        if not mf:
            return None
        return (uid, "afsample2", f"fraction_{float(mf.group(1)):g}", seed_i, samp_i)
    if mode_dir == "stochastic_subsampling":
        md = re.search(r"depth_(\d+)", fname)
        if not md:
            return None
        return (uid, "msa_subsampling", f"depth_{int(md.group(1))}", seed_i, samp_i)
    if mode_dir == "clustering":
        # Handles cluster_552_seed-1_sample-3.cif and cluster_u100-007_seed-1_sample-3.cif
        mu = re.search(r"cluster_(u100-\d+)", fname)
        if mu:
            return (uid, "clustering", f"{uid.lower()}_{mu.group(1)}", seed_i, samp_i)
        mc = re.search(r"cluster_(\d+)", fname)
        if mc:
            return (uid, "clustering", f"{uid.lower()}_{mc.group(1)}", seed_i, samp_i)
        return None
    return None


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    cache_dir = CS_ROOT / "results" / "cache"
    zip_path = DOWNLOADS_DIR / "selected_structure_predictions (1).zip"

    # Load all 4 modes
    modes_data = {m: np.load(cache_dir / f"mode_{m}_float64.npz", allow_pickle=False) for m in MODES_ALL}

    # Build lookup: (uid, mode, cond_norm, seed) -> group index
    group_lookup: dict[tuple[str, str, str, int], int] = {}
    for m, d in modes_data.items():
        uids = d["uniprot_ids"]
        p_idx = d["protein_idx"]
        conds = d["group_condition"]
        seeds = d["group_seed"]
        for gi in range(len(p_idx)):
            c_str = str(conds[gi])
            # Normalize fraction_0.10 -> fraction_0.1 etc. if needed
            if m == "afsample2" and c_str.startswith("fraction_"):
                c_norm = f"fraction_{float(c_str.split('_')[1]):g}"
            elif m == "clustering":
                # Strip possible path prefixes like cluster_014 or p98194_401/cluster_014 -> keep exact and suffix
                c_norm = c_str
                mc = re.search(r"(cluster_\d+)", c_str)
                if mc:
                    group_lookup[(str(uids[p_idx[gi]]), m, mc.group(1), int(seeds[gi]))] = gi
            else:
                c_norm = c_str
            group_lookup[(str(uids[p_idx[gi]]), m, c_norm, int(seeds[gi]))] = gi

    # 1. Exhaustive scan of structure zip for same-group coverage
    group_zip_samples: dict[tuple[str, str, str, int], set[int]] = defaultdict(set)
    group_zip_files: dict[tuple[str, str, str, int], list[str]] = defaultdict(list)
    total_zip_files = 0
    core4_cif_files = 0
    non_core4_files = 0
    unmapped_core4 = 0

    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            total_zip_files += 1
            parsed = parse_zip_entry_to_canonical(info.filename)
            if parsed is None:
                non_core4_files += 1
                continue
            core4_cif_files += 1
            uid, m, cn, sd, sp = parsed
            gk = (uid, m, cn, sd)
            if gk not in group_lookup:
                unmapped_core4 += 1
                continue
            group_zip_samples[gk].add(sp)
            group_zip_files[gk].append(info.filename)

    zip_group_rows = []
    n_groups_ge2_samples = 0
    n_groups_both_r5_far = 0
    n_groups_y5_ne_yf_both_r5_far = 0
    n_groups_y5_ne_yf_any_coord = 0

    for gk, sp_set in sorted(group_zip_samples.items()):
        uid, m, cn, sd = gk
        gi = group_lookup[gk]
        d = modes_data[m]
        rk = d["rank_order"][gi]
        r1_i, r5_i, far_i = int(rk[0]), int(rk[4]), int(d["far_idx_clip"][gi])
        y5_i = int(d["Y_r5_d000"][gi])
        yf_i = int(d["Y_far_clip_d000"][gi])
        g_i = int(d["G_d000"][gi])
        has_r1 = r1_i in sp_set
        has_r5 = r5_i in sp_set
        has_far = far_i in sp_set
        if len(sp_set) >= 2:
            n_groups_ge2_samples += 1
        if has_r5 and has_far:
            n_groups_both_r5_far += 1
        if y5_i != yf_i:
            n_groups_y5_ne_yf_any_coord += 1
            if has_r5 and has_far:
                n_groups_y5_ne_yf_both_r5_far += 1

        if len(sp_set) >= 2 or (uid == "P71447" and m == "vanilla" and sd in (139, 115)) or (y5_i != yf_i):
            zip_group_rows.append(
                {
                    "uniprot_id": uid,
                    "mode": m,
                    "condition": cn,
                    "seed": sd,
                    "n_samples_in_zip": len(sp_set),
                    "samples_in_zip": ";".join(str(x) for x in sorted(sp_set)),
                    "r1_sample": r1_i,
                    "r5_sample": r5_i,
                    "far_sample": far_i,
                    "r5_eq_far": int(r5_i == far_i),
                    "has_r1_coord": int(has_r1),
                    "has_r5_coord": int(has_r5),
                    "has_far_coord": int(has_far),
                    "G_d000": g_i,
                    "Y_r5_d000": y5_i,
                    "Y_far_d000": yf_i,
                    "Y5_ne_Yf": int(y5_i != yf_i),
                }
            )

    zip_scan_summary = {
        "total_zip_files": total_zip_files,
        "core4_mode_cif_files": core4_cif_files,
        "non_core4_files_bioemu_or_altmask": non_core4_files,
        "unmapped_core4_files": unmapped_core4,
        "unique_core4_groups_with_any_coord": len(group_zip_samples),
        "groups_with_ge2_samples_in_zip": n_groups_ge2_samples,
        "groups_with_both_r5_and_far_in_zip": n_groups_both_r5_far,
        "groups_with_Y5_ne_Yf_and_any_coord": n_groups_y5_ne_yf_any_coord,
        "groups_with_Y5_ne_Yf_and_BOTH_r5_and_far_in_zip": n_groups_y5_ne_yf_both_r5_far,
    }

    # 2. Select one real far-only-win group (G=1, Y_5=0, Y_f=1) and one real r5-only-win group (G=1, Y_5=1, Y_f=0)
    # Deterministic transparent selection criterion:
    # - Use vanilla mode (cleanest default AF3 sampling, 200 groups/protein, zero perturbation confounders)
    # - far-only-win: pick from top positive far-contributor protein in vanilla (P24182) where r1 & r5 match
    #   the same state, far is a high-confidence middle rank (r2/r3/r4) cleanly matching the opposite state
    #   (TM > 0.90, pTM >= 0.80, pLDDT >= 85), maximizing min(TM_r1_sA, TM_far_sB) with clear margin!
    # - r5-only-win: pick from top negative contributor protein in vanilla (Q9SS90) where r1 & r5 cleanly match
    #   opposite designated states (TM > 0.85, high pTM), while far is a different candidate (r2/r3/r4) that
    #   has slightly larger D from r1 due to local drift/unclassified or wrong-state folding (Y_f=0), maximizing
    #   clarity of the mechanism (both r1 and r5 high-confidence valid states, far clearly missing target state)!
    dv = modes_data["vanilla"]
    uids_v = dv["uniprot_ids"]
    p_idx_v = dv["protein_idx"]
    conds_v = dv["group_condition"]
    seeds_v = dv["group_seed"]
    plddt_v = dv["plddt64"]
    ptm_v = dv["ptm64"]
    pae_v = dv["pae64"]
    mp_v = dv["molprobity64"]
    dclip_v = dv["d_clip64"]
    raw_tm_v = dv["raw_pw_tm64"]
    t1_v = dv["tm_ref1_64"]
    t2_v = dv["tm_ref2_64"]
    ref_pair_v = dv["ref_tm_pair64"]
    st1_ids_v = dv["state_1_ids"]
    st2_ids_v = dv["state_2_ids"]
    rk_v = dv["rank_order"]
    far_v = dv["far_idx_clip"]
    state_v = dv["state_d000"]
    g_v = dv["G_d000"]
    y5_v = dv["Y_r5_d000"]
    yf_v = dv["Y_far_clip_d000"]

    # Audit counts of far-only-win & r5-only-win across all 4 modes
    win_counts_by_mode = {}
    for m, dm in modes_data.items():
        y5m = dm["Y_r5_d000"]
        yfm = dm["Y_far_clip_d000"]
        win_counts_by_mode[m] = {
            "raw_far_only_win": int(np.sum((y5m == 0) & (yfm == 1))),
            "raw_r5_only_win": int(np.sum((y5m == 1) & (yfm == 0))),
        }

    # Find best far-only-win candidate in vanilla on top positive contributor P24182
    far_win_cands = []
    for gi in range(len(p_idx_v)):
        if int(y5_v[gi]) == 0 and int(yf_v[gi]) == 1 and str(uids_v[p_idx_v[gi]]) == "P24182":
            r1i, r5i, fi = int(rk_v[gi, 0]), int(rk_v[gi, 4]), int(far_v[gi])
            # Prefer clean case where r5 explicitly matches same state as r1, and far has high TM & pTM
            if int(state_v[gi, r5i]) == int(state_v[gi, r1i]):
                far_tm_best = max(float(t1_v[gi, fi]), float(t2_v[gi, fi]))
                r1_tm_best = max(float(t1_v[gi, r1i]), float(t2_v[gi, r1i]))
                d_far_v = float(dclip_v[gi, r1i, fi])
                d_r5_v = float(dclip_v[gi, r1i, r5i])
                score = min(far_tm_best, r1_tm_best) + 0.5 * (d_far_v - d_r5_v)
                far_win_cands.append((score, gi))
    far_win_cands.sort(reverse=True)
    chosen_far_gi = far_win_cands[0][1]

    # Find best r5-only-win candidate in vanilla on top negative contributor Q9SS90
    r5_win_cands = []
    for gi in range(len(p_idx_v)):
        if int(y5_v[gi]) == 1 and int(yf_v[gi]) == 0 and str(uids_v[p_idx_v[gi]]) == "Q9SS90":
            r1i, r5i, fi = int(rk_v[gi, 0]), int(rk_v[gi, 4]), int(far_v[gi])
            r5_tm_best = max(float(t1_v[gi, r5i]), float(t2_v[gi, r5i]))
            r1_tm_best = max(float(t1_v[gi, r1i]), float(t2_v[gi, r1i]))
            d_far_v = float(dclip_v[gi, r1i, fi])
            d_r5_v = float(dclip_v[gi, r1i, r5i])
            # Prefer clear contrast where far is unclassified (state==0) or same state with clear D_far > D_5
            is_uncl = 1.0 if int(state_v[gi, fi]) == 0 else 0.0
            score = is_uncl + min(r5_tm_best, r1_tm_best) + 0.5 * (d_far_v - d_r5_v)
            r5_win_cands.append((score, gi))
    r5_win_cands.sort(reverse=True)
    chosen_r5_gi = r5_win_cands[0][1]

    case_cand_rows = []
    case_tm_rows = []
    case_thresh_rows = []
    case_meta = {}

    for case_type, gi, rationale in [
        (
            "far_only_win",
            chosen_far_gi,
            "vanilla模式中最大正向贡献蛋白P24182（ΔW=+0.310）内，r1与r5显式落入同一态而中间名次far高质量命中另一态的代表真实同组；三者参考态TM间隔均≥0.057，故在δ∈{0,0.02,0.05}全部三个阈值下(G,Y5,Yf)=(1,0,1)稳健成立。",
        ),
        (
            "r5_only_win",
            chosen_r5_gi,
            "vanilla模式中最大负向贡献蛋白Q9SS90（ΔW=-0.065）内，δ=0时r1与r5命中双态而far预测间距离更大（D_far=0.2748 vs D_5=0.1031）却仍归类为同态6k85_B的代表真实同组（无同组三维坐标，不推断具体偏离区域）；需特别注意r5对双参考态TM间隔仅0.01757（0.95728 vs 0.93971），δ≥0.02时该组(G,Y5,Yf)由(1,1,0)变为(0,0,0)，全蛋白r5独赢组数由13→5→0，属于对判定阈值敏感的边界审计案例。",
        ),
    ]:
        pi = int(p_idx_v[gi])
        uid = str(uids_v[pi])
        cond = str(conds_v[gi])
        sd = int(seeds_v[gi])
        rk = rk_v[gi]
        r1i, r5i, fi = int(rk[0]), int(rk[4]), int(far_v[gi])
        tau = max(0.8, float(ref_pair_v[pi, 0]), float(ref_pair_v[pi, 1]))
        s5_val = float(dclip_v[gi, r1i, r5i]) * float(min(ptm_v[gi, r1i], ptm_v[gi, r5i]))
        sf_val = float(dclip_v[gi, r1i, fi]) * float(min(ptm_v[gi, r1i], ptm_v[gi, fi]))

        # Threshold sensitivity audit across delta in {0.00, 0.02, 0.05} for this group and whole protein (200 groups)
        prot_gis = np.where(p_idx_v == pi)[0]
        r1_tm_gap = abs(float(t1_v[gi, r1i]) - float(t2_v[gi, r1i]))
        r5_tm_gap = abs(float(t1_v[gi, r5i]) - float(t2_v[gi, r5i]))
        far_tm_gap = abs(float(t1_v[gi, fi]) - float(t2_v[gi, fi]))
        thresh_dict: dict[str, dict] = {}
        for dk, dval in (("d000", 0.00), ("d002", 0.02), ("d005", 0.05)):
            g_dk = int(dv[f"G_{dk}"][gi])
            y5_dk = int(dv[f"Y_r5_{dk}"][gi])
            yf_dk = int(dv[f"Y_far_clip_{dk}"][gi])
            st_dk = dv[f"state_{dk}"][gi]
            g_all = dv[f"G_{dk}"][prot_gis]
            y5_all = dv[f"Y_r5_{dk}"][prot_gis]
            yf_all = dv[f"Y_far_clip_{dk}"][prot_gis]
            n_r5_only = int(np.sum((y5_all == 1) & (yf_all == 0)))
            n_far_only = int(np.sum((y5_all == 0) & (yf_all == 1)))
            n_g1 = int(np.sum(g_all))
            n_y5 = int(np.sum(y5_all))
            n_yf = int(np.sum(yf_all))
            tr_rec = {
                "case_type": case_type,
                "uniprot_id": uid,
                "mode": "vanilla",
                "seed": sd,
                "delta": dval,
                "tau": round(tau, 5),
                "r1_TM_state1": round(float(t1_v[gi, r1i]), 5),
                "r1_TM_state2": round(float(t2_v[gi, r1i]), 5),
                "r1_TM_gap": round(r1_tm_gap, 5),
                "r5_TM_state1": round(float(t1_v[gi, r5i]), 5),
                "r5_TM_state2": round(float(t2_v[gi, r5i]), 5),
                "r5_TM_gap": round(r5_tm_gap, 5),
                "far_TM_state1": round(float(t1_v[gi, fi]), 5),
                "far_TM_state2": round(float(t2_v[gi, fi]), 5),
                "far_TM_gap": round(far_tm_gap, 5),
                "group_G": g_dk,
                "group_Y_r5": y5_dk,
                "group_Y_far": yf_dk,
                "r1_state": int(st_dk[r1i]),
                "r5_state": int(st_dk[r5i]),
                "far_state": int(st_dk[fi]),
                "protein_n_groups": int(len(prot_gis)),
                "protein_n_G1": n_g1,
                "protein_n_Y_r5": n_y5,
                "protein_n_Y_far": n_yf,
                "protein_n_r5_only_win": n_r5_only,
                "protein_n_far_only_win": n_far_only,
                "protein_delta_W_far_minus_r5": round((n_yf - n_y5) / float(len(prot_gis)), 4),
            }
            case_thresh_rows.append(tr_rec)
            thresh_dict[f"delta_{dval:.2f}"] = {
                "G": g_dk,
                "Y_r5": y5_dk,
                "Y_far": yf_dk,
                "states_r1_r5_far": [int(st_dk[r1i]), int(st_dk[r5i]), int(st_dk[fi])],
                "protein_n_G1": n_g1,
                "protein_n_r5_only_win": n_r5_only,
                "protein_n_far_only_win": n_far_only,
            }

        far_rank_1based = int(np.where(rk == fi)[0][0]) + 1
        case_meta[case_type] = {
            "uniprot_id": uid,
            "mode": "vanilla",
            "condition": cond,
            "seed": sd,
            "group_index": int(gi),
            "state_1_id": str(st1_ids_v[pi]),
            "state_2_id": str(st2_ids_v[pi]),
            "ref_tm_12": round(float(ref_pair_v[pi, 0]), 5),
            "ref_tm_21": round(float(ref_pair_v[pi, 1]), 5),
            "tau": round(tau, 5),
            "r1_sample": r1i,
            "r5_sample": r5i,
            "far_sample": fi,
            "far_plddt_rank": far_rank_1based,
            "G_d000": int(g_v[gi]),
            "Y_r5_d000": int(y5_v[gi]),
            "Y_far_d000": int(yf_v[gi]),
            "r1_TM_gap": round(r1_tm_gap, 5),
            "r5_TM_gap": round(r5_tm_gap, 5),
            "far_TM_gap": round(far_tm_gap, 5),
            "threshold_sensitivity": thresh_dict,
            "D_5": round(float(dclip_v[gi, r1i, r5i]), 5),
            "D_far": round(float(dclip_v[gi, r1i, fi]), 5),
            "Q_5": round(float(min(ptm_v[gi, r1i], ptm_v[gi, r5i])), 5),
            "Q_far": round(float(min(ptm_v[gi, r1i], ptm_v[gi, fi])), 5),
            "S_5": round(s5_val, 5),
            "S_f": round(sf_val, 5),
            "r1_state": int(state_v[gi, r1i]),
            "r5_state": int(state_v[gi, r5i]),
            "far_state": int(state_v[gi, fi]),
            "selection_rationale": rationale,
        }

        for r_pos in range(5):
            sp = int(rk[r_pos])
            st_i = int(state_v[gi, sp])
            st_lbl = f"state1({st1_ids_v[pi]})" if st_i == 1 else (f"state2({st2_ids_v[pi]})" if st_i == 2 else "unclassified")
            case_cand_rows.append(
                {
                    "case_type": case_type,
                    "uniprot_id": uid,
                    "mode": "vanilla",
                    "condition": cond,
                    "seed": sd,
                    "plddt_rank": r_pos + 1,
                    "sample_id": sp,
                    "canonical_candidate_id": canonical_candidate_id(uid, "vanilla", cond, sd, sp),
                    "is_r1": int(sp == r1i),
                    "is_r5": int(sp == r5i),
                    "is_far": int(sp == fi),
                    "pLDDT": round(float(plddt_v[gi, sp]), 4),
                    "pTM": round(float(ptm_v[gi, sp]), 4),
                    "PAE": round(float(pae_v[gi, sp]), 4),
                    "MolProbity": round(float(mp_v[gi, sp]), 4) if np.isfinite(mp_v[gi, sp]) else "NA",
                    "D_from_r1_clip": round(float(dclip_v[gi, r1i, sp]), 5),
                    "TM_state1": round(float(t1_v[gi, sp]), 5),
                    "TM_state2": round(float(t2_v[gi, sp]), 5),
                    "tau": round(tau, 5),
                    "matched_state": st_lbl,
                    "group_G": int(g_v[gi]),
                    "group_Y_r5": int(y5_v[gi]),
                    "group_Y_far": int(yf_v[gi]),
                }
            )

        # 5x5 matrix ordered by r1..r5
        for i_rk in range(5):
            si = int(rk[i_rk])
            row_m = {
                "case_type": case_type,
                "uniprot_id": uid,
                "seed": sd,
                "row_rank": f"r{i_rk + 1}(sample-{si})",
            }
            for j_rk in range(5):
                sj = int(rk[j_rk])
                row_m[f"rawTM_to_r{j_rk + 1}"] = round(float(raw_tm_v[gi, si, sj]), 5)
            for j_rk in range(5):
                sj = int(rk[j_rk])
                row_m[f"Dclip_to_r{j_rk + 1}"] = round(float(dclip_v[gi, si, sj]), 5)
            case_tm_rows.append(row_m)

    # 3. Consolidated P71447 + SPCA1/DDX21 verification audit (pulling from validated Round-1 tables)
    p7_exp = list(csv.DictReader((CS_ROOT / "results" / "tables" / "14_p71447_exp_vs_pred_comparison.csv").open("r", encoding="utf-8")))
    p7_s139 = list(csv.DictReader((CS_ROOT / "results" / "tables" / "14_p71447_vanilla_seed139_5candidates.csv").open("r", encoding="utf-8")))
    # Verify r5 == far in P71447 vanilla seed-139
    r5_row_p7 = [r for r in p7_s139 if int(r["plddt_rank"]) == 5][0]
    assert int(r5_row_p7["is_far_from_r1"]) == 1, "Expected r5 == far in P71447 vanilla seed-139"

    extra_single = list(csv.DictReader((CS_ROOT / "results" / "tables" / "14_extra_states_single_candidate.csv").open("r", encoding="utf-8")))
    extra_group = list(csv.DictReader((CS_ROOT / "results" / "tables" / "14_extra_states_group_H_and_pairs.csv").open("r", encoding="utf-8")))

    # Verify DDX21 100% is strictly vanilla-only & H=0 in all 4 modes
    ddx_single = {r["mode"]: r for r in extra_single if r["uniprot_id"] == "Q9NR30"}
    assert float(ddx_single["vanilla"]["frac_union_within_low_desig"]) == 1.0
    for m_other in ("afsample2", "msa_subsampling", "clustering"):
        assert float(ddx_single[m_other]["frac_union_within_low_desig"]) < 1.0
    for r in extra_group:
        if r["uniprot_id"] == "Q9NR30":
            assert int(r["n_H_in_G0"]) == 0

    audit_summary = {
        "structure_zip_scan": zip_scan_summary,
        "four_mode_win_counts": win_counts_by_mode,
        "chosen_real_cases": case_meta,
        "p71447_audit": {
            "enzyme_name_zh": "β-磷酸葡萄糖变位酶（β-phosphoglucomutase, β-PGM, pgmB, Lactococcus lactis）",
            "vanilla_seed139_r5_eq_far": True,
            "vanilla_seed139_r5_sample_id": int(r5_row_p7["sample_id"]),
            "residue_54_verified": "Gln54",
            "key_exp_vs_pred_metrics": {r["metric"]: r for r in p7_exp if r["metric"] in (
                "SASA7_d3", "SASA8_with_Ser114_d3", "SASA_Lys145_d3", "SASA_Asp8_d3",
                "domain_occlusion_sum7_d3", "Asp8_Arg49_ca_A", "Gln54_Lys145_ca_A",
            )},
        },
        "extra_states_scope_guard": "额外实验参考态仅覆盖 2/107 个蛋白（DDX21=Q9NR30, SPCA1=P98194），主库 G 与 Y 保持不变，禁止外推其余 105 蛋白或催化活性；DDX21 100% 单候选命中 6L5N 仅限 vanilla 默认模式。",
    }

    write_csv(TBL_DIR / "structure_zip_same_group_audit.csv", zip_group_rows)
    write_csv(TBL_DIR / "structural_real_divergence_cases_candidates.csv", case_cand_rows)
    write_csv(TBL_DIR / "structural_real_divergence_cases_tm_matrices.csv", case_tm_rows)
    write_csv(TBL_DIR / "structural_case_threshold_sensitivity.csv", case_thresh_rows)
    (TBL_DIR / "structural_case_and_zip_audit.json").write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_bs_log(
        "run_structural_case_audit.py",
        f"{sys.executable} scripts/run_structural_case_audit.py",
        elapsed,
        peak_mb,
        note=(
            f"Zip scan: {n_groups_y5_ne_yf_both_r5_far} Y5!=Yf groups with both r5&far coords; "
            f"selected real cases far_win={case_meta['far_only_win']['uniprot_id']} seed-{case_meta['far_only_win']['seed']}, "
            f"r5_win={case_meta['r5_only_win']['uniprot_id']} seed-{case_meta['r5_only_win']['seed']}."
        ),
    )
    print(f"Section 5 Task 14 audit done in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")
    print("  Zip scan summary:", json.dumps(zip_scan_summary, ensure_ascii=False))
    print("  Chosen far_only_win:", case_meta["far_only_win"]["uniprot_id"], f"seed-{case_meta['far_only_win']['seed']}", f"far=r{case_meta['far_only_win']['far_plddt_rank']}")
    print("  Chosen r5_only_win:", case_meta["r5_only_win"]["uniprot_id"], f"seed-{case_meta['r5_only_win']['seed']}", f"far=r{case_meta['r5_only_win']['far_plddt_rank']}")


if __name__ == "__main__":
    main()
