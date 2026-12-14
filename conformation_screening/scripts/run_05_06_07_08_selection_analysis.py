#!/usr/bin/env python3
"""Tasks 05, 06, 07, and 08:
- Task 05: Complete ranking ladder (1+2, 1+3, 1+4, 1+5, 1+far, r1+rand4, r1+oracle4) + unconstrained 5-choose-2
  (rand_5c2, max_div) across all 4 modes, protein-equal weighted & raw counts, product identity checks, exceptions.
- Task 06: External AFsample3 (Zenodo 22669617) full-key regex parsing (catching sample-5 in 132/125 Cfold targets),
  unified 219-PDB + UniProt exclusion -> 334 target records (cfold 226, fold-switches 92, tp16 16) x 2 methods,
  5AOE/5ly6_B exclusion sensitivity, shared-PDB component paired bootstrap, single-group vs full-pool separation.
- Task 07: Exact decomposition of 1+2 dual-state loss (G=1 & Y_12=0) into same-state vs unclassified & composition
  strata (4:1, 3:2, with_unclassified) + unreachable r1-unclassified loss.
- Task 08: Exact reconciliation of r5 vs far divergence across All, G, R, R∩F strata with raw & weighted 2x2 tables,
  exact ΔW invariance check, per-protein contributions, and leave-one-component-out sensitivity.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import DOWNLOADS_DIR, append_run_log, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL, canonical_tie_priority
from src.components_and_distances import evaluate_pair_y


PDB4_EXACT_RE = re.compile(r"^[1-9][A-Za-z0-9]{3}$")
EXT_SEED_SAMPLE_RE = re.compile(r"seed-(\d+)_sample-(\d+)")


def compute_max_div_indices(
    plddt64: np.ndarray,
    d_clip64: np.ndarray,
    tie_priority: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unconstrained 5-choose-2 max-distance pair (c1, c2) with canonical tie-breaking."""
    n_g = d_clip64.shape[0]
    c1_out = np.empty(n_g, dtype=np.int8)
    c2_out = np.empty(n_g, dtype=np.int8)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    for g in range(n_g):
        dm = d_clip64[g]
        t = tie_priority[g]
        p = plddt64[g]
        best_key = None
        best_ij = (0, 1)
        for i, j in pairs:
            ti, tj = int(t[i]), int(t[j])
            key = (float(dm[i, j]), max(ti, tj), min(ti, tj))
            if best_key is None or key > best_key:
                best_key = key
                best_ij = (i, j)
        i, j = best_ij
        if (float(p[i]), int(t[i])) >= (float(p[j]), int(t[j])):
            c1_out[g], c2_out[g] = i, j
        else:
            c1_out[g], c2_out[g] = j, i
    return c1_out, c2_out


def summarize_strategy(
    y_vec: np.ndarray,
    g_vec: np.ndarray,
    w_vec: np.ndarray,
    protein_offsets: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """Compute raw counts, protein-equal weighted coverage metrics, product identity check, and macro-average."""
    if mask is None:
        m = np.ones(len(g_vec), dtype=bool)
    else:
        m = np.asarray(mask, dtype=bool)

    y_f = np.asarray(y_vec, dtype=np.float64)
    g_f = np.asarray(g_vec, dtype=np.float64)
    w_f = np.asarray(w_vec, dtype=np.float64)

    n_grp = int(np.sum(m))
    raw_g = float(np.sum(g_f[m]))
    raw_y = float(np.sum(y_f[m]))

    w_all = float(np.sum(w_f[m]))
    w_g = float(np.sum(w_f[m] * g_f[m]))
    w_y = float(np.sum(w_f[m] * y_f[m]))

    pool_cov = (w_g / w_all) if w_all > 0 else float("nan")
    cond_ret = (w_y / w_g) if w_g > 0 else float("nan")
    e2e_cov = (w_y / w_all) if w_all > 0 else float("nan")
    if np.isfinite(pool_cov) and np.isfinite(cond_ret):
        if abs(pool_cov * cond_ret - e2e_cov) > 1e-12:
            raise AssertionError(f"Product identity failed: {pool_cov} * {cond_ret} != {e2e_cov}")

    # Macro-average of per-protein conditional retention over proteins with >=1 G=1 in mask
    per_prot_ret = []
    for p in range(len(protein_offsets) - 1):
        sl = slice(int(protein_offsets[p]), int(protein_offsets[p + 1]))
        mp = m[sl]
        if not np.any(mp):
            continue
        gp = float(np.sum(g_f[sl][mp]))
        if gp > 0:
            yp = float(np.sum(y_f[sl][mp]))
            per_prot_ret.append(yp / gp)
    macro_ret = float(np.mean(per_prot_ret)) if per_prot_ret else float("nan")

    return {
        "n_groups": n_grp,
        "raw_G": round(raw_g, 4),
        "raw_Y": round(raw_y, 4),
        "raw_cond_retention": round(raw_y / raw_g, 6) if raw_g > 0 else "NA",
        "W_all": round(w_all, 6),
        "W_G": round(w_g, 6),
        "W_Y": round(w_y, 6),
        "pool_coverage": round(pool_cov, 6) if np.isfinite(pool_cov) else "NA",
        "cond_retention": round(cond_ret, 6) if np.isfinite(cond_ret) else "NA",
        "end_to_end_coverage": round(e2e_cov, 6) if np.isfinite(e2e_cov) else "NA",
        "macro_cond_retention": round(macro_ret, 6) if np.isfinite(macro_ret) else "NA",
        "n_pos_G_proteins": len(per_prot_ret),
    }


def run_task_05_07_08(cache_dir: Path, tbl_dir: Path) -> dict:
    """Execute Tasks 05, 07, and 08 across all 4 modes."""
    t05_summary_rows = []
    t05_per_prot_rows = []
    t05_exception_rows = []
    t07_rows = []
    t08_strata_rows = []
    t08_per_prot_rows = []
    t08_loco_rows = []
    t08_zero_g_rows = []

    for mode in MODES_ALL:
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        uniprot_ids = d["uniprot_ids"]
        offs = d["protein_offsets"]
        p_idx_arr = d["protein_idx"]
        w = d["group_weight"]
        plddt64 = d["plddt64"]
        d_clip64 = d["d_clip64"]
        tie_p = d["tie_priority"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        r2 = rank_order[:, 1]
        r3 = rank_order[:, 2]
        r4 = rank_order[:, 3]
        r5 = rank_order[:, 4]
        far_clip = d["far_idx_clip"]
        m_raw = d["M_raw"]
        comp_ids = d["component_id_per_prot"]

        state = d["state_d000"]
        g_lbl = d["G_d000"]
        y_r2 = d["Y_r2_d000"]
        y_r3 = d["Y_r3_d000"]
        y_r4 = d["Y_r4_d000"]
        y_r5 = d["Y_r5_d000"]
        y_far_clip = d["Y_far_clip_d000"]
        y_far_raw = d["Y_far_raw_d000"]
        y_far_clip_unif = d["Y_far_clip_unif_d000"]

        # Exact r1 + rand4 and r1 + oracle4
        n_g = len(g_lbl)
        rows_all = np.arange(n_g)
        s_r1 = state[rows_all, r1]
        n1_all = np.sum(state == 1, axis=1)
        n2_all = np.sum(state == 2, axis=1)
        # Number of other candidates matching opposite state of r1
        opp_cnt = np.where(s_r1 == 1, n2_all, np.where(s_r1 == 2, n1_all, 0))
        y_r1_rand4 = opp_cnt.astype(np.float64) / 4.0
        y_r1_oracle4 = (opp_cnt > 0).astype(np.uint8)
        reachable = ((g_lbl == 1) & (s_r1 != 0)).astype(np.uint8)
        if not np.array_equal(y_r1_oracle4, reachable):
            raise AssertionError(f"r1+oracle4 != R in {mode}")

        # Unconstrained 5-choose-2: rand_5c2 and max_div
        y_rand_5c2 = (n1_all * n2_all).astype(np.float64) / 10.0
        md_c1, md_c2 = compute_max_div_indices(plddt64, d_clip64, tie_p)
        y_max_div = evaluate_pair_y(state, md_c1, md_c2)
        max_div_keeps_r1_w = float(np.sum(w * ((md_c1 == r1) | (md_c2 == r1)))) / 107.0

        # ----- TASK 05 -----
        strats = [
            ("fixed_r1", "1+2", y_r2, None, 1.0),
            ("fixed_r1", "1+3", y_r3, None, 1.0),
            ("fixed_r1", "1+4", y_r4, None, 1.0),
            ("fixed_r1", "1+5", y_r5, None, 1.0),
            ("fixed_r1", "1+far", y_far_clip, None, 1.0),
            ("fixed_r1", "1+far_unif_tie", y_far_clip_unif, None, 1.0),
            ("fixed_r1", "1+far_raw_unclipped", y_far_raw, None, 1.0),
            ("fixed_r1_Mgt0", "1+far (M>0 only)", y_far_clip, m_raw > 0.0, 1.0),
            ("fixed_r1_Mgt0", "1+5 (M>0 only)", y_r5, m_raw > 0.0, 1.0),
            ("fixed_r1_bound", "r1+rand4 (exact)", y_r1_rand4, None, 1.0),
            ("fixed_r1_bound", "r1+oracle4 (R)", y_r1_oracle4, None, 1.0),
            ("unconstrained_5c2", "rand_5c2 (exact)", y_rand_5c2, None, 0.4),
            ("unconstrained_5c2", "max_div (D_clip)", y_max_div, None, max_div_keeps_r1_w),
        ]
        for grp_lbl, s_name, y_v, msk, keep_r1 in strats:
            st = summarize_strategy(y_v, g_lbl, w, offs, mask=msk)
            t05_summary_rows.append(
                {
                    "mode": mode,
                    "strategy_group": grp_lbl,
                    "strategy": s_name,
                    "keeps_r1_weighted_frac": round(keep_r1, 5),
                    **st,
                }
            )

        # Per-protein ranking ladder & exceptions
        for pi in range(107):
            sl = slice(int(offs[pi]), int(offs[pi + 1]))
            np_g = int(offs[pi + 1] - offs[pi])
            g_cnt = int(np.sum(g_lbl[sl]))
            r_cnt = int(np.sum(reachable[sl]))
            y12_c = int(np.sum(y_r2[sl]))
            y13_c = int(np.sum(y_r3[sl]))
            y14_c = int(np.sum(y_r4[sl]))
            y15_c = int(np.sum(y_r5[sl]))
            yfar_c = int(np.sum(y_far_clip[sl]))
            t05_per_prot_rows.append(
                {
                    "mode": mode,
                    "uniprot_id": str(uniprot_ids[pi]),
                    "n_groups": np_g,
                    "G_cnt": g_cnt,
                    "R_cnt": r_cnt,
                    "Y_12": y12_c,
                    "Y_13": y13_c,
                    "Y_14": y14_c,
                    "Y_15": y15_c,
                    "Y_far": yfar_c,
                    "diff_15_minus_12_e2e": round((y15_c - y12_c) / float(np_g), 6),
                    "diff_far_minus_15_e2e": round((yfar_c - y15_c) / float(np_g), 6),
                    "cond_12": round(y12_c / g_cnt, 6) if g_cnt > 0 else "NA",
                    "cond_15": round(y15_c / g_cnt, 6) if g_cnt > 0 else "NA",
                    "cond_far": round(yfar_c / g_cnt, 6) if g_cnt > 0 else "NA",
                    "flag_15_le_12": int(g_cnt > 0 and y15_c <= y12_c),
                    "flag_far_lt_15": int(g_cnt > 0 and yfar_c < y15_c),
                }
            )
            if g_cnt > 0 and (y15_c <= y12_c or yfar_c < y15_c):
                t05_exception_rows.append(
                    {
                        "mode": mode,
                        "uniprot_id": str(uniprot_ids[pi]),
                        "n_groups": np_g,
                        "G_cnt": g_cnt,
                        "Y_12": y12_c,
                        "Y_15": y15_c,
                        "Y_far": yfar_c,
                        "exception_15_le_12": int(y15_c <= y12_c),
                        "exception_far_lt_15": int(yfar_c < y15_c),
                    }
                )

        # ----- TASK 07: Decomposition of G=1 & Y_12=0 -----
        s_r2 = state[rows_all, r2]
        n_unclass = np.sum(state == 0, axis=1)
        loss_12 = (g_lbl == 1) & (y_r2 == 0)
        both_same = loss_12 & (s_r1 != 0) & (s_r1 == s_r2)
        at_least_one_unc = loss_12 & ((s_r1 == 0) | (s_r2 == 0))
        r1_unc_unreach = loss_12 & (s_r1 == 0)
        r1_cls_r2_unc = loss_12 & (s_r1 != 0) & (s_r2 == 0)

        # Exact reconciliation assertions
        if int(np.sum(both_same) + np.sum(at_least_one_unc)) != int(np.sum(loss_12)):
            raise AssertionError(f"Task 07 raw loss decomposition mismatch in {mode}")
        if int(np.sum(r1_unc_unreach) + np.sum(r1_cls_r2_unc)) != int(np.sum(at_least_one_unc)):
            raise AssertionError(f"Task 07 unclassified sub-decomposition mismatch in {mode}")

        comp_41 = (n_unclass == 0) & (((n1_all == 4) & (n2_all == 1)) | ((n1_all == 1) & (n2_all == 4)))
        comp_32 = (n_unclass == 0) & (((n1_all == 3) & (n2_all == 2)) | ((n1_all == 2) & (n2_all == 3)))
        comp_unc = n_unclass >= 1
        if int(np.sum(loss_12 & comp_41) + np.sum(loss_12 & comp_32) + np.sum(loss_12 & comp_unc)) != int(np.sum(loss_12)):
            raise AssertionError(f"Task 07 composition strata do not partition loss_12 in {mode}")

        tot_loss_w = float(np.sum(w[loss_12]))
        for cname, cmask in [
            ("ALL_G1_Y12_0", np.ones(n_g, dtype=bool)),
            ("comp_4_1", comp_41),
            ("comp_3_2", comp_32),
            ("comp_with_unclassified", comp_unc),
        ]:
            m_tot = loss_12 & cmask
            m_same = both_same & cmask
            m_unc = at_least_one_unc & cmask
            m_r1u = r1_unc_unreach & cmask
            m_r2u = r1_cls_r2_unc & cmask
            w_tot = float(np.sum(w[m_tot]))
            w_same = float(np.sum(w[m_same]))
            w_unc = float(np.sum(w[m_unc]))
            w_r1u = float(np.sum(w[m_r1u]))
            w_r2u = float(np.sum(w[m_r2u]))
            if abs((w_same + w_unc) - w_tot) > 1e-12:
                raise AssertionError(f"Task 07 weighted reconciliation failed in {mode} {cname}")
            t07_rows.append(
                {
                    "mode": mode,
                    "stratum": cname,
                    "raw_total_loss": int(np.sum(m_tot)),
                    "raw_both_same_state": int(np.sum(m_same)),
                    "raw_at_least_one_unclassified": int(np.sum(m_unc)),
                    "raw_r1_unclassified_unreachable": int(np.sum(m_r1u)),
                    "raw_r1_classified_r2_unclassified": int(np.sum(m_r2u)),
                    "W_total_loss": round(w_tot, 6),
                    "W_share_of_all_loss": round(w_tot / tot_loss_w, 6) if tot_loss_w > 0 else "NA",
                    "W_both_same_state": round(w_same, 6),
                    "W_same_state_share_within_stratum": round(w_same / w_tot, 6) if w_tot > 0 else "NA",
                    "W_at_least_one_unclassified": round(w_unc, 6),
                    "W_unclassified_share_within_stratum": round(w_unc / w_tot, 6) if w_tot > 0 else "NA",
                    "W_r1_unclassified_unreachable": round(w_r1u, 6),
                    "W_r1_classified_r2_unclassified": round(w_r2u, 6),
                }
            )

        # ----- TASK 08: Reconciling r5 vs far Divergence -----
        mask_all = np.ones(n_g, dtype=bool)
        mask_g = g_lbl == 1
        mask_r = reachable == 1
        mask_f = r5 != far_clip
        mask_rf = mask_r & mask_f

        both_hit = (y_far_clip == 1) & (y_r5 == 1)
        far_only = (y_far_clip == 1) & (y_r5 == 0)
        r5_only = (y_far_clip == 0) & (y_r5 == 1)
        neither = (y_far_clip == 0) & (y_r5 == 0)

        # Assert solo wins ONLY occur in R ∩ F
        if np.any(far_only & ~mask_rf) or np.any(r5_only & ~mask_rf):
            raise AssertionError(f"Solo win found outside R∩F in {mode}!")

        dw_ref = float(np.sum(w[far_only]) - np.sum(w[r5_only]))
        for s_lbl, sm in [("All", mask_all), ("G", mask_g), ("R", mask_r), ("R_and_F", mask_rf)]:
            w_s = float(np.sum(w[sm]))
            w_both = float(np.sum(w[sm & both_hit]))
            w_fo = float(np.sum(w[sm & far_only]))
            w_r5o = float(np.sum(w[sm & r5_only]))
            w_nei = float(np.sum(w[sm & neither]))
            dw = w_fo - w_r5o
            if abs(dw - dw_ref) > 1e-12:
                raise AssertionError(f"ΔW invariance violated in {mode} {s_lbl}: {dw} vs {dw_ref}")
            n_prots_s = len(set(p_idx_arr[sm].tolist()))
            t08_strata_rows.append(
                {
                    "mode": mode,
                    "stratum": s_lbl,
                    "raw_groups": int(np.sum(sm)),
                    "W_stratum": round(w_s, 6),
                    "n_proteins": n_prots_s,
                    "raw_both_hit": int(np.sum(sm & both_hit)),
                    "raw_far_only": int(np.sum(sm & far_only)),
                    "raw_r5_only": int(np.sum(sm & r5_only)),
                    "raw_neither": int(np.sum(sm & neither)),
                    "raw_Y_r5": int(np.sum(y_r5[sm])),
                    "raw_Y_far": int(np.sum(y_far_clip[sm])),
                    "W_both_hit": round(w_both, 6),
                    "W_far_only": round(w_fo, 6),
                    "W_r5_only": round(w_r5o, 6),
                    "W_neither": round(w_nei, 6),
                    "W_Y_r5": round(w_both + w_r5o, 6),
                    "W_Y_far": round(w_both + w_fo, 6),
                    "delta_W": round(dw, 6),
                    "rate_r5_in_stratum": round((w_both + w_r5o) / w_s, 6) if w_s > 0 else "NA",
                    "rate_far_in_stratum": round((w_both + w_fo) / w_s, 6) if w_s > 0 else "NA",
                    "net_gain_deltaW_over_Wstratum": round(dw / w_s, 6) if w_s > 0 else "NA",
                    "raw_net_diff_over_raw_groups": round((int(np.sum(sm & far_only)) - int(np.sum(sm & r5_only))) / float(np.sum(sm)), 6) if np.sum(sm) > 0 else "NA",
                }
            )

        # Record zero-G proteins and r1-unclassified G=1 groups
        zero_g_prots = [str(uniprot_ids[pi]) for pi in range(107) if int(np.sum(g_lbl[offs[pi] : offs[pi + 1]])) == 0]
        r1_unc_g1 = (g_lbl == 1) & (s_r1 == 0)
        t08_zero_g_rows.append(
            {
                "mode": mode,
                "n_zero_G_proteins": len(zero_g_prots),
                "n_pos_G_proteins": 107 - len(zero_g_prots),
                "raw_G1_r1_unclassified_groups": int(np.sum(r1_unc_g1)),
                "W_G1_r1_unclassified": round(float(np.sum(w[r1_unc_g1])), 6),
                "n_proteins_with_G1_r1_unclassified": len(set(p_idx_arr[r1_unc_g1].tolist())),
            }
        )

        # Per-protein net contributions
        for pi in range(107):
            sl = slice(int(offs[pi]), int(offs[pi + 1]))
            np_g = int(offs[pi + 1] - offs[pi])
            fo_c = int(np.sum(far_only[sl]))
            r5o_c = int(np.sum(r5_only[sl]))
            rf_c = int(np.sum(mask_rf[sl]))
            g_c = int(np.sum(mask_g[sl]))
            t08_per_prot_rows.append(
                {
                    "mode": mode,
                    "uniprot_id": str(uniprot_ids[pi]),
                    "component_id": int(comp_ids[pi]),
                    "n_groups": np_g,
                    "G_cnt": g_c,
                    "R_and_F_cnt": rf_c,
                    "far_only_cnt": fo_c,
                    "r5_only_cnt": r5o_c,
                    "net_raw_cnt": fo_c - r5o_c,
                    "net_W_contrib": round((fo_c - r5o_c) / float(np_g), 6),
                    "share_of_mode_deltaW": round(((fo_c - r5o_c) / float(np_g)) / dw_ref, 6) if abs(dw_ref) > 1e-12 else "NA",
                }
            )

        # Leave-one-component-out sensitivity across all 103 components
        w_all_tot = 107.0
        w_g_tot = float(np.sum(w[mask_g]))
        w_r_tot = float(np.sum(w[mask_r]))
        w_rf_tot = float(np.sum(w[mask_rf]))
        for cid in range(103):
            c_prots = np.where(comp_ids == cid)[0]
            c_mask = np.isin(p_idx_arr, c_prots)
            keep = ~c_mask
            dw_loco = float(np.sum(w[keep & far_only]) - np.sum(w[keep & r5_only]))
            wg_loco = float(np.sum(w[keep & mask_g]))
            wr_loco = float(np.sum(w[keep & mask_r]))
            wrf_loco = float(np.sum(w[keep & mask_rf]))
            wall_loco = float(np.sum(w[keep]))
            members = ";".join(str(uniprot_ids[i]) for i in c_prots)
            t08_loco_rows.append(
                {
                    "mode": mode,
                    "dropped_component_id": cid,
                    "dropped_members": members,
                    "dropped_delta_W": round(dw_ref - dw_loco, 6),
                    "remaining_delta_W": round(dw_loco, 6),
                    "remaining_e2e_gain_pp": round(100.0 * dw_loco / wall_loco, 4),
                    "remaining_condG_gain_pp": round(100.0 * dw_loco / wg_loco, 4) if wg_loco > 0 else "NA",
                    "remaining_condR_gain_pp": round(100.0 * dw_loco / wr_loco, 4) if wr_loco > 0 else "NA",
                    "remaining_condRF_gain_pp": round(100.0 * dw_loco / wrf_loco, 4) if wrf_loco > 0 else "NA",
                }
            )

    # Save Task 05, 07, 08 CSVs
    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(tbl_dir / "05_ranking_ladder_summary.csv", t05_summary_rows)
    write_csv(tbl_dir / "05_per_protein_ranking_ladder.csv", t05_per_prot_rows)
    write_csv(tbl_dir / "05_ranking_ladder_exceptions.csv", t05_exception_rows)
    write_csv(tbl_dir / "07_top2_loss_decomposition.csv", t07_rows)
    write_csv(tbl_dir / "08_r5_vs_far_reconciliation.csv", t08_strata_rows)
    write_csv(tbl_dir / "08_r5_vs_far_per_protein.csv", t08_per_prot_rows)
    write_csv(tbl_dir / "08_r5_vs_far_leave_one_component_out.csv", t08_loco_rows)
    write_csv(tbl_dir / "08_zero_G_and_r1_unclassified_summary.csv", t08_zero_g_rows)

    return {
        "t05_summary": t05_summary_rows,
        "t07_rows": t07_rows,
        "t08_strata": t08_strata_rows,
    }


def extract_strict_pdb4_from_ext(dset: str, protein: str, s0: str, s1: str) -> set[str]:
    """Extract strict 4-character PDB codes without misparsing TP16 numeric suffixes."""
    out: set[str] = set()
    if dset == "tp16":
        return out  # TP16 uses transporter gene/locus identifiers, not PDB codes
    for field in (protein, s0, s1):
        clean = re.sub(r"\.pdb$", "", field or "", flags=re.I)
        for tok in re.split(r"[^A-Za-z0-9]+", clean):
            if PDB4_EXACT_RE.match(tok):
                out.add(tok.upper())
    return out


def run_task_06_external(tbl_dir: Path, tie_seed: int = 20261213, boot_seed: int = 27182, n_boot: int = 2000) -> dict:
    """Task 06: Full-key regex external verification across 6 cells + pooled component bootstrap + 5AOE/5ly6_B sensitivity."""
    # Load all 107 primary UniProt IDs and all 219 primary 4-char PDB codes (207 designated + 12 extra)
    comp_csv = CS_ROOT / "configs" / "component_mapping_107_to_103.csv"
    our_uniprots: set[str] = set()
    our_pdbs_all219: set[str] = set()
    our_pdbs_desig207: set[str] = set()
    with comp_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            our_uniprots.add(r["uniprot_id"].upper())
            our_pdbs_desig207.add(r["state_1_id"].split("_")[0].upper())
            our_pdbs_desig207.add(r["state_2_id"].split("_")[0].upper())
            for tok in r["pdb_4char_set"].split(";"):
                if tok:
                    our_pdbs_all219.add(tok.upper())

    assert len(our_pdbs_desig207) == 207
    assert len(our_pdbs_all219) == 219

    ext_zip = DOWNLOADS_DIR / "model_quality_data.zip"
    summary_targets: dict[tuple[str, str], dict] = {}
    with zipfile.ZipFile(ext_zip, "r") as zf:
        with zf.open("model_quality_data/per_target_summary.csv") as f:
            for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
                key = (r["dset"], r["protein"])
                if key not in summary_targets:
                    pdbs = extract_strict_pdb4_from_ext(r["dset"], r["protein"], r["s0"], r["s1"])
                    ov_u = r["protein"].upper() in our_uniprots
                    ov_desig = sorted(pdbs & our_pdbs_desig207)
                    ov_extra = sorted(pdbs & (our_pdbs_all219 - our_pdbs_desig207))
                    summary_targets[key] = {
                        "dset": r["dset"],
                        "protein": r["protein"],
                        "s0": r["s0"],
                        "s1": r["s1"],
                        "TMref": float(r["TMref"]),
                        "pdb4_set": pdbs,
                        "excluded": bool(ov_u or ov_desig or ov_extra),
                        "excl_reason": ";".join(
                            ([f"uniprot:{r['protein']}"] if ov_u else [])
                            + ([f"desig_pdb:{','.join(ov_desig)}"] if ov_desig else [])
                            + ([f"extra_pdb:{','.join(ov_extra)}"] if ov_extra else [])
                        ),
                    }

        # Audit exclusion totals
        total_ext = len(summary_targets)
        excl_by_dset = Counter(v["dset"] for v in summary_targets.values() if v["excluded"])
        kept_by_dset = Counter(v["dset"] for v in summary_targets.values() if not v["excluded"])
        extra_only_excl = [k for k, v in summary_targets.items() if ("extra_pdb:" in v["excl_reason"]) and ("desig_pdb:" not in v["excl_reason"]) and ("uniprot:" not in v["excl_reason"])]

        assert total_ext == 369, f"Expected 369 total external records, got {total_ext}"
        assert excl_by_dset["oc23"] == 23 and excl_by_dset["cfold"] == 12
        assert kept_by_dset["cfold"] == 226 and kept_by_dset["fold-switches"] == 92 and kept_by_dset["tp16"] == 16
        assert len(extra_only_excl) == 0, f"Unexpected extra-PDB-only exclusions: {extra_only_excl}"

        # Build external shared-PDB connected components across the 334 kept records (identifying 5AOE <-> 5ly6_B)
        kept_keys = sorted(k for k, v in summary_targets.items() if not v["excluded"])
        parent = list(range(len(kept_keys)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        ext_pdb_to_idx: dict[str, list[int]] = defaultdict(list)
        for idx, k in enumerate(kept_keys):
            for code in summary_targets[k]["pdb4_set"]:
                ext_pdb_to_idx[code].append(idx)
        shared_ext_pdbs = {}
        for code, idxs in sorted(ext_pdb_to_idx.items()):
            if len(idxs) > 1:
                shared_ext_pdbs[code] = [f"{kept_keys[i][0]}:{kept_keys[i][1]}" for i in idxs]
                for j in idxs[1:]:
                    union(idxs[0], j)
        ext_comp_map = {kept_keys[i]: find(i) for i in range(len(kept_keys))}

        # Save exclusion & overlap audit table
        excl_rows = [
            {
                "dset": v["dset"],
                "target": v["protein"],
                "s0": v["s0"],
                "s1": v["s1"],
                "pdb4_extracted": ";".join(sorted(v["pdb4_set"])),
                "excluded": int(v["excluded"]),
                "exclusion_reason": v["excl_reason"],
                "ext_component_id": ext_comp_map.get((v["dset"], v["protein"]), -1),
            }
            for v in sorted(summary_targets.values(), key=lambda x: (x["dset"], x["protein"]))
        ]
        with (tbl_dir / "06_external_target_manifest.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(excl_rows[0].keys()))
            w.writeheader()
            w.writerows(excl_rows)

        # Parse all 6 per-model CSVs strictly via seed-(\d+)_sample-(\d+) (zero row-order fallback!)
        parse_audit_rows = []
        cell_target_metrics: dict[tuple[str, str], dict[str, dict]] = {}

        for dset in ("cfold", "fold-switches", "tp16"):
            for ext_method in ("AF3vanilla", "AFsample3"):
                mem = f"model_quality_data/per_model/{dset}/{ext_method}.csv"
                all_groups: dict[tuple[str, str, int], list[tuple[int, float, int, str]]] = defaultdict(list)
                all_rows_per_prot: Counter = Counter()
                n_total_rows = 0
                n_unparsed = 0
                n_dup_keys = 0
                seen_model_keys: set[tuple[str, str, int, int]] = set()
                by_prot_all_models: dict[str, list[tuple[float, int, int]]] = defaultdict(list)

                with zf.open(mem) as f:
                    for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
                        n_total_rows += 1
                        prot = r["protein"]
                        all_rows_per_prot[prot] += 1
                        m = EXT_SEED_SAMPLE_RE.search(r["model_name"])
                        if not m:
                            n_unparsed += 1
                            continue
                        pref = r["model_name"][: m.start()]
                        sd = int(m.group(1))
                        sp = int(m.group(2))
                        mk = (prot, pref, sd, sp)
                        if mk in seen_model_keys:
                            n_dup_keys += 1
                            continue
                        seen_model_keys.add(mk)
                        tinfo = summary_targets[(dset, prot)]
                        thr = max(0.8, tinfo["TMref"])
                        t0_v = float(r["TM_s0"])
                        t1_v = float(r["TM_s1"])
                        conf = float(r["confidence"])
                        st = 1 if (t0_v > thr and t0_v > t1_v) else (2 if (t1_v > thr and t1_v > t0_v) else 0)
                        tp = canonical_tie_priority(tie_seed, f"EXT|{dset}|{ext_method}|{prot}|{pref}|seed-{sd}|sample-{sp}")
                        all_groups[(prot, pref, sd)].append((sp, conf, st, tp))
                        by_prot_all_models[prot].append((conf, st, tp))

                if n_unparsed > 0 or n_dup_keys > 0:
                    raise AssertionError(f"External parse anomaly in {dset}/{ext_method}: unparsed={n_unparsed}, dups={n_dup_keys}")

                # Check sample-5 / {0,1,2,4,5} stats before & after exclusion
                n_grp_01245_all = 0
                prots_01245_all = set()
                n_grp_01245_kept = 0
                prots_01245_kept = set()
                n_bad_groups = 0

                prot_groups: dict[str, list[list[tuple[int, float, int, int]]]] = defaultdict(list)
                for (prot, pref, sd), glist in all_groups.items():
                    samps = sorted(x[0] for x in glist)
                    if len(glist) != 5 or len(set(samps)) != 5:
                        n_bad_groups += 1
                        continue
                    is_kept = not summary_targets[(dset, prot)]["excluded"]
                    if samps == [0, 1, 2, 4, 5]:
                        n_grp_01245_all += 1
                        prots_01245_all.add(prot)
                        if is_kept:
                            n_grp_01245_kept += 1
                            prots_01245_kept.add(prot)
                    if is_kept:
                        prot_groups[prot].append(glist)

                if n_bad_groups > 0:
                    raise AssertionError(f"Groups with !=5 distinct samples in {dset}/{ext_method}: {n_bad_groups}")

                # Verify 200 groups / 1000 rows per kept target
                kept_prots = sorted(k[1] for k in kept_keys if k[0] == dset)
                bad_cnt_prots = [p for p in kept_prots if len(prot_groups[p]) != 200 or all_rows_per_prot[p] != 1000]
                parse_audit_rows.append(
                    {
                        "dset": dset,
                        "method": ext_method,
                        "total_rows_all_targets": n_total_rows,
                        "unparsed_rows": n_unparsed,
                        "duplicate_keys": n_dup_keys,
                        "bad_groups_ne5_distinct": n_bad_groups,
                        "targets_01245_all": len(prots_01245_all),
                        "groups_01245_all": n_grp_01245_all,
                        "targets_01245_kept": len(prots_01245_kept),
                        "groups_01245_kept": n_grp_01245_kept,
                        "kept_targets_count": len(kept_prots),
                        "kept_targets_not_200grp_1000row": len(bad_cnt_prots),
                    }
                )

                # Compute per-target single-5-group and full-pool-1000 metrics
                t_metrics: dict[str, dict] = {}
                for prot in kept_prots:
                    items = by_prot_all_models[prot]
                    all_st = {x[1] for x in items}
                    fp_dual = int(1 in all_st and 2 in all_st)
                    by_c = sorted(items, key=lambda x: (x[0], x[2]), reverse=True)
                    fp_top2 = int(1 in {x[1] for x in by_c[:2]} and 2 in {x[1] for x in by_c[:2]})
                    fp_top5 = int(1 in {x[1] for x in by_c[:5]} and 2 in {x[1] for x in by_c[:5]})

                    g_list = prot_groups[prot]
                    ng = len(g_list)
                    g_sum = 0
                    y_rk = [0, 0, 0, 0]  # 1+2, 1+3, 1+4, 1+5
                    y_rand4 = 0.0
                    y_ora4 = 0
                    for gl in g_list:
                        gs = sorted(gl, key=lambda x: (x[1], x[3]), reverse=True)
                        sts = [x[2] for x in gs]
                        has_g = int(1 in sts and 2 in sts)
                        g_sum += has_g
                        s0 = sts[0]
                        for k_i in range(1, 5):
                            sk = sts[k_i]
                            if (s0 == 1 and sk == 2) or (s0 == 2 and sk == 1):
                                y_rk[k_i - 1] += 1
                        opp = sum(1 for sk in sts[1:] if (s0 == 1 and sk == 2) or (s0 == 2 and sk == 1))
                        y_rand4 += opp / 4.0
                        if opp > 0:
                            y_ora4 += 1

                    t_metrics[prot] = {
                        "dset": dset,
                        "protein": prot,
                        "comp_id": ext_comp_map[(dset, prot)],
                        "n_groups": ng,
                        "G_cnt": g_sum,
                        "G_rate": g_sum / float(ng),
                        "Y12_rate": y_rk[0] / float(ng),
                        "Y13_rate": y_rk[1] / float(ng),
                        "Y14_rate": y_rk[2] / float(ng),
                        "Y15_rate": y_rk[3] / float(ng),
                        "Yrand4_rate": y_rand4 / float(ng),
                        "Yora4_rate": y_ora4 / float(ng),
                        "fp_dual": fp_dual,
                        "fp_top2": fp_top2,
                        "fp_top5": fp_top5,
                    }
                cell_target_metrics[(dset, ext_method)] = t_metrics

    # Helper to aggregate a list of target dicts + paired component bootstrap for (1+5 - 1+2)
    def aggregate_ext_subset(subset_name: str, ext_method: str, target_dicts: list[dict], exclude_pair: bool = False) -> dict:
        if exclude_pair:
            target_dicts = [t for t in target_dicts if not ((t["dset"] == "cfold" and t["protein"] == "5AOE") or (t["dset"] == "fold-switches" and t["protein"] == "5ly6_B"))]
        n_t = len(target_dicts)
        # Group by ext component_id for paired bootstrap
        by_comp: dict[int, list[dict]] = defaultdict(list)
        for t in target_dicts:
            by_comp[t["comp_id"]].append(t)
        comp_list = [by_comp[cid] for cid in sorted(by_comp.keys())]
        n_c = len(comp_list)

        w_g = sum(t["G_rate"] for t in target_dicts)
        w_12 = sum(t["Y12_rate"] for t in target_dicts)
        w_13 = sum(t["Y13_rate"] for t in target_dicts)
        w_14 = sum(t["Y14_rate"] for t in target_dicts)
        w_15 = sum(t["Y15_rate"] for t in target_dicts)
        w_r4 = sum(t["Yrand4_rate"] for t in target_dicts)
        w_o4 = sum(t["Yora4_rate"] for t in target_dicts)

        raw_g = sum(t["G_cnt"] for t in target_dicts)
        raw_tot = sum(t["n_groups"] for t in target_dicts)
        n_pos_t = sum(1 for t in target_dicts if t["G_cnt"] > 0)

        # Component-level paired bootstrap for cond(1+5) - cond(1+2) and e2e(1+5) - e2e(1+2)
        rng = np.random.default_rng(boot_seed)
        c_g = np.array([sum(t["G_rate"] for t in cl) for cl in comp_list], dtype=np.float64)
        c_12 = np.array([sum(t["Y12_rate"] for t in cl) for cl in comp_list], dtype=np.float64)
        c_15 = np.array([sum(t["Y15_rate"] for t in cl) for cl in comp_list], dtype=np.float64)
        c_sz = np.array([len(cl) for cl in comp_list], dtype=np.float64)

        b_cond_diff = []
        b_e2e_diff = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_c, size=n_c)
            bg = float(np.sum(c_g[idx]))
            b12 = float(np.sum(c_12[idx]))
            b15 = float(np.sum(c_15[idx]))
            bsz = float(np.sum(c_sz[idx]))
            if bg > 0:
                b_cond_diff.append((b15 - b12) / bg)
            b_e2e_diff.append((b15 - b12) / bsz)

        cond_ci = (float(np.quantile(b_cond_diff, 0.025)), float(np.quantile(b_cond_diff, 0.975))) if b_cond_diff else (float("nan"), float("nan"))
        e2e_ci = (float(np.quantile(b_e2e_diff, 0.025)), float(np.quantile(b_e2e_diff, 0.975)))

        fp_dual = sum(t["fp_dual"] for t in target_dicts)
        fp_top2 = sum(t["fp_top2"] for t in target_dicts)
        fp_top5 = sum(t["fp_top5"] for t in target_dicts)

        return {
            "subset": subset_name,
            "method": ext_method,
            "exclude_5AOE_5ly6B": int(exclude_pair),
            "n_target_records": n_t,
            "n_pdb_components": n_c,
            "n_targets_with_5sample_G1": n_pos_t,
            "raw_groups": raw_tot,
            "raw_G_groups": raw_g,
            "W_G": round(w_g, 4),
            "pool_G_rate": round(w_g / n_t, 6),
            "cond_12": round(w_12 / w_g, 6) if w_g > 0 else "NA",
            "cond_13": round(w_13 / w_g, 6) if w_g > 0 else "NA",
            "cond_14": round(w_14 / w_g, 6) if w_g > 0 else "NA",
            "cond_15": round(w_15 / w_g, 6) if w_g > 0 else "NA",
            "cond_r1_rand4": round(w_r4 / w_g, 6) if w_g > 0 else "NA",
            "cond_r1_oracle4": round(w_o4 / w_g, 6) if w_g > 0 else "NA",
            "cond_diff_15_minus_12": round((w_15 - w_12) / w_g, 6) if w_g > 0 else "NA",
            "cond_diff_15_minus_12_ci95_lo": round(cond_ci[0], 6) if np.isfinite(cond_ci[0]) else "NA",
            "cond_diff_15_minus_12_ci95_hi": round(cond_ci[1], 6) if np.isfinite(cond_ci[1]) else "NA",
            "e2e_diff_15_minus_12": round((w_15 - w_12) / n_t, 6),
            "e2e_diff_15_minus_12_ci95_lo": round(e2e_ci[0], 6),
            "e2e_diff_15_minus_12_ci95_hi": round(e2e_ci[1], 6),
            "boot_valid_n": len(b_cond_diff),
            "fullpool_1000_dual_targets": fp_dual,
            "fullpool_top2_dual_targets": fp_top2,
            "fullpool_top5_dual_targets": fp_top5,
            "fullpool_top2_loss_rate": round(1.0 - fp_top2 / fp_dual, 6) if fp_dual > 0 else "NA",
        }

    ext_summary_rows = []
    ext_sens_rows = []
    for ext_method in ("AF3vanilla", "AFsample3"):
        pooled_all = []
        for dset in ("cfold", "fold-switches", "tp16"):
            tlist = list(cell_target_metrics[(dset, ext_method)].values())
            pooled_all.extend(tlist)
            ext_summary_rows.append(aggregate_ext_subset(dset, ext_method, tlist, exclude_pair=False))
            if dset in ("cfold", "fold-switches"):
                ext_sens_rows.append(aggregate_ext_subset(dset, ext_method, tlist, exclude_pair=True))
        ext_summary_rows.append(aggregate_ext_subset("pooled_334_records_333_components", ext_method, pooled_all, exclude_pair=False))
        ext_sens_rows.append(aggregate_ext_subset("pooled_332_excl_5AOE_5ly6B", ext_method, pooled_all, exclude_pair=True))

    with (tbl_dir / "06_external_parse_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(parse_audit_rows[0].keys()))
        w.writeheader()
        w.writerows(parse_audit_rows)

    with (tbl_dir / "06_external_six_cell_ranking.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ext_summary_rows[0].keys()))
        w.writeheader()
        w.writerows(ext_summary_rows)

    with (tbl_dir / "06_external_5aoe_5ly6_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ext_sens_rows[0].keys()))
        w.writeheader()
        w.writerows(ext_sens_rows)

    return {
        "parse_audit": parse_audit_rows,
        "six_cell": ext_summary_rows,
        "shared_ext_pdbs": shared_ext_pdbs,
    }


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    cache_dir = CS_ROOT / "results" / "cache"
    tbl_dir = CS_ROOT / "results" / "tables"

    r578 = run_task_05_07_08(cache_dir, tbl_dir)
    r6 = run_task_06_external(tbl_dir)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_run_log(
        "run_05_06_07_08_selection_analysis.py",
        f"{sys.executable} scripts/run_05_06_07_08_selection_analysis.py",
        elapsed,
        peak_mb,
        {"shared_ext_pdbs": r6["shared_ext_pdbs"]},
    )

    print(f"Tasks 05-08 completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")
    print("\n--- Task 05 Ranking Ladder (Weighted Conditional Retention) ---")
    by_m = defaultdict(dict)
    for r in r578["t05_summary"]:
        by_m[r["mode"]][r["strategy"]] = r
    for m in MODES_ALL:
        d = by_m[m]
        print(
            f"  {m:15s}: W(G)={d['1+2']['W_G']:.3f} | 1+2={100*d['1+2']['cond_retention']:.2f}%, "
            f"1+3={100*d['1+3']['cond_retention']:.2f}%, 1+4={100*d['1+4']['cond_retention']:.2f}%, "
            f"1+5={100*d['1+5']['cond_retention']:.2f}%, 1+far={100*d['1+far']['cond_retention']:.2f}%, "
            f"rand4={100*d['r1+rand4 (exact)']['cond_retention']:.2f}%, oracle4={100*d['r1+oracle4 (R)']['cond_retention']:.2f}%"
        )

    print("\n--- Task 06 External Six-Cell Summary ---")
    for r in r6["six_cell"]:
        if r["cond_12"] != "NA":
            print(
                f"  {r['subset']:32s} | {r['method']:10s} | n={r['n_target_records']:3d} (c={r['n_pdb_components']:3d}) | "
                f"G={r['raw_G_groups']:4d} | 1+2={100*r['cond_12']:5.2f}% -> 1+5={100*r['cond_15']:5.2f}% "
                f"(Δ={100*r['cond_diff_15_minus_12']:+6.2f}pp [{100*r['cond_diff_15_minus_12_ci95_lo']:+.2f},{100*r['cond_diff_15_minus_12_ci95_hi']:+.2f}])"
            )

    print("\n--- Task 08 r5 vs far Divergence (R_and_F and G) ---")
    for r in r578["t08_strata"]:
        if r["stratum"] in ("G", "R_and_F"):
            print(
                f"  {r['mode']:15s} | {r['stratum']:7s} | raw={r['raw_groups']:5d} | W={r['W_stratum']:6.3f} | "
                f"fo/r5o(raw)={r['raw_far_only']:3d}/{r['raw_r5_only']:3d} | ΔW={r['delta_W']:+.4f} | "
                f"gain={100*r['net_gain_deltaW_over_Wstratum']:+6.2f}pp"
            )


if __name__ == "__main__":
    main()
