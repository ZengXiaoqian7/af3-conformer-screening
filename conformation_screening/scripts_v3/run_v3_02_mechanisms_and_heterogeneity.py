#!/usr/bin/env python3
"""V3 Script 02 (P0-2, Act 2):
Mechanistic anatomy of why confidence ranking diverges from conformational coverage:
1. Rank-wise (r1..r5) conformational state distribution & confidence decay across 4 modes x 3 metrics.
2. Label-invariant protein-level state-dependent confidence bias:
   - Unsigned separation magnitude: |Δc| and nonparametric distribution AUC = max(AUC, 1-AUC) in [0.5, 1.0].
   - Directional alignment with sampled frequency: Δc_{maj-min} and AUC_{maj > min} in [0, 1].
   - Mechanistic regimes explaining BOTH "r5 near-100% rescue" (high aligned separation, e.g. P71447)
     and "1+2 competitive / 1+2 >= 1+5" (low separation or anti-aligned minority-higher confidence).
3. Protein heterogeneity & benchmark structure:
   - Hit concentration (Gini, Top-5/10/20 cumulative share).
   - Conformational amplitude τ_p stratification (0.80 large vs 0.80-0.90 moderate vs >0.90 local).
   - AF3 training temporal cutoff stratification via deposition_status (before_af2 vs after_af2 vs after_af3).
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_v3_01_sampling_ranking_external import compute_far_given_r1, per_protein_means, rank_candidates_by_metric
from src.components_and_distances import evaluate_pair_y
from src.runtime import configure_runtime_limits, current_peak_rss_mb
from v3_stats import (
    CACHE_DIR,
    MODES_ALL,
    TBL_V3_DIR,
    aggregate_protein_to_component,
    component_bootstrap_spearman,
    unstratified_component_bootstrap_ratio,
    write_csv,
)


def gini_coefficient(x: np.ndarray) -> float:
    arr = np.sort(np.asarray(x, dtype=np.float64))
    arr = arr[arr >= 0]
    n = len(arr)
    s = float(np.sum(arr))
    if n == 0 or s <= 0.0:
        return float("nan")
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * arr) / (n * s))


def classify_tau_stratum(tau_p: float) -> str:
    if tau_p <= 0.8000001:
        return "large_tau_eq_0.80"
    if tau_p <= 0.9000001:
        return "moderate_0.80_to_0.90"
    return "local_tau_gt_0.90"


def classify_dep_3way(s1: str, s2: str) -> str:
    pair = (str(s1).strip(), str(s2).strip())
    if "after_af3" in pair:
        return "any_after_af3"
    if pair[0] == "before_af2" and pair[1] == "before_af2":
        return "both_before_af2"
    return "after_af2_pre_af3"


def classify_dep_4way(s1: str, s2: str) -> str:
    pair = (str(s1).strip(), str(s2).strip())
    n_af3 = sum(1 for x in pair if x == "after_af3")
    if n_af3 == 2:
        return "both_after_af3"
    if n_af3 == 1:
        return "one_after_af3"
    if pair[0] == "before_af2" and pair[1] == "before_af2":
        return "both_before_af2"
    return "after_af2_pre_af3"


def classify_bias_regime(auc_maj_gt_min: float) -> str:
    if not np.isfinite(auc_maj_gt_min):
        return "single_state_only"
    if auc_maj_gt_min >= 0.70:
        return "aligned_high_sep_ge0.70"
    if auc_maj_gt_min >= 0.55:
        return "aligned_mod_0.55_0.70"
    if auc_maj_gt_min > 0.45:
        return "near_neutral_0.45_0.55"
    return "anti_aligned_le0.45"


def run_mechanisms_and_heterogeneity(n_boot: int = 5000, boot_seed: int = 27182) -> dict[str, Any]:
    rank_profile_rows: list[dict[str, Any]] = []
    prot_bias_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    conc_rows: list[dict[str, Any]] = []
    strat_rows: list[dict[str, Any]] = []

    for mode in MODES_ALL:
        d = np.load(CACHE_DIR / f"mode_{mode}_float64.npz", allow_pickle=False)
        uids = d["uniprot_ids"]
        dep1 = d["deposition_status1"]
        dep2 = d["deposition_status2"]
        ref_tm = d["ref_tm_pair64"]
        tau_arr = np.maximum(0.8, np.maximum(ref_tm[:, 0], ref_tm[:, 1]))
        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        w = d["group_weight"]
        plddt64 = d["plddt64"]
        ptm64 = d["ptm64"]
        pae64 = d["pae64"]
        d_clip64 = d["d_clip64"]
        tie_p = d["tie_priority"]
        comp_ids = d["component_id_per_prot"]
        state = d["state_d000"]
        g_lbl = d["G_d000"]
        y12 = d["Y_r2_d000"]
        y15 = d["Y_r5_d000"]
        yfar = d["Y_far_clip_d000"]
        n_g = len(g_lbl)
        rows_all = np.arange(n_g)

        # First compute each protein's overall majority/minority sampled state across all candidates in this mode
        prot_maj_state = np.zeros(107, dtype=np.int8)
        prot_min_state = np.zeros(107, dtype=np.int8)
        for pi in range(107):
            sl = slice(int(offs[pi]), int(offs[pi + 1]))
            st_p = state[sl]
            c1 = int(np.sum(st_p == 1))
            c2 = int(np.sum(st_p == 2))
            if c1 == 0 and c2 == 0:
                prot_maj_state[pi] = 0
                prot_min_state[pi] = 0
            elif c1 >= c2:
                prot_maj_state[pi] = 1
                prot_min_state[pi] = 2
            else:
                prot_maj_state[pi] = 2
                prot_min_state[pi] = 1

        maj_per_group = prot_maj_state[p_idx]  # [N_G]
        min_per_group = prot_min_state[p_idx]  # [N_G]

        # 1. Rank-wise (r1..r5) profile across 3 ranking metrics
        for m_name, m_arr in [("pLDDT", plddt64), ("pTM", ptm64), ("neg_PAE", -pae64)]:
            rk = rank_candidates_by_metric(m_arr, tie_p)
            r1 = rk[:, 0]
            st_ord = np.take_along_axis(state, rk.astype(np.int64), axis=1)
            pld_ord = np.take_along_axis(plddt64, rk.astype(np.int64), axis=1)
            ptm_ord = np.take_along_axis(ptm64, rk.astype(np.int64), axis=1)
            pae_ord = np.take_along_axis(pae64, rk.astype(np.int64), axis=1)
            d_from_r1 = d_clip64[rows_all[:, None], r1[:, None], rk.astype(np.int64)]  # [N_G, 5]
            s1_col = st_ord[:, 0]

            for sub_name, smask in [("ALL_groups", np.ones(n_g, dtype=bool)), ("G1_dual_groups", g_lbl == 1)]:
                w_sub = w[smask]
                w_tot = float(np.sum(w_sub))
                for k_idx in range(5):
                    sk = st_ord[smask, k_idx]
                    s1m = s1_col[smask]
                    majm = maj_per_group[smask]
                    minm = min_per_group[smask]
                    same_r1 = ((s1m != 0) & (sk == s1m)).astype(np.float64)
                    opp_r1 = ((s1m != 0) & (sk != 0) & (sk != s1m)).astype(np.float64)
                    unc = (sk == 0).astype(np.float64)
                    is_maj = ((majm != 0) & (sk == majm)).astype(np.float64)
                    is_min = ((minm != 0) & (sk == minm)).astype(np.float64)

                    rank_profile_rows.append(
                        {
                            "mode": mode,
                            "rank_metric": m_name,
                            "subset": sub_name,
                            "rank": k_idx + 1,
                            "W_subset": round(w_tot, 6),
                            "p_same_as_r1": round(float(np.sum(w_sub * same_r1) / w_tot), 6),
                            "p_opp_of_r1": round(float(np.sum(w_sub * opp_r1) / w_tot), 6),
                            "p_unclassified": round(float(np.sum(w_sub * unc) / w_tot), 6),
                            "p_prot_majority_state": round(float(np.sum(w_sub * is_maj) / w_tot), 6),
                            "p_prot_minority_state": round(float(np.sum(w_sub * is_min) / w_tot), 6),
                            "mean_pLDDT": round(float(np.sum(w_sub * pld_ord[smask, k_idx]) / w_tot), 4),
                            "mean_pTM": round(float(np.sum(w_sub * ptm_ord[smask, k_idx]) / w_tot), 5),
                            "mean_PAE": round(float(np.sum(w_sub * pae_ord[smask, k_idx]) / w_tot), 4),
                            "mean_D_to_r1": round(float(np.sum(w_sub * d_from_r1[smask, k_idx]) / w_tot), 5),
                        }
                    )

        # 2. Per-protein state-dependent confidence bias (label-invariant & alignment-aware)
        mode_prot_dicts: list[dict[str, Any]] = []
        s_r1_plddt = state[rows_all, d["rank_order"][:, 0]]
        n1_grp = np.sum(state == 1, axis=1)
        n2_grp = np.sum(state == 2, axis=1)
        opp_grp = np.where(s_r1_plddt == 1, n2_grp, np.where(s_r1_plddt == 2, n1_grp, 0))
        yrand4_grp = opp_grp.astype(np.float64) / 4.0

        for pi in range(107):
            sl = slice(int(offs[pi]), int(offs[pi + 1]))
            ng_p = int(offs[pi + 1] - offs[pi])
            st_p = state[sl].ravel()
            pld_p = plddt64[sl].ravel()
            ptm_p = ptm64[sl].ravel()
            neg_pae_p = (-pae64[sl]).ravel()

            m1 = st_p == 1
            m2 = st_p == 2
            n1 = int(np.sum(m1))
            n2 = int(np.sum(m2))
            n0 = int(np.sum(st_p == 0))
            n_cls = n1 + n2
            maj_id = int(prot_maj_state[pi])
            min_id = int(prot_min_state[pi])
            n_maj = n1 if maj_id == 1 else n2
            n_min = n2 if maj_id == 1 else n1
            min_frac = (float(n_min) / float(n_cls)) if n_cls > 0 else float("nan")

            g_c = int(np.sum(g_lbl[sl]))
            y12_c = int(np.sum(y12[sl]))
            y15_c = int(np.sum(y15[sl]))
            yfar_c = int(np.sum(yfar[sl]))
            yr4_s = float(np.sum(yrand4_grp[sl]))
            cond12 = (y12_c / float(g_c)) if g_c > 0 else float("nan")
            cond15 = (y15_c / float(g_c)) if g_c > 0 else float("nan")
            condfar = (yfar_c / float(g_c)) if g_c > 0 else float("nan")
            condr4 = (yr4_s / float(g_c)) if g_c > 0 else float("nan")

            rec: dict[str, Any] = {
                "mode": mode,
                "uniprot_id": str(uids[pi]),
                "component_id": int(comp_ids[pi]),
                "tau_p": round(float(tau_arr[pi]), 5),
                "tau_stratum": classify_tau_stratum(float(tau_arr[pi])),
                "dep_status1": str(dep1[pi]),
                "dep_status2": str(dep2[pi]),
                "dep_stratum_3way": classify_dep_3way(str(dep1[pi]), str(dep2[pi])),
                "dep_stratum_4way": classify_dep_4way(str(dep1[pi]), str(dep2[pi])),
                "n_groups": ng_p,
                "n_models": int(len(st_p)),
                "n_s1": n1,
                "n_s2": n2,
                "n_unclass": n0,
                "majority_state": maj_id,
                "n_maj": n_maj,
                "n_min": n_min,
                "minority_frac": round(min_frac, 6) if np.isfinite(min_frac) else float("nan"),
                "has_ge1_each_state": int(n1 >= 1 and n2 >= 1),
                "has_ge5_each_state": int(n1 >= 5 and n2 >= 5),
                "G_cnt": g_c,
                "G_rate": round(g_c / float(ng_p), 6),
                "Y12_cnt": y12_c,
                "Y15_cnt": y15_c,
                "Yfar_cnt": yfar_c,
                "cond_12": round(cond12, 6) if np.isfinite(cond12) else float("nan"),
                "cond_15": round(cond15, 6) if np.isfinite(cond15) else float("nan"),
                "cond_far": round(condfar, 6) if np.isfinite(condfar) else float("nan"),
                "cond_r1_rand4": round(condr4, 6) if np.isfinite(condr4) else float("nan"),
                "cond_15_minus_12": round(cond15 - cond12, 6) if (np.isfinite(cond15) and np.isfinite(cond12)) else float("nan"),
                "cond_far_minus_15": round(condfar - cond15, 6) if (np.isfinite(condfar) and np.isfinite(cond15)) else float("nan"),
            }

            for m_key, vals in [("plddt", pld_p), ("ptm", ptm_p), ("neg_pae", neg_pae_p)]:
                if n1 >= 1 and n2 >= 1:
                    v_maj = vals[m1] if maj_id == 1 else vals[m2]
                    v_min = vals[m2] if maj_id == 1 else vals[m1]
                    mean_maj = float(np.mean(v_maj))
                    mean_min = float(np.mean(v_min))
                    delta_maj_min = mean_maj - mean_min
                    abs_delta = abs(delta_maj_min)
                    y_bin = np.concatenate([np.ones(len(v_maj), dtype=np.int32), np.zeros(len(v_min), dtype=np.int32)])
                    sc_bin = np.concatenate([v_maj, v_min])
                    auc_maj = float(roc_auc_score(y_bin, sc_bin))
                    auc_uns = max(auc_maj, 1.0 - auc_maj)
                    rec[f"abs_delta_{m_key}"] = round(abs_delta, 6)
                    rec[f"state_auc_unsigned_{m_key}"] = round(auc_uns, 6)
                    rec[f"delta_maj_minus_min_{m_key}"] = round(delta_maj_min, 6)
                    rec[f"auc_maj_gt_min_{m_key}"] = round(auc_maj, 6)
                    rec[f"conf_aligned_maj_{m_key}"] = int(delta_maj_min > 0.0)
                else:
                    rec[f"abs_delta_{m_key}"] = float("nan")
                    rec[f"state_auc_unsigned_{m_key}"] = float("nan")
                    rec[f"delta_maj_minus_min_{m_key}"] = float("nan")
                    rec[f"auc_maj_gt_min_{m_key}"] = float("nan")
                    rec[f"conf_aligned_maj_{m_key}"] = -1

            rec["bias_regime_plddt"] = classify_bias_regime(rec["auc_maj_gt_min_plddt"])

            # Within-group paired state confidence shift across G=1 groups (controls for identical MSA input)
            st_g2d = state[sl]
            pld_g2d = plddt64[sl]
            g_idx_p = np.where(g_lbl[sl] == 1)[0]
            if len(g_idx_p) >= 1:
                wg_dmaj = []
                wg_abs = []
                wg_grpmaj_wins = []
                for gi in g_idx_p:
                    s_row = st_g2d[gi]
                    p_row = pld_g2d[gi]
                    v1 = p_row[s_row == 1]
                    v2 = p_row[s_row == 2]
                    m1_g = float(np.mean(v1))
                    m2_g = float(np.mean(v2))
                    dm = (m1_g - m2_g) if maj_id == 1 else (m2_g - m1_g)
                    wg_dmaj.append(dm)
                    wg_abs.append(abs(m1_g - m2_g))
                    if len(v1) != len(v2):
                        d_grp = (m1_g - m2_g) if len(v1) > len(v2) else (m2_g - m1_g)
                        wg_grpmaj_wins.append(1.0 if d_grp > 0 else (0.5 if d_grp == 0 else 0.0))
                rec["wg_mean_diff_protmaj_minus_min_plddt"] = round(float(np.mean(wg_dmaj)), 6)
                rec["wg_abs_mean_diff_plddt"] = round(abs(float(np.mean(wg_dmaj))), 6)
                rec["wg_mean_abs_diff_plddt"] = round(float(np.mean(wg_abs)), 6)
                rec["wg_frac_grpmaj_gt_grpmin_plddt"] = (
                    round(float(np.mean(wg_grpmaj_wins)), 6) if wg_grpmaj_wins else float("nan")
                )
            else:
                rec["wg_mean_diff_protmaj_minus_min_plddt"] = float("nan")
                rec["wg_abs_mean_diff_plddt"] = float("nan")
                rec["wg_mean_abs_diff_plddt"] = float("nan")
                rec["wg_frac_grpmaj_gt_grpmin_plddt"] = float("nan")

            mode_prot_dicts.append(rec)
            prot_bias_rows.append(rec)

        # Spearman correlations (component-level bootstrap CI) on two eligibility filters
        for filt_name, mask_fn in [
            ("G_ge_5_and_each_ge_5", lambda r: r["G_cnt"] >= 5 and r["has_ge5_each_state"] == 1),
            ("G_ge_1_and_each_ge_1", lambda r: r["G_cnt"] >= 1 and r["has_ge1_each_state"] == 1),
        ]:
            sub = [r for r in mode_prot_dicts if mask_fn(r)]
            c_sub = np.array([r["component_id"] for r in sub], dtype=np.int64)
            for x_col in (
                "abs_delta_plddt",
                "state_auc_unsigned_plddt",
                "delta_maj_minus_min_plddt",
                "auc_maj_gt_min_plddt",
                "auc_maj_gt_min_ptm",
                "auc_maj_gt_min_neg_pae",
                "wg_abs_mean_diff_plddt",
                "wg_mean_abs_diff_plddt",
                "wg_mean_diff_protmaj_minus_min_plddt",
                "wg_frac_grpmaj_gt_grpmin_plddt",
                "minority_frac",
            ):
                x_v = np.array([r[x_col] for r in sub], dtype=np.float64)
                for y_col in ("cond_12", "cond_15", "cond_15_minus_12", "cond_far_minus_15"):
                    y_v = np.array([r[y_col] for r in sub], dtype=np.float64)
                    sp = component_bootstrap_spearman(x_v, y_v, c_sub, n_boot=n_boot, seed=boot_seed)
                    corr_rows.append(
                        {
                            "mode": mode,
                            "filter": filt_name,
                            "predictor": x_col,
                            "outcome": y_col,
                            "n_proteins": sp["n_proteins"],
                            "n_components": sp["n_components"],
                            "spearman_rho": round(sp["spearman_rho"], 4) if np.isfinite(sp["spearman_rho"]) else float("nan"),
                            "spearman_p": f"{sp['spearman_p']:.3e}" if np.isfinite(sp["spearman_p"]) else "NA",
                            "ci95_lo": round(sp["ci95_lo"], 4) if np.isfinite(sp["ci95_lo"]) else float("nan"),
                            "ci95_hi": round(sp["ci95_hi"], 4) if np.isfinite(sp["ci95_hi"]) else float("nan"),
                        }
                    )

        # Mechanistic regime summary (proteins with G_cnt >= 1)
        pos_prots = [r for r in mode_prot_dicts if r["G_cnt"] >= 1]
        for reg_name in (
            "aligned_high_sep_ge0.70",
            "aligned_mod_0.55_0.70",
            "near_neutral_0.45_0.55",
            "anti_aligned_le0.45",
        ):
            rsub = [r for r in pos_prots if r["bias_regime_plddt"] == reg_name]
            if not rsub:
                continue
            wg_r = sum(r["G_rate"] for r in rsub)
            w12_r = sum(r["Y12_cnt"] / r["n_groups"] for r in rsub)
            w15_r = sum(r["Y15_cnt"] / r["n_groups"] for r in rsub)
            wfar_r = sum(r["Yfar_cnt"] / r["n_groups"] for r in rsub)
            wr4_r = sum((r["cond_r1_rand4"] * r["G_rate"]) for r in rsub)
            top_ex = sorted(rsub, key=lambda x: x["G_cnt"], reverse=True)[:4]
            ex_str = ";".join(f"{e['uniprot_id']}(G={e['G_cnt']},12={e['cond_12']:.2f},15={e['cond_15']:.2f},auc={e['auc_maj_gt_min_plddt']:.2f})" for e in top_ex)
            regime_rows.append(
                {
                    "mode": mode,
                    "regime": reg_name,
                    "n_proteins": len(rsub),
                    "W_G": round(wg_r, 4),
                    "W_G_share_of_mode": round(wg_r / sum(r["G_rate"] for r in pos_prots), 4),
                    "weighted_cond_12": round(w12_r / wg_r, 4) if wg_r > 0 else float("nan"),
                    "weighted_cond_15": round(w15_r / wg_r, 4) if wg_r > 0 else float("nan"),
                    "weighted_cond_far": round(wfar_r / wg_r, 4) if wg_r > 0 else float("nan"),
                    "weighted_cond_r1_rand4": round(wr4_r / wg_r, 4) if wg_r > 0 else float("nan"),
                    "macro_cond_12": round(float(np.mean([r["cond_12"] for r in rsub])), 4),
                    "macro_cond_15": round(float(np.mean([r["cond_15"] for r in rsub])), 4),
                    "frac_prots_12_ge_15": round(float(np.mean([r["cond_12"] >= r["cond_15"] for r in rsub])), 4),
                    "median_abs_delta_plddt": round(float(np.median([r["abs_delta_plddt"] for r in rsub])), 3),
                    "median_minority_frac": round(float(np.median([r["minority_frac"] for r in rsub])), 4),
                    "top_examples": ex_str,
                }
            )

        # 3. Hit concentration (Gini & Top-k protein share)
        for m_label, vec in [
            ("G_pool", np.array([r["G_rate"] for r in mode_prot_dicts])),
            ("Y_12", np.array([r["Y12_cnt"] / r["n_groups"] for r in mode_prot_dicts])),
            ("Y_15", np.array([r["Y15_cnt"] / r["n_groups"] for r in mode_prot_dicts])),
            ("Y_far", np.array([r["Yfar_cnt"] / r["n_groups"] for r in mode_prot_dicts])),
        ]:
            s_desc = np.sort(vec)[::-1]
            tot = float(np.sum(s_desc))
            conc_rows.append(
                {
                    "mode": mode,
                    "metric": m_label,
                    "n_pos_proteins": int(np.sum(vec > 0)),
                    "W_total": round(tot, 4),
                    "gini_all_107": round(gini_coefficient(vec), 4),
                    "gini_pos_only": round(gini_coefficient(vec[vec > 0]), 4),
                    "top5_share": round(float(np.sum(s_desc[:5]) / tot), 4) if tot > 0 else float("nan"),
                    "top10_share": round(float(np.sum(s_desc[:10]) / tot), 4) if tot > 0 else float("nan"),
                    "top20_share": round(float(np.sum(s_desc[:20]) / tot), 4) if tot > 0 else float("nan"),
                }
            )

        # 4. Stratifications by tau_p and deposition_status (3-way and 4-way)
        for scheme_name, col_key, order_vals in [
            ("tau_stratum", "tau_stratum", ("large_tau_eq_0.80", "moderate_0.80_to_0.90", "local_tau_gt_0.90")),
            ("dep_status_3way", "dep_stratum_3way", ("both_before_af2", "after_af2_pre_af3", "any_after_af3")),
            ("dep_status_4way", "dep_stratum_4way", ("both_before_af2", "after_af2_pre_af3", "one_after_af3", "both_after_af3")),
        ]:
            # Kruskal-Wallis exploratory test across strata on per-protein G_rate and cond_12
            kw_g_groups = [np.array([r["G_rate"] for r in mode_prot_dicts if r[col_key] == sv]) for sv in order_vals]
            kw_g_p = float(stats.kruskal(*[g for g in kw_g_groups if len(g) > 0]).pvalue)
            kw_12_groups = [np.array([r["cond_12"] for r in mode_prot_dicts if r[col_key] == sv and np.isfinite(r["cond_12"])]) for sv in order_vals]
            kw_12_valid = [g for g in kw_12_groups if len(g) > 0]
            kw_12_p = float(stats.kruskal(*kw_12_valid).pvalue) if len(kw_12_valid) >= 2 else float("nan")

            for sv in order_vals:
                ssub = [r for r in mode_prot_dicts if r[col_key] == sv]
                c_ids_s = np.array([r["component_id"] for r in ssub], dtype=np.int64)
                _, cn_s = aggregate_protein_to_component(np.ones(len(ssub)), c_ids_s, agg="sum")
                _, cg_s = aggregate_protein_to_component(np.array([r["G_rate"] for r in ssub]), c_ids_s, agg="sum")
                _, c12_s = aggregate_protein_to_component(np.array([r["Y12_cnt"] / r["n_groups"] for r in ssub]), c_ids_s, agg="sum")
                _, c15_s = aggregate_protein_to_component(np.array([r["Y15_cnt"] / r["n_groups"] for r in ssub]), c_ids_s, agg="sum")
                _, cfar_s = aggregate_protein_to_component(np.array([r["Yfar_cnt"] / r["n_groups"] for r in ssub]), c_ids_s, agg="sum")
                _, cr4_s = aggregate_protein_to_component(
                    np.array([(r["cond_r1_rand4"] * r["G_rate"]) if np.isfinite(r["cond_r1_rand4"]) else 0.0 for r in ssub]),
                    c_ids_s,
                    agg="sum",
                )

                bg = unstratified_component_bootstrap_ratio(cg_s, cn_s, n_boot=n_boot, seed=boot_seed)
                b12 = unstratified_component_bootstrap_ratio(c12_s, cg_s, n_boot=n_boot, seed=boot_seed)
                b15 = unstratified_component_bootstrap_ratio(c15_s, cg_s, n_boot=n_boot, seed=boot_seed)
                bfar = unstratified_component_bootstrap_ratio(cfar_s, cg_s, n_boot=n_boot, seed=boot_seed)
                br4 = unstratified_component_bootstrap_ratio(cr4_s, cg_s, n_boot=n_boot, seed=boot_seed)

                both_st = [r for r in ssub if r["has_ge1_each_state"] == 1]
                strat_rows.append(
                    {
                        "mode": mode,
                        "scheme": scheme_name,
                        "stratum": sv,
                        "n_proteins": len(ssub),
                        "n_components": int(len(cn_s)),
                        "n_pos_G_proteins": int(sum(1 for r in ssub if r["G_cnt"] > 0)),
                        "frac_pos_G_proteins": round(sum(1 for r in ssub if r["G_cnt"] > 0) / float(len(ssub)), 4),
                        "pool_G_rate": round(bg["point_est"], 6),
                        "pool_G_ci95_lo": round(bg["ci95_lo"], 6),
                        "pool_G_ci95_hi": round(bg["ci95_hi"], 6),
                        "cond_12": round(b12["point_est"], 6) if np.isfinite(b12["point_est"]) else float("nan"),
                        "cond_12_ci95_lo": round(b12["ci95_lo"], 6) if np.isfinite(b12["ci95_lo"]) else float("nan"),
                        "cond_12_ci95_hi": round(b12["ci95_hi"], 6) if np.isfinite(b12["ci95_hi"]) else float("nan"),
                        "cond_15": round(b15["point_est"], 6) if np.isfinite(b15["point_est"]) else float("nan"),
                        "cond_far": round(bfar["point_est"], 6) if np.isfinite(bfar["point_est"]) else float("nan"),
                        "cond_r1_rand4": round(br4["point_est"], 6) if np.isfinite(br4["point_est"]) else float("nan"),
                        "n_prots_both_states": len(both_st),
                        "median_abs_delta_plddt": round(float(np.median([r["abs_delta_plddt"] for r in both_st])), 3) if both_st else float("nan"),
                        "median_state_auc_unsigned": round(float(np.median([r["state_auc_unsigned_plddt"] for r in both_st])), 4) if both_st else float("nan"),
                        "median_auc_maj_gt_min": round(float(np.median([r["auc_maj_gt_min_plddt"] for r in both_st])), 4) if both_st else float("nan"),
                        "frac_aligned_maj_plddt": round(float(np.mean([r["conf_aligned_maj_plddt"] == 1 for r in both_st])), 4) if both_st else float("nan"),
                        "kruskal_G_rate_p": f"{kw_g_p:.3e}",
                        "kruskal_cond12_p": f"{kw_12_p:.3e}" if np.isfinite(kw_12_p) else "NA",
                    }
                )

    write_csv(TBL_V3_DIR / "v3_02_rank_profile_r1_to_r5.csv", rank_profile_rows)
    write_csv(TBL_V3_DIR / "v3_02_protein_state_confidence_bias.csv", prot_bias_rows)
    write_csv(TBL_V3_DIR / "v3_02_state_bias_correlations.csv", corr_rows)
    write_csv(TBL_V3_DIR / "v3_02_protein_regime_summary.csv", regime_rows)
    write_csv(TBL_V3_DIR / "v3_02_heterogeneity_concentration.csv", conc_rows)
    write_csv(TBL_V3_DIR / "v3_02_stratified_tau_and_deposition.csv", strat_rows)

    return {
        "rank_profile": rank_profile_rows,
        "correlations": corr_rows,
        "regimes": regime_rows,
        "concentration": conc_rows,
        "stratified": strat_rows,
    }


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)
    res = run_mechanisms_and_heterogeneity()
    elapsed = time.time() - t0
    print(f"[v3_02] Completed in {elapsed:.2f}s | Peak RSS {current_peak_rss_mb():.1f} MB")

    print("\n--- Rank Profile in G=1 Dual-State Groups (pLDDT ranking, vanilla & afsample2) ---")
    for r in res["rank_profile"]:
        if r["rank_metric"] == "pLDDT" and r["subset"] == "G1_dual_groups" and r["mode"] in ("vanilla", "afsample2"):
            print(
                f"  {r['mode']:10s} r{r['rank']}: same_r1={100*r['p_same_as_r1']:5.1f}%, "
                f"opp_r1={100*r['p_opp_of_r1']:5.1f}%, unc={100*r['p_unclassified']:4.1f}% | "
                f"maj={100*r['p_prot_majority_state']:5.1f}%, min={100*r['p_prot_minority_state']:5.1f}% | "
                f"pLDDT={r['mean_pLDDT']:.2f}, D={r['mean_D_to_r1']:.3f}"
            )

    print("\n--- Mechanistic Regimes (G>=1 proteins, vanilla & afsample2) ---")
    for r in res["regimes"]:
        if r["mode"] in ("vanilla", "afsample2"):
            print(
                f"  {r['mode']:10s} | {r['regime']:24s} | n={r['n_proteins']:2d} (W_G={r['W_G']:5.2f}) | "
                f"1+2={100*r['weighted_cond_12']:5.1f}% 1+5={100*r['weighted_cond_15']:5.1f}% "
                f"far={100*r['weighted_cond_far']:5.1f}% | 12>=15: {100*r['frac_prots_12_ge_15']:4.1f}%"
            )

    print("\n--- Key State-Bias Spearman Correlations (G>=5 & >=5/state, vanilla & afsample2) ---")
    for r in res["correlations"]:
        if r["filter"] == "G_ge_5_and_each_ge_5" and r["mode"] in ("vanilla", "afsample2") and r["predictor"] in ("abs_delta_plddt", "state_auc_unsigned_plddt", "auc_maj_gt_min_plddt") and r["outcome"] in ("cond_12", "cond_15_minus_12"):
            print(
                f"  {r['mode']:10s} | {r['predictor']:24s} vs {r['outcome']:16s} | "
                f"n={r['n_proteins']:2d} | rho={r['spearman_rho']:+.3f} [{r['ci95_lo']:+.3f},{r['ci95_hi']:+.3f}] p={r['spearman_p']}"
            )

    print("\n--- Deposition Status 3-Way Stratification (vanilla & afsample2) ---")
    for r in res["stratified"]:
        if r["scheme"] == "dep_status_3way" and r["mode"] in ("vanilla", "afsample2"):
            print(
                f"  {r['mode']:10s} | {r['stratum']:18s} (n={r['n_proteins']:2d}, pos={r['n_pos_G_proteins']:2d}) | "
                f"G={100*r['pool_G_rate']:5.2f}% | 1+2={100*r['cond_12']:5.1f}% 1+5={100*r['cond_15']:5.1f}% | "
                f"med_AUC_maj={r['median_auc_maj_gt_min']:.3f}"
            )


if __name__ == "__main__":
    main()
