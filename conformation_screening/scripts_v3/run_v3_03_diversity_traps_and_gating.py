#!/usr/bin/env python3
"""V3 Script 03 (P0-3 + P1-1, Act 3):
Structural diversity traps, continuous quality auditing, and zero-training nonlinear quality gating:
1. Extreme high-D false-diversity tail audit + continuous MolProbity audit (median, IQR, P90/P95,
   Cliff's delta, Mann-Whitney U, replacing dead binary MP>3 claims).
2. Zero-training nonlinear quality-gating rule families (framed positively as gating-strength
   sensitivity & D=0 multiplicative zero-trap elimination):
   - Power-gated family: S_p = D * Q^p, p in {0, 1, 2, 3, 4, 5}.
   - Hard multiplicative threshold: D * I(Q >= q0), q0 in {0.5, 0.6, 0.7, 0.8}.
   - Zero-trap-free two-tier threshold gate: I(Q >= q0)*(1 + D) + I(Q < q0)*Q.
   - Zero-trap-free additive-floor power gate: (D + 0.01) * Q^4 (isolating the D=0 zero-trap).
3. Direct comparison vs frozen supervised OOF comparators (LR_DQ, LR_pair, LR_all5, HGBDT_all5,
   DeepSets_ens3) under BOTH exact 10,000-round global & within-fold budgets AND fixed unstratified
   constant-fraction component bootstrap (normalized to precision Hits/K_boot & 107-protein scale).
4. Explicit D=0 rigid-folded zero-trap diagnosis at K=20, 50, 80 and gating-strength sensitivity
   of 1+far vs 1+5 across p=0..5 and TierGate(0.70).
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.runtime import configure_runtime_limits, current_peak_rss_mb
from src.sampling_and_eval import evaluate_within_folds_ragged, exact_random_budget_curve_ragged
from v3_stats import (
    CACHE_DIR,
    MODES_ALL,
    TBL_V3_DIR,
    cliffs_delta_and_mwu,
    evaluate_methods_const_fraction_bootstrap,
    summarize_boot_array,
    write_csv,
)


def build_gating_scores(d_vec: np.ndarray, q_vec: np.ndarray) -> dict[str, np.ndarray]:
    """Construct complete zero-training gating rule family from (D, Q)."""
    d = np.asarray(d_vec, dtype=np.float64)
    q = np.asarray(q_vec, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for p in (0, 1, 2, 3, 4, 5):
        out[f"DQ_p{p}"] = d * (q ** p)
    for q0 in (0.50, 0.60, 0.70, 0.80):
        tag = f"q{q0:.2f}"
        ge = (q >= q0).astype(np.float64)
        out[f"HardMult_{tag}"] = d * ge
        out[f"TierGate_{tag}"] = np.where(q >= q0, 1.0 + d, q)
    # Pure isolation of D=0 multiplicative zero-trap vs DQ_p4
    out["FloorPower_p4_eps0.01"] = (d + 0.01) * (q ** 4)
    out["FloorPower_p4_eps0.02"] = (d + 0.02) * (q ** 4)
    return out


def run_diversity_and_gating(n_boot: int = 2000, boot_seed: int = 27182) -> dict[str, Any]:
    tail_quality_rows: list[dict[str, Any]] = []
    gating_summary_rows: list[dict[str, Any]] = []
    gating_contrast_rows: list[dict[str, Any]] = []
    zero_trap_rows: list[dict[str, Any]] = []
    r5_vs_far_gating_rows: list[dict[str, Any]] = []

    k_refs = (20, 50, 80)

    for mode in MODES_ALL:
        d = np.load(CACHE_DIR / f"mode_{mode}_float64.npz", allow_pickle=False)
        oof = np.load(CACHE_DIR / f"oof_scores_{mode}_float64.npz", allow_pickle=False)
        sched = np.load(CACHE_DIR / f"schedule_{mode}_int32.npz", allow_pickle=False)["schedule_global"]

        offs = d["protein_offsets"]
        w = d["group_weight"]
        plddt64 = d["plddt64"]
        ptm64 = d["ptm64"]
        pae64 = d["pae64"]
        mp64 = d["molprobity64"]
        d_clip64 = d["d_clip64"]
        rk = d["rank_order"]
        r1 = rk[:, 0]
        r5 = rk[:, 4]
        far_idx = d["far_idx_clip"]
        comp_ids = d["component_id_per_prot"]
        fold_ids = d["fold_primary_per_prot"]
        state = d["state_d000"]
        g_lbl = d["G_d000"]
        y_far = d["Y_far_clip_d000"]
        y_r5 = d["Y_r5_d000"]

        n_g = len(g_lbl)
        rows_all = np.arange(n_g)

        d_far = d_clip64[rows_all, r1, far_idx]
        q_far = np.minimum(ptm64[rows_all, r1], ptm64[rows_all, far_idx])
        ptm_far = ptm64[rows_all, far_idx]
        pld_far = plddt64[rows_all, far_idx]
        pae_far = pae64[rows_all, far_idx]
        mp_far = mp64[rows_all, far_idx]
        unc_far = (state[rows_all, far_idx] == 0).astype(np.uint8)

        d_r5 = d_clip64[rows_all, r1, r5]
        q_r5 = np.minimum(ptm64[rows_all, r1], ptm64[rows_all, r5])
        ptm_r5 = ptm64[rows_all, r5]
        mp_r5 = mp64[rows_all, r5]
        mp_r1 = mp64[rows_all, r1]

        # ----- 1. High-D false-diversity tail & continuous MolProbity quality audit (P1-1) -----
        cross_p90 = float(np.quantile(d_far, 0.90))
        mask_cross_top10 = d_far >= cross_p90
        mask_within_top10 = np.zeros(n_g, dtype=bool)
        for pi in range(107):
            sl = slice(int(offs[pi]), int(offs[pi + 1]))
            dp = d_far[sl]
            thr_p = float(np.quantile(dp, 0.90))
            mask_within_top10[sl] = dp >= thr_p

        def summarize_subset_quality(
            comparison: str,
            grp_a_name: str,
            mask_a: np.ndarray,
            grp_b_name: str,
            mask_b: np.ndarray,
            mp_a: np.ndarray,
            mp_b: np.ndarray,
            ptm_a: np.ndarray,
            ptm_b: np.ndarray,
            pae_a: np.ndarray,
            pae_b: np.ndarray,
            g_a: np.ndarray | None = None,
            pld_a: np.ndarray | None = None,
            unc_a: np.ndarray | None = None,
        ) -> None:
            cd_mp = cliffs_delta_and_mwu(mp_a, mp_b)
            cd_ptm = cliffs_delta_and_mwu(ptm_a, ptm_b)
            cd_pae = cliffs_delta_and_mwu(pae_a, pae_b)
            mp_a_fin = mp_a[np.isfinite(mp_a)]
            mp_b_fin = mp_b[np.isfinite(mp_b)]
            tail_quality_rows.append(
                {
                    "mode": mode,
                    "comparison": comparison,
                    "group_a": grp_a_name,
                    "group_b": grp_b_name,
                    "n_a": int(len(mp_a)),
                    "n_b": int(len(mp_b)),
                    "G0_rate_a": round(float(np.mean(g_a == 0)), 5) if g_a is not None else "NA",
                    "low_pTM05_rate_a": round(float(np.mean(ptm_a < 0.50)), 5),
                    "low_pLDDT70_rate_a": round(float(np.mean(pld_a < 70.0)), 5) if pld_a is not None else "NA",
                    "unclass_rate_a": round(float(np.mean(unc_a == 1)), 5) if unc_a is not None else "NA",
                    "pTM_median_a": round(float(np.median(ptm_a)), 4),
                    "pTM_median_b": round(float(np.median(ptm_b)), 4),
                    "pTM_cliffs_delta": round(cd_ptm["cliffs_delta"], 4),
                    "pTM_mwu_p": f"{cd_ptm['mwu_p']:.3e}",
                    "PAE_median_a": round(float(np.median(pae_a)), 4),
                    "PAE_median_b": round(float(np.median(pae_b)), 4),
                    "PAE_cliffs_delta": round(cd_pae["cliffs_delta"], 4),
                    "MP_median_a": round(float(np.median(mp_a_fin)), 4) if len(mp_a_fin) else float("nan"),
                    "MP_iqr_a": round(float(np.quantile(mp_a_fin, 0.75) - np.quantile(mp_a_fin, 0.25)), 4) if len(mp_a_fin) else float("nan"),
                    "MP_p90_a": round(float(np.quantile(mp_a_fin, 0.90)), 4) if len(mp_a_fin) else float("nan"),
                    "MP_p95_a": round(float(np.quantile(mp_a_fin, 0.95)), 4) if len(mp_a_fin) else float("nan"),
                    "MP_median_b": round(float(np.median(mp_b_fin)), 4) if len(mp_b_fin) else float("nan"),
                    "MP_cliffs_delta": round(cd_mp["cliffs_delta"], 4),
                    "MP_mwu_p": f"{cd_mp['mwu_p']:.3e}",
                    "MP_gt3_rate_a": round(float(np.mean(mp_a_fin > 3.0)), 6) if len(mp_a_fin) else float("nan"),
                    "MP_gt3_rate_b": round(float(np.mean(mp_b_fin > 3.0)), 6) if len(mp_b_fin) else float("nan"),
                }
            )

        summarize_subset_quality(
            "cross_protein_D_tail", "Top10pct_D_far", mask_cross_top10, "Bottom90pct_D_far", ~mask_cross_top10,
            mp_far[mask_cross_top10], mp_far[~mask_cross_top10],
            ptm_far[mask_cross_top10], ptm_far[~mask_cross_top10],
            pae_far[mask_cross_top10], pae_far[~mask_cross_top10],
            g_a=g_lbl[mask_cross_top10], pld_a=pld_far[mask_cross_top10], unc_a=unc_far[mask_cross_top10],
        )
        summarize_subset_quality(
            "within_protein_D_tail", "WithinTop10pct_D_far", mask_within_top10, "WithinBottom90pct_D_far", ~mask_within_top10,
            mp_far[mask_within_top10], mp_far[~mask_within_top10],
            ptm_far[mask_within_top10], ptm_far[~mask_within_top10],
            pae_far[mask_within_top10], pae_far[~mask_within_top10],
            g_a=g_lbl[mask_within_top10], pld_a=pld_far[mask_within_top10], unc_a=unc_far[mask_within_top10],
        )
        summarize_subset_quality(
            "dual_vs_single_groups", "G1_dual", g_lbl == 1, "G0_non_dual", g_lbl == 0,
            mp_far[g_lbl == 1], mp_far[g_lbl == 0],
            ptm_far[g_lbl == 1], ptm_far[g_lbl == 0],
            pae_far[g_lbl == 1], pae_far[g_lbl == 0],
            g_a=g_lbl[g_lbl == 1], pld_a=pld_far[g_lbl == 1], unc_a=unc_far[g_lbl == 1],
        )
        summarize_subset_quality(
            "rank_r5_vs_r1_candidates", "r5_candidate", np.ones(n_g, dtype=bool), "r1_candidate", np.ones(n_g, dtype=bool),
            mp_r5, mp_r1,
            ptm_r5, ptm64[rows_all, r1],
            pae64[rows_all, r5], pae64[rows_all, r1],
            g_a=None, pld_a=plddt64[rows_all, r5], unc_a=(state[rows_all, r5] == 0).astype(np.uint8),
        )

        # ----- 2. Zero-training gating family + supervised comparators (fixed const-fraction bootstrap) -----
        far_rules = build_gating_scores(d_far, q_far)
        r5_rules = build_gating_scores(d_r5, q_r5)

        risk_far = ((g_lbl == 0) & (ptm_far < 0.50)).astype(np.float64)
        risk_r5 = ((g_lbl == 0) & (ptm_r5 < 0.50)).astype(np.float64)

        scores_by_m: dict[str, np.ndarray] = {}
        y_by_m: dict[str, np.ndarray] = {}
        rk_by_m: dict[str, np.ndarray] = {}
        family_tag: dict[str, str] = {}

        for rname, sc in far_rules.items():
            scores_by_m[rname] = sc
            y_by_m[rname] = y_far
            rk_by_m[rname] = risk_far
            family_tag[rname] = "zero_train_far"

        for rname in ("DQ_p0", "DQ_p1", "DQ_p2", "DQ_p3", "DQ_p4", "DQ_p5", "TierGate_q0.70", "FloorPower_p4_eps0.01"):
            kname = f"r5_{rname}"
            scores_by_m[kname] = r5_rules[rname]
            y_by_m[kname] = y_r5
            rk_by_m[kname] = risk_r5
            family_tag[kname] = "zero_train_r5"

        # Add frozen supervised OOF comparators on fixed 1+far target
        for sup_name in ("LR_DQ", "LR_pair", "LR_all5", "HGBDT_all5", "DeepSets_ens3"):
            scores_by_m[sup_name] = oof[sup_name]
            y_by_m[sup_name] = y_far
            rk_by_m[sup_name] = risk_far
            family_tag[sup_name] = "supervised_oof_far"

        ev = evaluate_methods_const_fraction_bootstrap(
            scores_by_m,
            y_by_m,
            rk_by_m,
            comp_ids,
            sched,
            k_refs=k_refs,
            n_boot=n_boot,
            boot_seed=boot_seed,
            n_rounds_point=10000,
            n_rounds_boot=1000,
        )
        assert ev["n_frozen_components"] == 0, f"Unexpected frozen components: {ev['n_frozen_components']}"

        rand_far_curve = exact_random_budget_curve_ragged(y_far, offs)
        rand_r5_curve = exact_random_budget_curve_ragged(y_r5, offs)

        # Also compute exact within-fold K=20 (k=4) point estimates for continuity check on key methods
        wf_k20_cache: dict[str, float] = {}
        for mname in scores_by_m:
            wf_res = evaluate_within_folds_ragged(
                scores_by_m[mname], y_by_m[mname], offs, fold_ids, sched, k_per_fold=4, chunk_rounds=1000
            )
            wf_k20_cache[mname] = float(wf_res["total_hits_k20"])

        for mname in scores_by_m:
            is_r5 = family_tag[mname] == "zero_train_r5"
            rand_c = rand_r5_curve if is_r5 else rand_far_curve
            full_ceiling = float(rand_c[-1])
            for ki, kref in enumerate(k_refs):
                h_pt = float(ev["point"][mname]["hits"][ki])
                p_pt = float(ev["point"][mname]["precision"][ki])
                rk_pt = float(ev["point"][mname]["risk"][ki])
                rkr_pt = float(ev["point"][mname]["risk_rate"][ki])

                sh = summarize_boot_array(h_pt, ev["boot"][mname]["norm107_hits"][:, ki])
                sp = summarize_boot_array(p_pt, ev["boot"][mname]["precision_hits"][:, ki])
                srk = summarize_boot_array(rk_pt, ev["boot"][mname]["norm107_risk"][:, ki])

                gating_summary_rows.append(
                    {
                        "mode": mode,
                        "family": family_tag[mname],
                        "method": mname,
                        "K_ref": kref,
                        "global_hits_point": round(h_pt, 4),
                        "within_fold_hits_k20": round(wf_k20_cache[mname], 4) if kref == 20 else "NA",
                        "random_hits_exact": round(float(rand_c[kref]), 4),
                        "full_K107_ceiling": round(full_ceiling, 4),
                        "precision_point": round(p_pt, 5),
                        "precision_ci95_lo": round(sp["ci95_lo"], 5),
                        "precision_ci95_hi": round(sp["ci95_hi"], 5),
                        "norm107_hits_boot_mean": round(sh["boot_mean"], 4),
                        "norm107_hits_ci95_lo": round(sh["ci95_lo"], 4),
                        "norm107_hits_ci95_hi": round(sh["ci95_hi"], 4),
                        "norm107_hits_shrinkage": round(sh["shrinkage_bias"], 4),
                        "risk_G0_low_pTM_point": round(rk_pt, 4),
                        "risk_rate_point": round(rkr_pt, 5),
                        "norm107_risk_ci95_lo": round(srk["ci95_lo"], 4),
                        "norm107_risk_ci95_hi": round(srk["ci95_hi"], 4),
                    }
                )

        # ----- 3. Key paired contrasts (Hits & Risk, normalized 107-scale + precision) -----
        contrast_pairs = [
            ("DQ_p4_vs_DQ_p1", "DQ_p4", "DQ_p1"),
            ("TierGate_q0.70_vs_DQ_p1", "TierGate_q0.70", "DQ_p1"),
            ("FloorPower_p4_eps0.01_vs_DQ_p4", "FloorPower_p4_eps0.01", "DQ_p4"),
            ("TierGate_q0.70_vs_DQ_p4", "TierGate_q0.70", "DQ_p4"),
            ("LR_all5_vs_DQ_p1", "LR_all5", "DQ_p1"),
            ("LR_all5_vs_DQ_p4", "LR_all5", "DQ_p4"),
            ("LR_all5_vs_TierGate_q0.70", "LR_all5", "TierGate_q0.70"),
            ("DeepSets_ens3_vs_DQ_p1", "DeepSets_ens3", "DQ_p1"),
            ("DeepSets_ens3_vs_DQ_p4", "DeepSets_ens3", "DQ_p4"),
            ("DeepSets_ens3_vs_TierGate_q0.70", "DeepSets_ens3", "TierGate_q0.70"),
            ("DeepSets_ens3_vs_FloorPower_p4", "DeepSets_ens3", "FloorPower_p4_eps0.01"),
            ("DeepSets_ens3_vs_LR_all5", "DeepSets_ens3", "LR_all5"),
        ]
        for cname, ma, mb in contrast_pairs:
            for ki, kref in enumerate(k_refs):
                dh_pt = float(ev["point"][ma]["hits"][ki] - ev["point"][mb]["hits"][ki])
                dh_b = ev["boot"][ma]["norm107_hits"][:, ki] - ev["boot"][mb]["norm107_hits"][:, ki]
                dp_pt = float(ev["point"][ma]["precision"][ki] - ev["point"][mb]["precision"][ki])
                dp_b = ev["boot"][ma]["precision_hits"][:, ki] - ev["boot"][mb]["precision_hits"][:, ki]
                dr_pt = float(ev["point"][ma]["risk"][ki] - ev["point"][mb]["risk"][ki])
                dr_b = ev["boot"][ma]["norm107_risk"][:, ki] - ev["boot"][mb]["norm107_risk"][:, ki]

                sh = summarize_boot_array(dh_pt, dh_b)
                sp = summarize_boot_array(dp_pt, dp_b)
                sr = summarize_boot_array(dr_pt, dr_b)

                gating_contrast_rows.append(
                    {
                        "mode": mode,
                        "contrast": cname,
                        "method_a": ma,
                        "method_b": mb,
                        "K_ref": kref,
                        "hits_diff_point": round(dh_pt, 4),
                        "hits_diff_boot_mean": round(sh["boot_mean"], 4),
                        "hits_diff_ci95_lo": round(sh["ci95_lo"], 4),
                        "hits_diff_ci95_hi": round(sh["ci95_hi"], 4),
                        "hits_prob_gt_0": round(sh["prob_gt_0"], 4),
                        "prec_diff_point": round(dp_pt, 5),
                        "prec_diff_ci95_lo": round(sp["ci95_lo"], 5),
                        "prec_diff_ci95_hi": round(sp["ci95_hi"], 5),
                        "risk_diff_point": round(dr_pt, 4),
                        "risk_diff_ci95_lo": round(sr["ci95_lo"], 4),
                        "risk_diff_ci95_hi": round(sr["ci95_hi"], 4),
                    }
                )

        # ----- 4. 1+far vs 1+5 across gating strengths (positive sensitivity curve) -----
        for rule_base in ("DQ_p0", "DQ_p1", "DQ_p2", "DQ_p3", "DQ_p4", "DQ_p5", "TierGate_q0.70", "FloorPower_p4_eps0.01"):
            ma = rule_base
            mb = f"r5_{rule_base}"
            for ki, kref in enumerate((20, 50)):
                ha = float(ev["point"][ma]["hits"][ki])
                hb = float(ev["point"][mb]["hits"][ki])
                dh_pt = ha - hb
                dh_b = ev["boot"][ma]["norm107_hits"][:, ki] - ev["boot"][mb]["norm107_hits"][:, ki]
                sh = summarize_boot_array(dh_pt, dh_b)
                r5_vs_far_gating_rows.append(
                    {
                        "mode": mode,
                        "gating_rule": rule_base,
                        "K_ref": kref,
                        "far_hits_point": round(ha, 4),
                        "r5_hits_point": round(hb, 4),
                        "far_minus_r5_point": round(dh_pt, 4),
                        "far_minus_r5_ci95_lo": round(sh["ci95_lo"], 4),
                        "far_minus_r5_ci95_hi": round(sh["ci95_hi"], 4),
                        "prob_far_gt_r5": round(sh["prob_gt_0"], 4),
                        "far_risk_point": round(float(ev["point"][ma]["risk"][ki]), 4),
                        "r5_risk_point": round(float(ev["point"][mb]["risk"][ki]), 4),
                    }
                )

        # ----- 5. Explicit D=0 multiplicative zero-trap audit -----
        is_d0 = d_far == 0.0
        is_d0_folded = is_d0 & (q_far >= 0.70)
        is_low_q_dpos = (d_far > 0.0) & (ptm_far < 0.50) & (g_lbl == 0)
        zero_trap_rows.append(
            {
                "mode": mode,
                "frac_groups_D_eq_0_weighted": round(float(np.sum(w[is_d0]) / 107.0), 5),
                "frac_groups_D0_and_Q_ge_070_weighted": round(float(np.sum(w[is_d0_folded]) / 107.0), 5),
                "frac_groups_Dgt0_G0_low_pTM05_weighted": round(float(np.sum(w[is_low_q_dpos]) / 107.0), 5),
                "K50_risk_DQ_p4": round(float(ev["point"]["DQ_p4"]["risk"][1]), 4),
                "K50_risk_FloorPower_p4_eps0.01": round(float(ev["point"]["FloorPower_p4_eps0.01"]["risk"][1]), 4),
                "K50_risk_TierGate_q0.70": round(float(ev["point"]["TierGate_q0.70"]["risk"][1]), 4),
                "K50_risk_LR_all5": round(float(ev["point"]["LR_all5"]["risk"][1]), 4),
                "K50_risk_DeepSets_ens3": round(float(ev["point"]["DeepSets_ens3"]["risk"][1]), 4),
                "K80_risk_DQ_p4": round(float(ev["point"]["DQ_p4"]["risk"][2]), 4),
                "K80_risk_FloorPower_p4_eps0.01": round(float(ev["point"]["FloorPower_p4_eps0.01"]["risk"][2]), 4),
                "K80_risk_TierGate_q0.70": round(float(ev["point"]["TierGate_q0.70"]["risk"][2]), 4),
                "K80_risk_LR_all5": round(float(ev["point"]["LR_all5"]["risk"][2]), 4),
                "K80_risk_DeepSets_ens3": round(float(ev["point"]["DeepSets_ens3"]["risk"][2]), 4),
                "K80_hits_DQ_p4": round(float(ev["point"]["DQ_p4"]["hits"][2]), 4),
                "K80_hits_FloorPower_p4_eps0.01": round(float(ev["point"]["FloorPower_p4_eps0.01"]["hits"][2]), 4),
                "K80_hits_TierGate_q0.70": round(float(ev["point"]["TierGate_q0.70"]["hits"][2]), 4),
                "K80_hits_LR_all5": round(float(ev["point"]["LR_all5"]["hits"][2]), 4),
                "K80_hits_DeepSets_ens3": round(float(ev["point"]["DeepSets_ens3"]["hits"][2]), 4),
            }
        )

    write_csv(TBL_V3_DIR / "v3_03_diversity_tail_and_continuous_quality.csv", tail_quality_rows)
    write_csv(TBL_V3_DIR / "v3_03_gating_family_summary.csv", gating_summary_rows)
    write_csv(TBL_V3_DIR / "v3_03_gating_contrasts_bootstrap.csv", gating_contrast_rows)
    write_csv(TBL_V3_DIR / "v3_03_zero_trap_diagnosis.csv", zero_trap_rows)
    write_csv(TBL_V3_DIR / "v3_03_far_vs_r5_gating_sensitivity.csv", r5_vs_far_gating_rows)

    return {
        "tail_quality": tail_quality_rows,
        "gating_summary": gating_summary_rows,
        "contrasts": gating_contrast_rows,
        "zero_trap": zero_trap_rows,
        "far_vs_r5": r5_vs_far_gating_rows,
    }


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)
    res = run_diversity_and_gating()
    elapsed = time.time() - t0
    print(f"[v3_03] Completed in {elapsed:.2f}s | Peak RSS {current_peak_rss_mb():.1f} MB")

    print("\n--- Global Hits@20 & Low-pTM Risk: Zero-Training Gating vs Supervised OOF ---")
    by_m = defaultdict(dict)
    for r in res["gating_summary"]:
        if r["K_ref"] == 20:
            by_m[r["mode"]][r["method"]] = r
    show_m = ["DQ_p0", "DQ_p1", "DQ_p2", "DQ_p4", "FloorPower_p4_eps0.01", "TierGate_q0.70", "LR_all5", "DeepSets_ens3"]
    for mode in MODES_ALL:
        parts = [f"{m}={by_m[mode][m]['global_hits_point']:.2f}(r={by_m[mode][m]['risk_G0_low_pTM_point']:.2f})" for m in show_m]
        print(f"  {mode:15s}: " + " | ".join(parts))

    print("\n--- D=0 Multiplicative Zero-Trap at K=80 (Low-pTM G=0 Risk Slots) ---")
    for r in res["zero_trap"]:
        print(
            f"  {r['mode']:15s}: D=0&Q>=0.7={100*r['frac_groups_D0_and_Q_ge_070_weighted']:4.1f}% | "
            f"K80 risk: DQ_p4={r['K80_risk_DQ_p4']:.2f} -> FloorP4={r['K80_risk_FloorPower_p4_eps0.01']:.2f}, "
            f"Tier0.70={r['K80_risk_TierGate_q0.70']:.2f} (LR={r['K80_risk_LR_all5']:.2f}, DS={r['K80_risk_DeepSets_ens3']:.2f})"
        )


if __name__ == "__main__":
    main()
