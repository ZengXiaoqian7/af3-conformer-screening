#!/usr/bin/env python3
"""V3 Script 01 (P0-1, Act 1):
- Exact 4-way decoupling of sampling failure vs ranking/selection failure across all 4 AF3 modes
  and 3 internal confidence ranking metrics (pLDDT, pTM, -PAE).
- Top-1..Top-5 cumulative dual-state coverage curves + fixed-r1 5-choose-2 ladder including
  exact r1+rand4 random baseline (highlighting 1+2 inverse-selection penalty) & r1+oracle4.
- Unstratified component-level paired bootstrap (zero m=1 freezing) + Wilcoxon / sign-flip tests.
- External AFsample3 (Zenodo 22669617, 334 non-overlapping targets / 333 PDB components):
  * Exact audit of `confidence` column definition & distribution (confirming 0-100 mean pLDDT).
  * 5-candidate group replication (1+2..1+5, r1+rand4, r1+oracle4, Top-1..5 cumulative).
  * 1,000-model full-pool Top-k coverage & loss curve (k = 1, 2, 5, 10, 20, 50, 100, 200, 1000).
"""
from __future__ import annotations

import csv
import io
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.components_and_distances import evaluate_pair_y
from src.runtime import DOWNLOADS_DIR, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import canonical_tie_priority
from v3_stats import (
    CACHE_DIR,
    MODES_ALL,
    TBL_V3_DIR,
    aggregate_protein_to_component,
    unstratified_component_bootstrap_paired_ratio_diff,
    unstratified_component_bootstrap_ratio,
    write_csv,
    write_json,
)

PDB4_EXACT_RE = re.compile(r"^[1-9][A-Za-z0-9]{3}$")
EXT_SEED_SAMPLE_RE = re.compile(r"seed-(\d+)_sample-(\d+)")


def rank_candidates_by_metric(metric64: np.ndarray, tie_priority: np.ndarray) -> np.ndarray:
    """Rank 5 candidates descending by (metric64, tie_priority). Returns int8 [N_G, 5]."""
    n_g = metric64.shape[0]
    out = np.empty((n_g, 5), dtype=np.int8)
    # Vectorized lexsort over axis=1 (5 elements): ascending then reverse
    # np.lexsort sorts by last key primary
    order = np.lexsort((tie_priority, metric64), axis=1)[:, ::-1]
    out[:] = order.astype(np.int8)
    return out


def compute_far_given_r1(
    r1: np.ndarray,
    d_clip64: np.ndarray,
    tie_priority: np.ndarray,
) -> np.ndarray:
    """Select candidate j != r1 maximizing (d_clip64[g, r1, j], tie_priority[g, j])."""
    n_g = len(r1)
    rows = np.arange(n_g)
    dists = d_clip64[rows, r1, :].copy()  # [N_G, 5]
    dists[rows, r1] = -np.inf
    order = np.lexsort((tie_priority, dists), axis=1)[:, ::-1]
    return order[:, 0].astype(np.int8)


def compute_max_div_indices(
    metric64: np.ndarray,
    d_clip64: np.ndarray,
    tie_priority: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unconstrained 5-choose-2 max-distance pair with canonical tie-breaking."""
    n_g = d_clip64.shape[0]
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    pair_d = np.stack([d_clip64[:, i, j] for i, j in pairs], axis=1)  # [N_G, 10]
    pair_tmax = np.stack([np.maximum(tie_priority[:, i], tie_priority[:, j]) for i, j in pairs], axis=1)
    pair_tmin = np.stack([np.minimum(tie_priority[:, i], tie_priority[:, j]) for i, j in pairs], axis=1)
    best_p = np.lexsort((pair_tmin, pair_tmax, pair_d), axis=1)[:, -1]
    pi = np.array([p[0] for p in pairs], dtype=np.int8)[best_p]
    pj = np.array([p[1] for p in pairs], dtype=np.int8)[best_p]
    rows = np.arange(n_g)
    mi = metric64[rows, pi]
    mj = metric64[rows, pj]
    ti = tie_priority[rows, pi]
    tj = tie_priority[rows, pj]
    swap = (mj > mi) | ((mj == mi) & (tj > ti))
    c1 = np.where(swap, pj, pi).astype(np.int8)
    c2 = np.where(swap, pi, pj).astype(np.int8)
    return c1, c2


def per_protein_means(vec: np.ndarray, offs: np.ndarray) -> np.ndarray:
    n_p = len(offs) - 1
    v = np.asarray(vec, dtype=np.float64)
    return np.array([float(np.mean(v[offs[p] : offs[p + 1]])) for p in range(n_p)], dtype=np.float64)


def run_primary_act1(n_boot: int = 10000, boot_seed: int = 27182) -> dict[str, Any]:
    """Run 4-way decoupling, multi-metric cumulative coverage & 5-choose-2 ladder on 107 proteins."""
    decoupling_rows: list[dict[str, Any]] = []
    ladder_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    collapse_rows: list[dict[str, Any]] = []
    agreement_rows: list[dict[str, Any]] = []

    for mode in MODES_ALL:
        d = np.load(CACHE_DIR / f"mode_{mode}_float64.npz", allow_pickle=False)
        offs = d["protein_offsets"]
        w = d["group_weight"]
        plddt64 = d["plddt64"]
        ptm64 = d["ptm64"]
        pae64 = d["pae64"]
        d_clip64 = d["d_clip64"]
        tie_p = d["tie_priority"]
        comp_ids = d["component_id_per_prot"]
        state = d["state_d000"]
        g_lbl = d["G_d000"].astype(np.float64)
        n_g = len(g_lbl)
        rows_all = np.arange(n_g)

        # Component protein counts (denominator for protein-equal end-to-end rates)
        _, comp_n_prot = aggregate_protein_to_component(np.ones(107, dtype=np.float64), comp_ids, agg="sum")
        prot_g = per_protein_means(g_lbl, offs)
        _, comp_g = aggregate_protein_to_component(prot_g, comp_ids, agg="sum")

        # Sampling outcomes (metric-independent)
        has_s1 = np.any(state == 1, axis=1)
        has_s2 = np.any(state == 2, axis=1)
        neither_state = (~has_s1 & ~has_s2).astype(np.float64)
        single_state_only = (has_s1 ^ has_s2).astype(np.float64)
        dual_pool = (has_s1 & has_s2).astype(np.float64)
        if not np.array_equal(dual_pool.astype(np.uint8), d["G_d000"]):
            raise AssertionError(f"dual_pool mismatch vs cached G_d000 in {mode}")

        prot_neither = per_protein_means(neither_state, offs)
        prot_single = per_protein_means(single_state_only, offs)
        _, comp_neither = aggregate_protein_to_component(prot_neither, comp_ids, agg="sum")
        _, comp_single = aggregate_protein_to_component(prot_single, comp_ids, agg="sum")

        metric_specs = [
            ("pLDDT", plddt64),
            ("pTM", ptm64),
            ("neg_PAE", -pae64),
        ]

        # Store per-metric component arrays for cross-metric paired contrasts
        metric_r1: dict[str, np.ndarray] = {}
        metric_comp_y: dict[str, dict[str, np.ndarray]] = {}

        for m_name, m_arr in metric_specs:
            rk = rank_candidates_by_metric(m_arr, tie_p)
            if m_name == "pLDDT":
                if not np.array_equal(rk, d["rank_order"]):
                    raise AssertionError(f"Recomputed pLDDT rank_order mismatch in {mode}")
            r1 = rk[:, 0]
            metric_r1[m_name] = r1
            far_idx = compute_far_given_r1(r1, d_clip64, tie_p)
            if m_name == "pLDDT":
                if not np.array_equal(far_idx, d["far_idx_clip"]):
                    raise AssertionError(f"Recomputed pLDDT far_idx_clip mismatch in {mode}")

            # Ordered states along rank 1..5
            st_ord = np.take_along_axis(state, rk.astype(np.int64), axis=1)  # [N_G, 5]
            s_r1 = st_ord[:, 0]
            s_r2 = st_ord[:, 1]
            n1_all = np.sum(state == 1, axis=1)
            n2_all = np.sum(state == 2, axis=1)
            n_unclass = np.sum(state == 0, axis=1)

            # Cumulative Top-k dual coverage (k=1..5)
            cum_y: dict[int, np.ndarray] = {}
            for k in range(1, 6):
                sub = st_ord[:, :k]
                cum_y[k] = (np.any(sub == 1, axis=1) & np.any(sub == 2, axis=1)).astype(np.float64)

            # 4-way decoupling for k = 2, 3, 4, 5
            for k in (2, 3, 4, 5):
                dual_ret = cum_y[k]
                dual_lost = dual_pool - dual_ret
                if np.any(dual_lost < -1e-12):
                    raise AssertionError(f"dual_ret > dual_pool in {mode} {m_name} k={k}")
                # Exact 4-way partition sum check
                tot_check = neither_state + single_state_only + dual_lost + dual_ret
                if not np.allclose(tot_check, 1.0, atol=1e-12):
                    raise AssertionError(f"4-way partition sum != 1 in {mode} {m_name} k={k}")

                prot_lost = per_protein_means(dual_lost, offs)
                prot_ret = per_protein_means(dual_ret, offs)
                _, comp_lost = aggregate_protein_to_component(prot_lost, comp_ids, agg="sum")
                _, comp_ret = aggregate_protein_to_component(prot_ret, comp_ids, agg="sum")

                b_nei = unstratified_component_bootstrap_ratio(comp_neither, comp_n_prot, n_boot=n_boot, seed=boot_seed)
                b_sin = unstratified_component_bootstrap_ratio(comp_single, comp_n_prot, n_boot=n_boot, seed=boot_seed)
                b_samp_fail = unstratified_component_bootstrap_ratio(comp_neither + comp_single, comp_n_prot, n_boot=n_boot, seed=boot_seed)
                b_pool = unstratified_component_bootstrap_ratio(comp_g, comp_n_prot, n_boot=n_boot, seed=boot_seed)
                b_lost_e2e = unstratified_component_bootstrap_ratio(comp_lost, comp_n_prot, n_boot=n_boot, seed=boot_seed)
                b_ret_e2e = unstratified_component_bootstrap_ratio(comp_ret, comp_n_prot, n_boot=n_boot, seed=boot_seed)
                b_loss_cond = unstratified_component_bootstrap_ratio(comp_lost, comp_g, n_boot=n_boot, seed=boot_seed)
                b_ret_cond = unstratified_component_bootstrap_ratio(comp_ret, comp_g, n_boot=n_boot, seed=boot_seed)

                decoupling_rows.append(
                    {
                        "mode": mode,
                        "rank_metric": m_name,
                        "top_k": k,
                        "neither_state_rate": round(b_nei["point_est"], 6),
                        "single_state_only_rate": round(b_sin["point_est"], 6),
                        "sampling_failure_rate": round(b_samp_fail["point_est"], 6),
                        "sampling_failure_ci95_lo": round(b_samp_fail["ci95_lo"], 6),
                        "sampling_failure_ci95_hi": round(b_samp_fail["ci95_hi"], 6),
                        "pool_dual_rate": round(b_pool["point_est"], 6),
                        "pool_dual_ci95_lo": round(b_pool["ci95_lo"], 6),
                        "pool_dual_ci95_hi": round(b_pool["ci95_hi"], 6),
                        "dual_lost_e2e_rate": round(b_lost_e2e["point_est"], 6),
                        "dual_retained_e2e_rate": round(b_ret_e2e["point_est"], 6),
                        "ranking_loss_given_dual": round(b_loss_cond["point_est"], 6),
                        "ranking_loss_given_dual_ci95_lo": round(b_loss_cond["ci95_lo"], 6),
                        "ranking_loss_given_dual_ci95_hi": round(b_loss_cond["ci95_hi"], 6),
                        "cond_retention_given_dual": round(b_ret_cond["point_est"], 6),
                        "cond_retention_ci95_lo": round(b_ret_cond["ci95_lo"], 6),
                        "cond_retention_ci95_hi": round(b_ret_cond["ci95_hi"], 6),
                    }
                )

            # Fixed-r1 5-choose-2 strategies
            y_12 = evaluate_pair_y(state, r1, rk[:, 1]).astype(np.float64)
            y_13 = evaluate_pair_y(state, r1, rk[:, 2]).astype(np.float64)
            y_14 = evaluate_pair_y(state, r1, rk[:, 3]).astype(np.float64)
            y_15 = evaluate_pair_y(state, r1, rk[:, 4]).astype(np.float64)
            y_far = evaluate_pair_y(state, r1, far_idx).astype(np.float64)
            opp_cnt = np.where(s_r1 == 1, n2_all, np.where(s_r1 == 2, n1_all, 0))
            y_rand4 = opp_cnt.astype(np.float64) / 4.0
            y_oracle4 = (opp_cnt > 0).astype(np.float64)
            y_rand_5c2 = (n1_all * n2_all).astype(np.float64) / 10.0
            md_c1, md_c2 = compute_max_div_indices(m_arr, d_clip64, tie_p)
            y_max_div = evaluate_pair_y(state, md_c1, md_c2).astype(np.float64)

            if m_name == "pLDDT":
                assert np.array_equal(y_12.astype(np.uint8), d["Y_r2_d000"])
                assert np.array_equal(y_15.astype(np.uint8), d["Y_r5_d000"])
                assert np.array_equal(y_far.astype(np.uint8), d["Y_far_clip_d000"])

            strat_map = [
                ("cumulative", "Top-1", cum_y[1]),
                ("cumulative", "Top-2 (1+2)", cum_y[2]),
                ("cumulative", "Top-3 (1..3)", cum_y[3]),
                ("cumulative", "Top-4 (1..4)", cum_y[4]),
                ("cumulative", "Top-5 (all 5 = G)", cum_y[5]),
                ("fixed_r1_pair", "1+2", y_12),
                ("fixed_r1_pair", "1+3", y_13),
                ("fixed_r1_pair", "1+4", y_14),
                ("fixed_r1_pair", "1+5", y_15),
                ("fixed_r1_pair", "1+far", y_far),
                ("fixed_r1_bound", "r1+rand4", y_rand4),
                ("fixed_r1_bound", "r1+oracle4", y_oracle4),
                ("unconstrained_5c2", "rand_5c2", y_rand_5c2),
                ("unconstrained_5c2", "max_div", y_max_div),
            ]

            comp_y_store: dict[str, np.ndarray] = {}
            for s_grp, s_name, y_v in strat_map:
                prot_y = per_protein_means(y_v, offs)
                _, comp_y = aggregate_protein_to_component(prot_y, comp_ids, agg="sum")
                comp_y_store[s_name] = comp_y

                b_e2e = unstratified_component_bootstrap_ratio(comp_y, comp_n_prot, n_boot=n_boot, seed=boot_seed)
                b_cond = unstratified_component_bootstrap_ratio(comp_y, comp_g, n_boot=n_boot, seed=boot_seed)

                # Macro-average conditional retention over G>0 proteins
                pos_m = prot_g > 0
                macro_cond = float(np.mean(prot_y[pos_m] / prot_g[pos_m])) if np.any(pos_m) else float("nan")

                ladder_rows.append(
                    {
                        "mode": mode,
                        "rank_metric": m_name,
                        "strategy_group": s_grp,
                        "strategy": s_name,
                        "W_G": round(float(np.sum(prot_g)), 6),
                        "W_Y": round(float(np.sum(prot_y)), 6),
                        "e2e_coverage": round(b_e2e["point_est"], 6),
                        "e2e_ci95_lo": round(b_e2e["ci95_lo"], 6),
                        "e2e_ci95_hi": round(b_e2e["ci95_hi"], 6),
                        "cond_retention": round(b_cond["point_est"], 6),
                        "cond_ci95_lo": round(b_cond["ci95_lo"], 6),
                        "cond_ci95_hi": round(b_cond["ci95_hi"], 6),
                        "macro_cond_retention": round(macro_cond, 6),
                        "n_pos_G_proteins": int(np.sum(pos_m)),
                    }
                )
            metric_comp_y[m_name] = comp_y_store

            # Key paired contrasts within each metric (conditional & end-to-end)
            for c_name, sa, sb in [
                ("1+2_minus_r1+rand4", "1+2", "r1+rand4"),
                ("1+5_minus_1+2", "1+5", "1+2"),
                ("1+far_minus_1+2", "1+far", "1+2"),
                ("1+far_minus_1+5", "1+far", "1+5"),
                ("1+5_minus_r1+rand4", "1+5", "r1+rand4"),
            ]:
                rc = unstratified_component_bootstrap_paired_ratio_diff(
                    comp_y_store[sa], comp_g, comp_y_store[sb], comp_g, n_boot=n_boot, seed=boot_seed
                )
                re2e = unstratified_component_bootstrap_paired_ratio_diff(
                    comp_y_store[sa], comp_n_prot, comp_y_store[sb], comp_n_prot, n_boot=n_boot, seed=boot_seed
                )
                contrast_rows.append(
                    {
                        "mode": mode,
                        "rank_metric": m_name,
                        "contrast": c_name,
                        "cond_a": round(rc["point_a"], 6),
                        "cond_b": round(rc["point_b"], 6),
                        "cond_diff": round(rc["point_diff"], 6),
                        "cond_ci95_lo": round(rc["ci95_lo"], 6),
                        "cond_ci95_hi": round(rc["ci95_hi"], 6),
                        "cond_wilcoxon_p": f"{rc['wilcoxon_p']:.3e}",
                        "cond_signflip_p": f"{rc['signflip_p']:.4g}",
                        "e2e_diff": round(re2e["point_diff"], 6),
                        "e2e_ci95_lo": round(re2e["ci95_lo"], 6),
                        "e2e_ci95_hi": round(re2e["ci95_hi"], 6),
                        "e2e_signflip_p": f"{re2e['signflip_p']:.4g}",
                    }
                )

            # Same-state collapse decomposition of G=1 & Y_12=0
            loss_12 = (g_lbl == 1) & (y_12 == 0)
            both_same = loss_12 & (s_r1 != 0) & (s_r1 == s_r2)
            r1_unc = loss_12 & (s_r1 == 0)
            r1_cls_r2_unc = loss_12 & (s_r1 != 0) & (s_r2 == 0)
            assert int(np.sum(both_same) + np.sum(r1_unc) + np.sum(r1_cls_r2_unc)) == int(np.sum(loss_12))
            w_tot_loss = float(np.sum(w[loss_12]))
            w_same = float(np.sum(w[both_same]))
            w_r1u = float(np.sum(w[r1_unc]))
            w_r2u = float(np.sum(w[r1_cls_r2_unc]))
            collapse_rows.append(
                {
                    "mode": mode,
                    "rank_metric": m_name,
                    "raw_loss_groups": int(np.sum(loss_12)),
                    "W_total_loss": round(w_tot_loss, 6),
                    "W_both_same_state": round(w_same, 6),
                    "same_state_share": round(w_same / w_tot_loss, 6) if w_tot_loss > 0 else float("nan"),
                    "r1_unclassified_share": round(w_r1u / w_tot_loss, 6) if w_tot_loss > 0 else float("nan"),
                    "r1_cls_r2_unclassified_share": round(w_r2u / w_tot_loss, 6) if w_tot_loss > 0 else float("nan"),
                }
            )

        # Cross-metric paired contrasts (pTM vs pLDDT, neg_PAE vs pLDDT) on 1+2, 1+5, 1+far
        for s_name in ("1+2", "1+5", "1+far", "Top-3 (1..3)"):
            for m_other in ("pTM", "neg_PAE"):
                rc = unstratified_component_bootstrap_paired_ratio_diff(
                    metric_comp_y[m_other][s_name], comp_g, metric_comp_y["pLDDT"][s_name], comp_g,
                    n_boot=n_boot, seed=boot_seed,
                )
                re2e = unstratified_component_bootstrap_paired_ratio_diff(
                    metric_comp_y[m_other][s_name], comp_n_prot, metric_comp_y["pLDDT"][s_name], comp_n_prot,
                    n_boot=n_boot, seed=boot_seed,
                )
                contrast_rows.append(
                    {
                        "mode": mode,
                        "rank_metric": f"{m_other}_vs_pLDDT",
                        "contrast": s_name,
                        "cond_a": round(rc["point_a"], 6),
                        "cond_b": round(rc["point_b"], 6),
                        "cond_diff": round(rc["point_diff"], 6),
                        "cond_ci95_lo": round(rc["ci95_lo"], 6),
                        "cond_ci95_hi": round(rc["ci95_hi"], 6),
                        "cond_wilcoxon_p": f"{rc['wilcoxon_p']:.3e}",
                        "cond_signflip_p": f"{rc['signflip_p']:.4g}",
                        "e2e_diff": round(re2e["point_diff"], 6),
                        "e2e_ci95_lo": round(re2e["ci95_lo"], 6),
                        "e2e_ci95_hi": round(re2e["ci95_hi"], 6),
                        "e2e_signflip_p": f"{re2e['signflip_p']:.4g}",
                    }
                )

        # Pairwise r1 agreement across confidence metrics
        for ma, mb in [("pLDDT", "pTM"), ("pLDDT", "neg_PAE"), ("pTM", "neg_PAE")]:
            eq_all = (metric_r1[ma] == metric_r1[mb]).astype(np.float64)
            eq_g1 = eq_all[g_lbl == 1]
            same_st_g1 = (state[rows_all, metric_r1[ma]] == state[rows_all, metric_r1[mb]]).astype(np.float64)
            agreement_rows.append(
                {
                    "mode": mode,
                    "metric_a": ma,
                    "metric_b": mb,
                    "r1_exact_match_all_weighted": round(float(np.sum(w * eq_all) / 107.0), 6),
                    "r1_exact_match_G1_weighted": round(float(np.sum(w[g_lbl == 1] * eq_g1) / np.sum(w[g_lbl == 1])), 6),
                    "r1_same_state_G1_weighted": round(float(np.sum(w[g_lbl == 1] * same_st_g1[g_lbl == 1]) / np.sum(w[g_lbl == 1])), 6),
                }
            )

    write_csv(TBL_V3_DIR / "v3_01_failure_decoupling_4way.csv", decoupling_rows)
    write_csv(TBL_V3_DIR / "v3_01_cumulative_coverage_and_ladder.csv", ladder_rows)
    write_csv(TBL_V3_DIR / "v3_01_ranking_contrasts_bootstrap.csv", contrast_rows)
    write_csv(TBL_V3_DIR / "v3_01_top2_collapse_by_metric.csv", collapse_rows)
    write_csv(TBL_V3_DIR / "v3_01_metric_r1_agreement.csv", agreement_rows)

    return {
        "decoupling": decoupling_rows,
        "ladder": ladder_rows,
        "contrasts": contrast_rows,
        "collapse": collapse_rows,
        "agreement": agreement_rows,
    }


def extract_strict_pdb4_from_ext(dset: str, protein: str, s0: str, s1: str) -> set[str]:
    out: set[str] = set()
    if dset == "tp16":
        return out
    for field in (protein, s0, s1):
        clean = re.sub(r"\.pdb$", "", field or "", flags=re.I)
        for tok in re.split(r"[^A-Za-z0-9]+", clean):
            if PDB4_EXACT_RE.match(tok):
                out.add(tok.upper())
    return out


def run_external_afsample3(
    tie_seed: int = 20261213,
    boot_seed: int = 27182,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """External AFsample3 audit: confidence definition + 5-candidate replication + 1000-model full-pool Top-k."""
    comp_csv = CS_ROOT / "configs" / "component_mapping_107_to_103.csv"
    our_uniprots: set[str] = set()
    our_pdbs_all219: set[str] = set()
    with comp_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            our_uniprots.add(r["uniprot_id"].upper())
            for tok in r["pdb_4char_set"].split(";"):
                if tok:
                    our_pdbs_all219.add(tok.upper())

    ext_zip = DOWNLOADS_DIR / "model_quality_data.zip"
    summary_targets: dict[tuple[str, str], dict] = {}
    with zipfile.ZipFile(ext_zip, "r") as zf:
        readme_text = zf.read("model_quality_data/README.txt").decode("utf-8", errors="replace")
        conf_doc_lines = [ln.strip() for ln in readme_text.splitlines() if "confidence" in ln.lower() or "plddt" in ln.lower()]

        with zf.open("model_quality_data/per_target_summary.csv") as f:
            for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
                key = (r["dset"], r["protein"])
                if key not in summary_targets:
                    pdbs = extract_strict_pdb4_from_ext(r["dset"], r["protein"], r["s0"], r["s1"])
                    ov = (r["protein"].upper() in our_uniprots) or bool(pdbs & our_pdbs_all219)
                    summary_targets[key] = {
                        "dset": r["dset"],
                        "protein": r["protein"],
                        "TMref": float(r["TMref"]),
                        "pdb4_set": pdbs,
                        "excluded": ov,
                    }

        kept_keys = sorted(k for k, v in summary_targets.items() if not v["excluded"])
        assert len(kept_keys) == 334

        # Connected components by shared 4-char PDB across kept external targets (334 -> 333 components)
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

        pdb_to_idx: dict[str, list[int]] = defaultdict(list)
        for idx, k in enumerate(kept_keys):
            for code in summary_targets[k]["pdb4_set"]:
                pdb_to_idx[code].append(idx)
        for idxs in pdb_to_idx.values():
            for j in idxs[1:]:
                union(idxs[0], j)
        ext_comp_map = {kept_keys[i]: find(i) for i in range(len(kept_keys))}

        fullpool_ks = (1, 2, 5, 10, 20, 50, 100, 200, 1000)
        conf_audit: dict[str, Any] = {
            "readme_confidence_excerpts": conf_doc_lines[:10],
            "documented_definition": "Per-model mean pLDDT (0-100 scale); AF3 official ranking_score is not included in Zenodo 22669617.",
            "cells": {},
        }

        cell_targets: dict[tuple[str, str], list[dict[str, Any]]] = {}

        for dset in ("cfold", "fold-switches", "tp16"):
            kept_prots = sorted(k[1] for k in kept_keys if k[0] == dset)
            kept_set = set(kept_prots)
            for ext_method in ("AF3vanilla", "AFsample3"):
                mem = f"model_quality_data/per_model/{dset}/{ext_method}.csv"
                all_groups: dict[tuple[str, str, int], list[tuple[int, float, int, int]]] = defaultdict(list)
                by_prot_all: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
                confs_kept: list[float] = []

                with zf.open(mem) as f:
                    for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
                        prot = r["protein"]
                        if prot not in kept_set:
                            continue
                        m = EXT_SEED_SAMPLE_RE.search(r["model_name"])
                        if not m:
                            raise AssertionError(f"Unparsed model_name: {r['model_name']}")
                        pref = r["model_name"][: m.start()]
                        sd = int(m.group(1))
                        sp = int(m.group(2))
                        thr = max(0.8, summary_targets[(dset, prot)]["TMref"])
                        t0_v = float(r["TM_s0"])
                        t1_v = float(r["TM_s1"])
                        conf = float(r["confidence"])
                        confs_kept.append(conf)
                        st = 1 if (t0_v > thr and t0_v > t1_v) else (2 if (t1_v > thr and t1_v > t0_v) else 0)
                        tp = canonical_tie_priority(tie_seed, f"EXT|{dset}|{ext_method}|{prot}|{pref}|seed-{sd}|sample-{sp}")
                        all_groups[(prot, pref, sd)].append((sp, conf, st, tp))
                        by_prot_all[prot].append((conf, st, tp))

                c_arr = np.array(confs_kept, dtype=np.float64)
                conf_audit["cells"][f"{dset}/{ext_method}"] = {
                    "n_models_kept": int(len(c_arr)),
                    "min": round(float(np.min(c_arr)), 4),
                    "q05": round(float(np.quantile(c_arr, 0.05)), 4),
                    "median": round(float(np.median(c_arr)), 4),
                    "q95": round(float(np.quantile(c_arr, 0.95)), 4),
                    "max": round(float(np.max(c_arr)), 4),
                    "frac_gt_1_confirming_0_100_scale": round(float(np.mean(c_arr > 1.0)), 6),
                }

                prot_groups: dict[str, list[list[tuple[int, float, int, int]]]] = defaultdict(list)
                for (prot, _, _), glist in all_groups.items():
                    if len(glist) != 5:
                        raise AssertionError(f"Non-5 group in {dset}/{ext_method} {prot}")
                    prot_groups[prot].append(glist)

                t_rows: list[dict[str, Any]] = []
                for prot in kept_prots:
                    # 1000-model full-pool Top-k dual coverage
                    items = sorted(by_prot_all[prot], key=lambda x: (x[0], x[2]), reverse=True)
                    sts_fp = [x[1] for x in items]
                    fp_hit: dict[int, int] = {}
                    seen1 = False
                    seen2 = False
                    k_ptr = 0
                    for idx_m, st_m in enumerate(sts_fp, start=1):
                        if st_m == 1:
                            seen1 = True
                        elif st_m == 2:
                            seen2 = True
                        while k_ptr < len(fullpool_ks) and idx_m == fullpool_ks[k_ptr]:
                            fp_hit[fullpool_ks[k_ptr]] = int(seen1 and seen2)
                            k_ptr += 1

                    # Single 5-candidate groups
                    g_list = prot_groups[prot]
                    ng = len(g_list)
                    g_sum = 0
                    y_rk = [0, 0, 0, 0]  # 1+2, 1+3, 1+4, 1+5
                    cum_k = [0, 0, 0, 0, 0]  # Top-1..Top-5
                    y_rand4 = 0.0
                    y_ora4 = 0
                    for gl in g_list:
                        gs = sorted(gl, key=lambda x: (x[1], x[3]), reverse=True)
                        sts = [x[2] for x in gs]
                        has_g = int(1 in sts and 2 in sts)
                        g_sum += has_g
                        for kk in range(1, 6):
                            sub = sts[:kk]
                            if 1 in sub and 2 in sub:
                                cum_k[kk - 1] += 1
                        s0 = sts[0]
                        for ki in range(1, 5):
                            sk = sts[ki]
                            if (s0 == 1 and sk == 2) or (s0 == 2 and sk == 1):
                                y_rk[ki - 1] += 1
                        opp = sum(1 for sk in sts[1:] if (s0 == 1 and sk == 2) or (s0 == 2 and sk == 1))
                        y_rand4 += opp / 4.0
                        if opp > 0:
                            y_ora4 += 1

                    t_rows.append(
                        {
                            "dset": dset,
                            "protein": prot,
                            "comp_id": ext_comp_map[(dset, prot)],
                            "n_groups": ng,
                            "G_rate": g_sum / float(ng),
                            "Y12_rate": y_rk[0] / float(ng),
                            "Y13_rate": y_rk[1] / float(ng),
                            "Y14_rate": y_rk[2] / float(ng),
                            "Y15_rate": y_rk[3] / float(ng),
                            "Yrand4_rate": y_rand4 / float(ng),
                            "Yora4_rate": y_ora4 / float(ng),
                            "cum_top2": cum_k[1] / float(ng),
                            "cum_top3": cum_k[2] / float(ng),
                            "cum_top4": cum_k[3] / float(ng),
                            "cum_top5": cum_k[4] / float(ng),
                            **{f"fp_top{kk}": fp_hit[kk] for kk in fullpool_ks},
                        }
                    )
                cell_targets[(dset, ext_method)] = t_rows

    # Aggregate 5-candidate & 1000-model full-pool curves with component bootstrap
    ext_5cand_rows: list[dict[str, Any]] = []
    ext_fullpool_rows: list[dict[str, Any]] = []

    def agg_ext(subset_name: str, ext_method: str, tlist: list[dict[str, Any]]) -> None:
        comp_ids = np.array([t["comp_id"] for t in tlist], dtype=np.int64)
        _, comp_n = aggregate_protein_to_component(np.ones(len(tlist)), comp_ids, agg="sum")
        _, comp_g = aggregate_protein_to_component(np.array([t["G_rate"] for t in tlist]), comp_ids, agg="sum")

        def _c(key: str) -> np.ndarray:
            _, v = aggregate_protein_to_component(np.array([t[key] for t in tlist], dtype=np.float64), comp_ids, agg="sum")
            return v

        c12, c13, c14, c15 = _c("Y12_rate"), _c("Y13_rate"), _c("Y14_rate"), _c("Y15_rate")
        cr4, co4 = _c("Yrand4_rate"), _c("Yora4_rate")
        ct3, ct4 = _c("cum_top3"), _c("cum_top4")

        b_g = unstratified_component_bootstrap_ratio(comp_g, comp_n, n_boot=n_boot, seed=boot_seed)
        b_12 = unstratified_component_bootstrap_ratio(c12, comp_g, n_boot=n_boot, seed=boot_seed)
        b_13 = unstratified_component_bootstrap_ratio(c13, comp_g, n_boot=n_boot, seed=boot_seed)
        b_14 = unstratified_component_bootstrap_ratio(c14, comp_g, n_boot=n_boot, seed=boot_seed)
        b_15 = unstratified_component_bootstrap_ratio(c15, comp_g, n_boot=n_boot, seed=boot_seed)
        b_r4 = unstratified_component_bootstrap_ratio(cr4, comp_g, n_boot=n_boot, seed=boot_seed)
        b_o4 = unstratified_component_bootstrap_ratio(co4, comp_g, n_boot=n_boot, seed=boot_seed)
        b_t3 = unstratified_component_bootstrap_ratio(ct3, comp_g, n_boot=n_boot, seed=boot_seed)
        b_t4 = unstratified_component_bootstrap_ratio(ct4, comp_g, n_boot=n_boot, seed=boot_seed)
        d_15_12 = unstratified_component_bootstrap_paired_ratio_diff(c15, comp_g, c12, comp_g, n_boot=n_boot, seed=boot_seed)
        d_12_r4 = unstratified_component_bootstrap_paired_ratio_diff(c12, comp_g, cr4, comp_g, n_boot=n_boot, seed=boot_seed)

        ext_5cand_rows.append(
            {
                "subset": subset_name,
                "method": ext_method,
                "n_targets": len(tlist),
                "n_pdb_components": int(len(comp_n)),
                "n_targets_with_G1": int(sum(1 for t in tlist if t["G_rate"] > 0)),
                "W_G": round(float(np.sum(comp_g)), 4),
                "pool_G_rate": round(b_g["point_est"], 6),
                "cond_12": round(b_12["point_est"], 6),
                "cond_12_ci95_lo": round(b_12["ci95_lo"], 6),
                "cond_12_ci95_hi": round(b_12["ci95_hi"], 6),
                "cond_13": round(b_13["point_est"], 6),
                "cond_14": round(b_14["point_est"], 6),
                "cond_15": round(b_15["point_est"], 6),
                "cond_15_ci95_lo": round(b_15["ci95_lo"], 6),
                "cond_15_ci95_hi": round(b_15["ci95_hi"], 6),
                "cond_r1_rand4": round(b_r4["point_est"], 6),
                "cond_r1_oracle4": round(b_o4["point_est"], 6),
                "cond_cum_top3": round(b_t3["point_est"], 6),
                "cond_cum_top4": round(b_t4["point_est"], 6),
                "diff_15_minus_12": round(d_15_12["point_diff"], 6),
                "diff_15_minus_12_ci95_lo": round(d_15_12["ci95_lo"], 6),
                "diff_15_minus_12_ci95_hi": round(d_15_12["ci95_hi"], 6),
                "diff_12_minus_rand4": round(d_12_r4["point_diff"], 6),
                "diff_12_minus_rand4_ci95_lo": round(d_12_r4["ci95_lo"], 6),
                "diff_12_minus_rand4_ci95_hi": round(d_12_r4["ci95_hi"], 6),
            }
        )

        # Full-pool 1,000-model Top-k curve
        comp_fp1000 = _c("fp_top1000")
        n_fp1000 = int(round(float(np.sum(comp_fp1000))))
        for kk in fullpool_ks:
            comp_fpk = _c(f"fp_top{kk}")
            b_e2e = unstratified_component_bootstrap_ratio(comp_fpk, comp_n, n_boot=n_boot, seed=boot_seed)
            b_ret = unstratified_component_bootstrap_ratio(comp_fpk, comp_fp1000, n_boot=n_boot, seed=boot_seed)
            b_loss = unstratified_component_bootstrap_ratio(comp_fp1000 - comp_fpk, comp_fp1000, n_boot=n_boot, seed=boot_seed)
            ext_fullpool_rows.append(
                {
                    "subset": subset_name,
                    "method": ext_method,
                    "top_k": kk,
                    "n_targets": len(tlist),
                    "n_pdb_components": int(len(comp_n)),
                    "fp1000_dual_targets": n_fp1000,
                    "topk_dual_targets": int(round(float(np.sum(comp_fpk)))),
                    "e2e_dual_rate": round(b_e2e["point_est"], 6),
                    "cond_retention_of_fp1000": round(b_ret["point_est"], 6),
                    "cond_ret_ci95_lo": round(b_ret["ci95_lo"], 6),
                    "cond_ret_ci95_hi": round(b_ret["ci95_hi"], 6),
                    "loss_rate_vs_fp1000": round(b_loss["point_est"], 6),
                    "loss_ci95_lo": round(b_loss["ci95_lo"], 6),
                    "loss_ci95_hi": round(b_loss["ci95_hi"], 6),
                }
            )

    for ext_method in ("AF3vanilla", "AFsample3"):
        pooled: list[dict[str, Any]] = []
        for dset in ("cfold", "fold-switches", "tp16"):
            tl = cell_targets[(dset, ext_method)]
            pooled.extend(tl)
            agg_ext(dset, ext_method, tl)
        agg_ext("pooled_334_333comp", ext_method, pooled)

    write_csv(TBL_V3_DIR / "v3_01_external_afsample3_5cand.csv", ext_5cand_rows)
    write_csv(TBL_V3_DIR / "v3_01_external_afsample3_fullpool_topk.csv", ext_fullpool_rows)
    write_json(TBL_V3_DIR / "v3_01_external_confidence_audit.json", conf_audit)

    return {
        "conf_audit": conf_audit,
        "ext_5cand": ext_5cand_rows,
        "ext_fullpool": ext_fullpool_rows,
    }


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)
    res_p = run_primary_act1()
    res_e = run_external_afsample3()
    elapsed = time.time() - t0
    print(f"[v3_01] Completed in {elapsed:.2f}s | Peak RSS {current_peak_rss_mb():.1f} MB")

    print("\n--- Multi-Metric 1+2 vs r1+rand4 vs 1+5 vs 1+far (Conditional Retention, %) ---")
    by_mk = defaultdict(dict)
    for r in res_p["ladder"]:
        by_mk[(r["mode"], r["rank_metric"])][r["strategy"]] = r
    for mode in MODES_ALL:
        for m in ("pLDDT", "pTM", "neg_PAE"):
            d = by_mk[(mode, m)]
            print(
                f"  {mode:15s} | {m:7s} | 1+2={100*d['1+2']['cond_retention']:5.2f}% "
                f"(rand4={100*d['r1+rand4']['cond_retention']:5.2f}%) | "
                f"1+5={100*d['1+5']['cond_retention']:5.2f}% | 1+far={100*d['1+far']['cond_retention']:5.2f}% | "
                f"Top3={100*d['Top-3 (1..3)']['cond_retention']:5.2f}% Top4={100*d['Top-4 (1..4)']['cond_retention']:5.2f}%"
            )

    print("\n--- External AFsample3 Pooled 334 Full-Pool Top-k Retention ---")
    for r in res_e["ext_fullpool"]:
        if r["subset"] == "pooled_334_333comp" and r["top_k"] in (1, 2, 5, 10, 20, 50, 1000):
            print(
                f"  {r['method']:10s} | Top-{r['top_k']:4d}: {r['topk_dual_targets']:3d}/{r['fp1000_dual_targets']:3d} "
                f"(ret={100*r['cond_retention_of_fp1000']:5.2f}%, loss={100*r['loss_rate_vs_fp1000']:5.2f}%)"
            )


if __name__ == "__main__":
    main()
