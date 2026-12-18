#!/usr/bin/env python3
"""V3 Script 04 (P0-4 + P1-2 + P1-3, Act 4):
ML boundary diagnostics, statistical bootstrap fix audit, multi-seed fold retraining variance,
exact Gotoh BLOSUM62 Smith-Waterman homology sensitivity (4 nested regimes), and delta sensitivity.

Key outputs:
1. v3_04_within_protein_auroc.csv: Within-protein macro AUROC for rules & supervised models
   + unstratified component bootstrap CI & paired Wilcoxon test vs raw D_far.
2. v3_04_ability_AB_permutation.csv: Exact within-protein score permutation decomposition
   (cross-protein prior share vs within-protein discrimination share) at global K=20 & K=50
   across both zero-training nonlinear gating rules and supervised models.
3. v3_04_ml_boundary_consolidated.csv: Consolidated audit of DeepSets early stopping epochs,
   pseudo-replication leakage inflation, and nested geometry distance-pair redundancy (0/1/4/10).
4. v3_04_multiseed_retrain_variance.csv: 10-seed component-isolated fold retraining variance
   for LR_pair & LR_all5 directly contrasted against fixed-OOF bootstrap SD.
5. v3_04_bootstrap_fix_audit.csv: Direct diagnostic comparing old m=1-frozen stratified bootstrap
   vs fixed unstratified constant-fraction component bootstrap (frozen protein counts & shrinkage).
6. v3_04_homology_sensitivity_sw.csv & v3_04_homology_clusters_audit.json: Exact Gotoh affine-gap
   BLOSUM62 Smith-Waterman clustering across 4 nested regimes (pdb_only, sw30_cov80, sw30_cov50,
   sw25_cov50), with retrained component-isolated LR_all5 and fixed unstratified bootstrap.
7. v3_04_delta_threshold_sensitivity.csv: delta in {0.00, 0.02, 0.05} under fixed component bootstrap.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from scipy import stats
from sklearn.metrics import roc_auc_score

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_v3_03_diversity_traps_and_gating import build_gating_scores
from src.homology_isolation import (
    build_balanced_unlabeled_component_folds,
    build_union_connected_components,
    compute_all_pairs_homology,
)
from src.models_tabular import fit_predict_lr_component_cv
from src.runtime import configure_runtime_limits, current_peak_rss_mb
from src.sampling_and_eval import (
    exact_random_budget_curve_ragged,
    generate_component_stratified_boot_draws,
    paired_component_bootstrap_k20,
)
from v3_stats import (
    CACHE_DIR,
    MODES_ALL,
    TBL_V3_DIR,
    _eval_global_fractional_topk_numba,
    aggregate_protein_to_component,
    evaluate_methods_const_fraction_bootstrap,
    summarize_boot_array,
    unstratified_component_bootstrap_paired_ratio_diff,
    unstratified_component_bootstrap_ratio,
    write_csv,
    write_json,
)


def compute_within_protein_auroc_with_paired_test(
    scores_by_method: dict[str, np.ndarray],
    ref_method: str,
    y_flat: np.ndarray,
    protein_offsets: np.ndarray,
    comp_id_per_prot: np.ndarray,
    min_pos: int = 1,
    min_neg: int = 1,
    n_boot: int = 5000,
    boot_seed: int = 27182,
) -> list[dict[str, Any]]:
    """Compute within-protein macro AUROC with unstratified component CI & paired Wilcoxon vs ref_method."""
    n_prot = len(protein_offsets) - 1
    elig_prots: list[int] = []
    for p in range(n_prot):
        sl = slice(int(protein_offsets[p]), int(protein_offsets[p + 1]))
        yp = y_flat[sl]
        if int(np.sum(yp == 1)) >= min_pos and int(np.sum(yp == 0)) >= min_neg:
            elig_prots.append(p)

    per_m_aucs: dict[str, np.ndarray] = {}
    for m_name, sc in scores_by_method.items():
        vals = []
        for p in elig_prots:
            sl = slice(int(protein_offsets[p]), int(protein_offsets[p + 1]))
            vals.append(float(roc_auc_score(y_flat[sl], sc[sl])))
        per_m_aucs[m_name] = np.array(vals, dtype=np.float64)

    c_elig = np.array([int(comp_id_per_prot[p]) for p in elig_prots], dtype=np.int64)
    _, c_cnt = aggregate_protein_to_component(np.ones(len(elig_prots)), c_elig, agg="sum")
    _, c_ref = aggregate_protein_to_component(per_m_aucs[ref_method], c_elig, agg="sum")

    out: list[dict[str, Any]] = []
    for m_name in scores_by_method:
        _, c_m = aggregate_protein_to_component(per_m_aucs[m_name], c_elig, agg="sum")
        bm = unstratified_component_bootstrap_ratio(c_m, c_cnt, n_boot=n_boot, seed=boot_seed)
        if m_name == ref_method:
            diff_pt, ci_lo, ci_hi, wilc_p = 0.0, 0.0, 0.0, 1.0
        else:
            bd = unstratified_component_bootstrap_paired_ratio_diff(
                c_m, c_cnt, c_ref, c_cnt, n_boot=n_boot, seed=boot_seed
            )
            diff_pt = bd["point_diff"]
            ci_lo = bd["ci95_lo"]
            ci_hi = bd["ci95_hi"]
            wilc_p = bd["wilcoxon_p"]

        out.append(
            {
                "method": m_name,
                "min_pos": min_pos,
                "n_eligible_proteins": len(elig_prots),
                "n_eligible_components": int(len(c_cnt)),
                "macro_auroc": round(bm["point_est"], 5),
                "ci95_lo": round(bm["ci95_lo"], 5),
                "ci95_hi": round(bm["ci95_hi"], 5),
                f"diff_vs_{ref_method}": round(diff_pt, 5),
                f"diff_vs_{ref_method}_ci95_lo": round(ci_lo, 5),
                f"diff_vs_{ref_method}_ci95_hi": round(ci_hi, 5),
                f"wilcoxon_p_vs_{ref_method}": f"{wilc_p:.3e}",
            }
        )
    return out


def run_global_within_protein_permutation(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    protein_offsets: np.ndarray,
    schedule_global: np.ndarray,
    k_refs: tuple[int, ...] = (20, 50),
    n_repeats: int = 200,
    n_rounds: int = 2000,
    perm_seed: int = 54321,
) -> dict[int, dict[str, float]]:
    """Exact within-protein score permutation decomposition at global K_refs (Ability A vs Ability B)."""
    sc = np.asarray(scores_flat, dtype=np.float64)
    y = np.asarray(y_flat, dtype=np.float64)
    n_prot = len(protein_offsets) - 1
    sched = schedule_global[:n_rounds].T  # [N_prot, R]
    rng_j = np.random.default_rng(int(perm_seed) + 77)
    jitter = rng_j.random((n_prot, n_rounds), dtype=np.float64)
    zeros_rk = np.zeros_like(y[sched])
    q_arr = np.array(k_refs, dtype=np.float64)

    orig_h, _ = _eval_global_fractional_topk_numba(sc[sched], y[sched], zeros_rk, jitter, q_arr)
    rand_c = exact_random_budget_curve_ragged(y, protein_offsets)

    rng = np.random.default_rng(int(perm_seed))
    perm_h = np.empty((n_repeats, len(k_refs)), dtype=np.float64)
    sc_perm = sc.copy()
    for rep in range(n_repeats):
        sc_perm[:] = sc
        for p in range(n_prot):
            s0, s1 = int(protein_offsets[p]), int(protein_offsets[p + 1])
            sc_perm[s0:s1] = rng.permutation(sc[s0:s1])
        ph, _ = _eval_global_fractional_topk_numba(sc_perm[sched], y[sched], zeros_rk, jitter, q_arr)
        perm_h[rep] = ph

    out: dict[int, dict[str, float]] = {}
    for ki, kref in enumerate(k_refs):
        oh = float(orig_h[ki])
        pm = float(np.mean(perm_h[:, ki]))
        ps = float(np.std(perm_h[:, ki], ddof=1))
        rh = float(rand_c[kref])
        tot_gain = oh - rh
        prior_gain = pm - rh
        within_gain = oh - pm
        pval = float((1 + np.sum(perm_h[:, ki] >= oh - 1e-12)) / (n_repeats + 1))
        out[kref] = {
            "orig_hits": oh,
            "random_hits": rh,
            "perm_hits_mean": pm,
            "perm_hits_sd": ps,
            "total_gain_over_random": tot_gain,
            "cross_protein_prior_gain": prior_gain,
            "within_protein_discrim_gain": within_gain,
            "prior_share_of_gain": (prior_gain / tot_gain) if abs(tot_gain) > 1e-9 else float("nan"),
            "within_share_of_gain": (within_gain / tot_gain) if abs(tot_gain) > 1e-9 else float("nan"),
            "perm_one_sided_p": pval,
        }
    return out


def fit_oof_lr_for_folds(
    x_feat: np.ndarray,
    y_flat: np.ndarray,
    w_flat: np.ndarray,
    p_idx: np.ndarray,
    comp_ids_per_prot: np.ndarray,
    fold_ids_per_prot: np.ndarray,
    seed: int = 2026,
) -> np.ndarray:
    """Fit component-isolated 5-fold OOF LogisticRegression (no leakage)."""
    oof_p = np.zeros(len(y_flat), dtype=np.float64)
    comp_per_row = comp_ids_per_prot[p_idx]
    fold_per_row = fold_ids_per_prot[p_idx]
    for f_id in sorted(int(x) for x in np.unique(fold_ids_per_prot)):
        te = fold_per_row == f_id
        tr = ~te
        res = fit_predict_lr_component_cv(
            x_train=x_feat[tr],
            y_train=y_flat[tr],
            w_train=w_flat[tr],
            comp_groups_train=comp_per_row[tr],
            pidx_train=p_idx[tr],
            x_test=x_feat[te],
            pidx_test=p_idx[te],
            comp_id_per_prot=comp_ids_per_prot,
            pidx_to_pdbs=None,
            c_grid=(0.05, 0.2, 1.0, 5.0),
            n_inner_splits=4,
            random_state=seed + f_id,
            enforce_isolation=True,
        )
        oof_p[te] = res["test_prob_raw"]
    return oof_p


def build_exact_sw_homology_regimes(
    uids: list[str],
    base_pdb_comp_ids: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build 4 nested homology component partitions via exact Gotoh BLOSUM62 Smith-Waterman."""
    hdir = CS_ROOT / "results" / "budget_screening" / "homology"
    u_raw = json.loads((hdir / "uniprot_sequences_107.json").read_text(encoding="utf-8"))
    r_raw = json.loads((hdir / "rcsb_reference_chains.json").read_text(encoding="utf-8"))

    # UniProt canonical sequences (all 107)
    u_seqs: dict[str, str] = {u: u_raw[u]["sequence"] for u in uids if u in u_raw and u_raw[u].get("sequence")}
    # RCSB matched reference chain sequences (where available, take longest matched chain per protein)
    # Check mapping from sequence_source_and_mapping_107.csv
    rcsb_seqs: dict[str, str] = {}
    rec_map = r_raw.get("records", {})
    for rec in rec_map.values():
        if rec.get("status") == "ok" and rec.get("matches_target_uniprot") and rec.get("sequence"):
            for u in rec.get("uniprot_ids", []):
                if u in u_seqs:
                    if u not in rcsb_seqs or len(rec["sequence"]) > len(rcsb_seqs[u]):
                        rcsb_seqs[u] = rec["sequence"]

    uid_to_idx = {u: i for i, u in enumerate(uids)}
    pairs_u = compute_all_pairs_homology(uids, u_seqs, gap_open=11, gap_extend=1, compute_nw_if_sw_id_ge=0.25)
    pairs_r = compute_all_pairs_homology(uids, rcsb_seqs, gap_open=11, gap_extend=1, compute_nw_if_sw_id_ge=0.25)

    def edges_for_threshold(id_thr: float, cov_thr: float) -> tuple[list[tuple[int, int]], list[dict[str, Any]]]:
        edge_set: set[tuple[int, int]] = set()
        hit_details: list[dict[str, Any]] = []
        for src_lbl, plist in [("uniprot", pairs_u), ("rcsb_chain", pairs_r)]:
            for p in plist:
                if p["sw_identity"] >= id_thr and p["min_cov"] >= cov_thr:
                    ia, ib = uid_to_idx[p["uid_a"]], uid_to_idx[p["uid_b"]]
                    e = (min(ia, ib), max(ia, ib))
                    edge_set.add(e)
                    hit_details.append(
                        {
                            "source": src_lbl,
                            "uid_a": p["uid_a"],
                            "uid_b": p["uid_b"],
                            "sw_identity": round(p["sw_identity"], 4),
                            "min_cov": round(p["min_cov"], 4),
                            "nw_identity": round(p["nw_identity"], 4) if np.isfinite(p["nw_identity"]) else None,
                        }
                    )
        return sorted(edge_set), hit_details

    regimes: dict[str, np.ndarray] = {}
    audit: dict[str, Any] = {
        "aligner_specification": (
            "Exact Gotoh affine-gap local Smith-Waterman (BLOSUM62, gap_open=11, gap_extend=1; "
            "NOT MMseqs2 heuristic) + global Needleman-Wunsch, implemented in src/homology_isolation.py."
        ),
        "n_uniprot_seqs": len(u_seqs),
        "n_rcsb_matched_seqs": len(rcsb_seqs),
        "regimes": {},
    }

    specs = [
        ("pdb_only", None, None, "Shared experimental PDB references only"),
        ("sw30_cov80", 0.30, 0.80, "Exact SW >=30% id & bidir cov >=80% union PDB"),
        ("sw30_cov50", 0.30, 0.50, "Shared-domain sensitivity: SW >=30% id & bidir cov >=50% union PDB"),
        ("sw25_cov50", 0.25, 0.50, "Twilight-zone superfamily sensitivity: SW >=25% id & bidir cov >=50% union PDB"),
    ]

    for rname, id_t, cov_t, desc in specs:
        if id_t is None:
            edges, hits = [], []
            c_ids, c_sz = build_union_connected_components(len(uids), base_pdb_comp_ids, [])
        else:
            edges, hits = edges_for_threshold(id_t, cov_t)
            c_ids, c_sz = build_union_connected_components(len(uids), base_pdb_comp_ids, edges)
        regimes[rname] = c_ids
        by_c: dict[int, list[str]] = defaultdict(list)
        for pi, cid in enumerate(c_ids):
            by_c[int(cid)].append(uids[pi])
        multi = sorted([sorted(v) for v in by_c.values() if len(v) > 1], key=lambda x: (-len(x), x[0]))
        audit["regimes"][rname] = {
            "description": desc,
            "n_components": int(len(by_c)),
            "n_multi_protein_components": len(multi),
            "max_component_size": int(np.max(c_sz)),
            "n_proteins_in_multi_components": int(sum(len(m) for m in multi)),
            "n_homology_edges": len(edges),
            "multi_protein_components": multi,
            "new_edges_sample": hits[:30],
        }

    return regimes, audit


def run_act4_and_robustness() -> dict[str, Any]:
    auroc_rows: list[dict[str, Any]] = []
    perm_rows: list[dict[str, Any]] = []
    consolidated_rows: list[dict[str, Any]] = []
    retrain_rows: list[dict[str, Any]] = []
    boot_audit_rows: list[dict[str, Any]] = []
    hom_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []

    # Load base metadata once for exact Gotoh SW homology partitioning
    d0 = np.load(CACHE_DIR / "mode_vanilla_float64.npz", allow_pickle=False)
    uids = [str(x) for x in d0["uniprot_ids"]]
    base_pdb_comp = d0["component_id_per_prot"]
    hom_regimes, hom_audit = build_exact_sw_homology_regimes(uids, base_pdb_comp)
    write_json(TBL_V3_DIR / "v3_04_homology_clusters_audit.json", hom_audit)

    # Read frozen auxiliary audits (DeepSets epochs, leakage inflation, nested geometry) for consolidation
    ds_ep_by_mode: dict[str, list[float]] = defaultdict(list)
    with (CS_ROOT / "results" / "tables" / "10_deepsets_4way_error_breakdown.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ds_ep_by_mode[r["mode"]].append(float(r["mean_best_epoch"]))

    leak_by_mode: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    with (CS_ROOT / "results" / "tables" / "10_three_way_split_leakage_contrast.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] in ("LR(X_all5) fixed C=0.5", "HGBDT_medium fixed"):
                leak_by_mode[r["mode"]][r["model"]][r["split_unit"]] = {
                    "ap": float(r["weighted_AP"]),
                    "auroc": float(r["weighted_AUROC"]),
                    "k21": float(r["global_hits_k21"]),
                }

    nested_by_mode: dict[str, dict[str, float]] = defaultdict(dict)
    with (CS_ROOT / "results" / "budget_screening" / "tables" / "nested_geometry_lr_summary.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["target_label"] == "Yf":
                nested_by_mode[r["mode"]][r["level_id"]] = float(r["hits_k20"])

    for mode in MODES_ALL:
        d = np.load(CACHE_DIR / f"mode_{mode}_float64.npz", allow_pickle=False)
        oof = np.load(CACHE_DIR / f"oof_scores_{mode}_float64.npz", allow_pickle=False)
        feat = np.load(CACHE_DIR / f"features_{mode}_float32.npz", allow_pickle=False)
        sched = np.load(CACHE_DIR / f"schedule_{mode}_int32.npz", allow_pickle=False)["schedule_global"]

        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        w = d["group_weight"]
        ptm64 = d["ptm64"]
        d_clip64 = d["d_clip64"]
        rk = d["rank_order"]
        r1 = rk[:, 0]
        far_idx = d["far_idx_clip"]
        comp_ids = d["component_id_per_prot"]
        fold_ids = d["fold_primary_per_prot"]
        g_lbl = d["G_d000"]
        y_far = d["Y_far_clip_d000"]
        y_r2 = d["Y_r2_d000"]
        y_r5 = d["Y_r5_d000"]
        n_g = len(g_lbl)
        rows_all = np.arange(n_g)

        d_far = d_clip64[rows_all, r1, far_idx]
        q_far = np.minimum(ptm64[rows_all, r1], ptm64[rows_all, far_idx])
        ptm_far = ptm64[rows_all, far_idx]
        risk_far = ((g_lbl == 0) & (ptm_far < 0.50)).astype(np.float64)
        rules = build_gating_scores(d_far, q_far)

        # ----- 1. Within-protein macro AUROC (raw D_far vs gating vs supervised) -----
        auroc_methods = {
            "D_far": d_far,
            "DQ_p1": rules["DQ_p1"],
            "DQ_p4": rules["DQ_p4"],
            "FloorPower_p4_eps0.01": rules["FloorPower_p4_eps0.01"],
            "TierGate_q0.70": rules["TierGate_q0.70"],
            "LR_DQ": oof["LR_DQ"],
            "LR_pair": oof["LR_pair"],
            "LR_all5": oof["LR_all5"],
            "HGBDT_all5": oof["HGBDT_all5"],
            "DeepSets_ens3": oof["DeepSets_ens3"],
        }
        for min_pos in (1, 5):
            ar = compute_within_protein_auroc_with_paired_test(
                auroc_methods, "D_far", y_far, offs, comp_ids, min_pos=min_pos, min_neg=min_pos, n_boot=5000
            )
            for row in ar:
                auroc_rows.append({"mode": mode, **row})

        # ----- 2. Within-protein permutation decomposition (Ability A vs B) -----
        perm_methods = ["D_far", "DQ_p1", "DQ_p4", "TierGate_q0.70", "LR_pair", "LR_all5", "HGBDT_all5", "DeepSets_ens3"]
        for mname in perm_methods:
            pr = run_global_within_protein_permutation(
                auroc_methods[mname], y_far, offs, sched, k_refs=(20, 50), n_repeats=200, n_rounds=2000, perm_seed=54321
            )
            for kref, vals in pr.items():
                perm_rows.append(
                    {
                        "mode": mode,
                        "method": mname,
                        "K_ref": kref,
                        **{k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else v) for k, v in vals.items()},
                    }
                )

        # ----- 3. Consolidated ML boundary summary -----
        eps = ds_ep_by_mode[mode]
        lr_lk = leak_by_mode[mode]["LR(X_all5) fixed C=0.5"]
        hg_lk = leak_by_mode[mode]["HGBDT_medium fixed"]
        consolidated_rows.append(
            {
                "mode": mode,
                "DeepSets_mean_best_epoch_3seeds": round(float(np.mean(eps)), 2),
                "DeepSets_min_best_epoch": round(float(np.min(eps)), 2),
                "DeepSets_epochs_by_seed": "/".join(f"{e:.1f}" for e in eps),
                "leak_LR_comp_iso_AP": round(lr_lk["3_component_isolated_5fold"]["ap"], 4),
                "leak_LR_random_row_AP": round(lr_lk["1_random_row_5fold"]["ap"], 4),
                "leak_LR_AP_inflation": round(lr_lk["1_random_row_5fold"]["ap"] - lr_lk["3_component_isolated_5fold"]["ap"], 4),
                "leak_LR_comp_iso_k21": round(lr_lk["3_component_isolated_5fold"]["k21"], 4),
                "leak_LR_random_row_k21": round(lr_lk["1_random_row_5fold"]["k21"], 4),
                "leak_HGBDTmed_comp_iso_AP": round(hg_lk["3_component_isolated_5fold"]["ap"], 4),
                "leak_HGBDTmed_random_row_AP": round(hg_lk["1_random_row_5fold"]["ap"], 4),
                "leak_HGBDTmed_AP_inflation": round(hg_lk["1_random_row_5fold"]["ap"] - hg_lk["3_component_isolated_5fold"]["ap"], 4),
                "leak_HGBDTmed_comp_iso_k21": round(hg_lk["3_component_isolated_5fold"]["k21"], 4),
                "leak_HGBDTmed_random_row_k21": round(hg_lk["1_random_row_5fold"]["k21"], 4),
                "nested_Yf_L0_0dist_wf_k20": round(nested_by_mode[mode].get("L0_conf_0dist", float("nan")), 4),
                "nested_Yf_L1_1dist_D5_wf_k20": round(nested_by_mode[mode].get("L1_conf_D5", float("nan")), 4),
                "nested_Yf_L2_4dist_anchor_wf_k20": round(nested_by_mode[mode].get("L2_conf_4anchor", float("nan")), 4),
                "nested_Yf_L3_10dist_all_wf_k20": round(nested_by_mode[mode].get("L3_conf_10all", float("nan")), 4),
                "nested_Yf_delta_L1_minus_L0_wf_k20": round(
                    nested_by_mode[mode].get("L1_conf_D5", float("nan"))
                    - nested_by_mode[mode].get("L0_conf_0dist", float("nan")),
                    4,
                ),
                "nested_Yf_delta_L3_minus_L1_wf_k20": round(
                    nested_by_mode[mode].get("L3_conf_10all", float("nan"))
                    - nested_by_mode[mode].get("L1_conf_D5", float("nan")),
                    4,
                ),
            }
        )

        # ----- 4. Multi-seed fold-retraining variance (10 seeds for LR_pair & LR_all5) -----
        x_pair = feat["X_pair"].astype(np.float64)
        x_all5 = feat["X_all5"].astype(np.float64)
        sched_pt = sched[:10000].T
        rng_j = np.random.default_rng(27182 + 111)
        jitter_pt = rng_j.random((107, 10000), dtype=np.float64)
        q_20_50 = np.array([20.0, 50.0], dtype=np.float64)
        h_dq4_pt, _ = _eval_global_fractional_topk_numba(
            rules["DQ_p4"][sched_pt], y_far[sched_pt].astype(np.float64), risk_far[sched_pt], jitter_pt, q_20_50
        )

        for feat_name, x_mat in [("LR_pair", x_pair), ("LR_all5", x_all5)]:
            k20_list: list[float] = []
            k50_list: list[float] = []
            diff_dq4_k20: list[float] = []
            for fseed in range(2026, 2036):
                f_ids = build_balanced_unlabeled_component_folds(comp_ids, n_folds=5, seed=fseed)
                oof_p = fit_oof_lr_for_folds(x_mat, y_far, w, p_idx, comp_ids, f_ids, seed=fseed)
                mh, _ = _eval_global_fractional_topk_numba(
                    oof_p[sched_pt], y_far[sched_pt].astype(np.float64), risk_far[sched_pt], jitter_pt, q_20_50
                )
                k20_list.append(float(mh[0]))
                k50_list.append(float(mh[1]))
                diff_dq4_k20.append(float(mh[0] - h_dq4_pt[0]))
            retrain_rows.append(
                {
                    "mode": mode,
                    "model": feat_name,
                    "n_fold_seeds": 10,
                    "seeds": "2026..2035",
                    "K20_mean": round(float(np.mean(k20_list)), 4),
                    "K20_retrain_sd": round(float(np.std(k20_list, ddof=1)), 4),
                    "K20_min": round(float(np.min(k20_list)), 4),
                    "K20_max": round(float(np.max(k20_list)), 4),
                    "K20_range": round(float(np.max(k20_list) - np.min(k20_list)), 4),
                    "K20_minus_DQp4_mean": round(float(np.mean(diff_dq4_k20)), 4),
                    "K20_minus_DQp4_min": round(float(np.min(diff_dq4_k20)), 4),
                    "K20_minus_DQp4_max": round(float(np.max(diff_dq4_k20)), 4),
                    "K50_mean": round(float(np.mean(k50_list)), 4),
                    "K50_retrain_sd": round(float(np.std(k50_list, ddof=1)), 4),
                    "K50_min": round(float(np.min(k50_list)), 4),
                    "K50_max": round(float(np.max(k50_list)), 4),
                }
            )

        # ----- 5. Bootstrap diagnostic audit: Old m=1-frozen stratified vs Fixed unstratified const-fraction -----
        if mode in ("vanilla", "afsample2"):
            for reg_lbl in ("pdb_only", "sw30_cov80"):
                c_reg = hom_regimes[reg_lbl]
                f_reg = fold_ids if reg_lbl == "pdb_only" else build_balanced_unlabeled_component_folds(c_reg, n_folds=5, seed=2026)
                old_draws = generate_component_stratified_boot_draws(f_reg, c_reg, n_boot=2000, boot_seed=27182)
                # Count proteins frozen across all 2000 draws in old bootstrap
                frozen_prots = 0
                for f_id, dr in old_draws.items():
                    # A protein is frozen iff its multiplicity per draw has variance 0
                    p_in_f = np.where(f_reg == f_id)[0]
                    for p in p_in_f:
                        cnts = np.sum(dr == p, axis=1)
                        if float(np.var(cnts)) == 0.0:
                            frozen_prots += 1

                # Evaluate old paired_component_bootstrap_k20 on DQ_p4, DQ_p1, LR_all5
                oof_for_reg = oof["LR_all5"] if reg_lbl == "pdb_only" else fit_oof_lr_for_folds(x_all5, y_far, w, p_idx, c_reg, f_reg, seed=2026)
                old_bt = paired_component_bootstrap_k20(
                    {"DQ_p1": rules["DQ_p1"], "DQ_p4": rules["DQ_p4"], "LR_all5": oof_for_reg},
                    {"DQ_p1": y_far, "DQ_p4": y_far, "LR_all5": y_far},
                    f_reg, c_reg, sched, n_boot=2000, boot_seed=27182, k_per_fold=4, n_rounds_boot=1000,
                )
                new_ev = evaluate_methods_const_fraction_bootstrap(
                    {"DQ_p1": rules["DQ_p1"], "DQ_p4": rules["DQ_p4"], "LR_all5": oof_for_reg},
                    {"DQ_p1": y_far, "DQ_p4": y_far, "LR_all5": y_far},
                    {"DQ_p1": risk_far, "DQ_p4": risk_far, "LR_all5": risk_far},
                    c_reg, sched, k_refs=(20,), n_boot=2000, boot_seed=27182, n_rounds_point=10000, n_rounds_boot=1000,
                )
                # Point estimate for old within-fold K=20
                from src.sampling_and_eval import evaluate_within_folds_ragged
                old_pt = {
                    k: evaluate_within_folds_ragged(
                        {"DQ_p1": rules["DQ_p1"], "DQ_p4": rules["DQ_p4"], "LR_all5": oof_for_reg}[k],
                        y_far, offs, f_reg, sched, k_per_fold=4, chunk_rounds=1000,
                    )["total_hits_k20"]
                    for k in ("DQ_p1", "DQ_p4", "LR_all5")
                }
                for cname, ma, mb in [("DQ_p4_minus_DQ_p1", "DQ_p4", "DQ_p1"), ("LR_all5_minus_DQ_p4", "LR_all5", "DQ_p4")]:
                    o_diff = old_bt[ma] - old_bt[mb]
                    o_pt = old_pt[ma] - old_pt[mb]
                    n_diff = new_ev["boot"][ma]["norm107_hits"][:, 0] - new_ev["boot"][mb]["norm107_hits"][:, 0]
                    n_pt = float(new_ev["point"][ma]["hits"][0] - new_ev["point"][mb]["hits"][0])
                    boot_audit_rows.append(
                        {
                            "mode": mode,
                            "homology_regime": reg_lbl,
                            "contrast": cname,
                            "old_frozen_proteins": frozen_prots,
                            "new_frozen_proteins": new_ev["n_frozen_components"],
                            "old_wf_point": round(o_pt, 4),
                            "old_wf_boot_mean": round(float(np.mean(o_diff)), 4),
                            "old_shrinkage_bias": round(float(np.mean(o_diff) - o_pt), 4),
                            "old_boot_sd": round(float(np.std(o_diff, ddof=1)), 4),
                            "old_ci95_lo": round(float(np.quantile(o_diff, 0.025)), 4),
                            "old_ci95_hi": round(float(np.quantile(o_diff, 0.975)), 4),
                            "new_global_point": round(n_pt, 4),
                            "new_constfrac_boot_mean": round(float(np.mean(n_diff)), 4),
                            "new_shrinkage_bias": round(float(np.mean(n_diff) - n_pt), 4),
                            "new_boot_sd": round(float(np.std(n_diff, ddof=1)), 4),
                            "new_ci95_lo": round(float(np.quantile(n_diff, 0.025)), 4),
                            "new_ci95_hi": round(float(np.quantile(n_diff, 0.975)), 4),
                        }
                    )

        # ----- 6. Exact Gotoh Smith-Waterman 4-regime Homology Sensitivity (P1-3) -----
        s_r1 = d["state_d000"][rows_all, r1]
        n1_a = np.sum(d["state_d000"] == 1, axis=1)
        n2_a = np.sum(d["state_d000"] == 2, axis=1)
        y_rand4 = np.where(s_r1 == 1, n2_a, np.where(s_r1 == 2, n1_a, 0)).astype(np.float64) / 4.0
        p_g = np.array([float(np.mean(g_lbl[offs[p] : offs[p + 1]])) for p in range(107)])
        p_12 = np.array([float(np.mean(y_r2[offs[p] : offs[p + 1]])) for p in range(107)])
        p_15 = np.array([float(np.mean(y_r5[offs[p] : offs[p + 1]])) for p in range(107)])
        p_r4 = np.array([float(np.mean(y_rand4[offs[p] : offs[p + 1]])) for p in range(107)])

        for reg_name in ("pdb_only", "sw30_cov80", "sw30_cov50", "sw25_cov50"):
            c_reg = hom_regimes[reg_name]
            f_reg = fold_ids if reg_name == "pdb_only" else build_balanced_unlabeled_component_folds(c_reg, n_folds=5, seed=2026)
            oof_lr = oof["LR_all5"] if reg_name == "pdb_only" else fit_oof_lr_for_folds(x_all5, y_far, w, p_idx, c_reg, f_reg, seed=2026)

            # Act 1 contrasts under this homology partition
            _, cg = aggregate_protein_to_component(p_g, c_reg, agg="sum")
            _, c12 = aggregate_protein_to_component(p_12, c_reg, agg="sum")
            _, c15 = aggregate_protein_to_component(p_15, c_reg, agg="sum")
            _, cr4 = aggregate_protein_to_component(p_r4, c_reg, agg="sum")
            d15_12 = unstratified_component_bootstrap_paired_ratio_diff(c15, cg, c12, cg, n_boot=5000, seed=27182)
            d12_r4 = unstratified_component_bootstrap_paired_ratio_diff(c12, cg, cr4, cg, n_boot=5000, seed=27182)

            # Act 3-4 contrasts under this homology partition (fixed const-fraction component bootstrap)
            ev_h = evaluate_methods_const_fraction_bootstrap(
                {
                    "DQ_p1": rules["DQ_p1"],
                    "DQ_p4": rules["DQ_p4"],
                    "TierGate_q0.70": rules["TierGate_q0.70"],
                    "LR_all5": oof_lr,
                },
                {"DQ_p1": y_far, "DQ_p4": y_far, "TierGate_q0.70": y_far, "LR_all5": y_far},
                {"DQ_p1": risk_far, "DQ_p4": risk_far, "TierGate_q0.70": risk_far, "LR_all5": risk_far},
                c_reg, sched, k_refs=(20, 50), n_boot=2000, boot_seed=27182, n_rounds_point=10000, n_rounds_boot=1000,
            )
            assert ev_h["n_frozen_components"] == 0

            def _hdiff(ma: str, mb: str, ki: int) -> dict[str, float]:
                pt = float(ev_h["point"][ma]["hits"][ki] - ev_h["point"][mb]["hits"][ki])
                bd = ev_h["boot"][ma]["norm107_hits"][:, ki] - ev_h["boot"][mb]["norm107_hits"][:, ki]
                return summarize_boot_array(pt, bd)

            dq4_dq1_k20 = _hdiff("DQ_p4", "DQ_p1", 0)
            tier_dq1_k20 = _hdiff("TierGate_q0.70", "DQ_p1", 0)
            lr_dq4_k20 = _hdiff("LR_all5", "DQ_p4", 0)
            lr_dq4_k50 = _hdiff("LR_all5", "DQ_p4", 1)

            hom_rows.append(
                {
                    "mode": mode,
                    "homology_regime": reg_name,
                    "n_components": int(ev_h["n_components"]),
                    "cond_15_minus_12": round(d15_12["point_diff"], 5),
                    "cond_15_minus_12_ci95_lo": round(d15_12["ci95_lo"], 5),
                    "cond_15_minus_12_ci95_hi": round(d15_12["ci95_hi"], 5),
                    "cond_12_minus_rand4": round(d12_r4["point_diff"], 5),
                    "cond_12_minus_rand4_ci95_lo": round(d12_r4["ci95_lo"], 5),
                    "cond_12_minus_rand4_ci95_hi": round(d12_r4["ci95_hi"], 5),
                    "K20_DQp4_minus_DQp1": round(dq4_dq1_k20["point_est"], 4),
                    "K20_DQp4_minus_DQp1_ci95_lo": round(dq4_dq1_k20["ci95_lo"], 4),
                    "K20_DQp4_minus_DQp1_ci95_hi": round(dq4_dq1_k20["ci95_hi"], 4),
                    "K20_Tier070_minus_DQp1": round(tier_dq1_k20["point_est"], 4),
                    "K20_Tier070_minus_DQp1_ci95_lo": round(tier_dq1_k20["ci95_lo"], 4),
                    "K20_Tier070_minus_DQp1_ci95_hi": round(tier_dq1_k20["ci95_hi"], 4),
                    "K20_LRall5_minus_DQp4": round(lr_dq4_k20["point_est"], 4),
                    "K20_LRall5_minus_DQp4_ci95_lo": round(lr_dq4_k20["ci95_lo"], 4),
                    "K20_LRall5_minus_DQp4_ci95_hi": round(lr_dq4_k20["ci95_hi"], 4),
                    "K50_LRall5_minus_DQp4": round(lr_dq4_k50["point_est"], 4),
                    "K50_LRall5_minus_DQp4_ci95_lo": round(lr_dq4_k50["ci95_lo"], 4),
                    "K50_LRall5_minus_DQp4_ci95_hi": round(lr_dq4_k50["ci95_hi"], 4),
                }
            )

        # ----- 7. Delta threshold sensitivity (delta = 0.00, 0.02, 0.05) under fixed component bootstrap -----
        _, comp_n = aggregate_protein_to_component(np.ones(107), comp_ids, agg="sum")
        for d_tag, d_val in [("d000", 0.00), ("d002", 0.02), ("d005", 0.05)]:
            g_d = d[f"G_{d_tag}"]
            y12_d = d[f"Y_r2_{d_tag}"]
            y15_d = d[f"Y_r5_{d_tag}"]
            yfar_d = d[f"Y_far_clip_{d_tag}"]
            st_d = d[f"state_{d_tag}"]
            sr1_d = st_d[rows_all, r1]
            n1_d = np.sum(st_d == 1, axis=1)
            n2_d = np.sum(st_d == 2, axis=1)
            yr4_d = np.where(sr1_d == 1, n2_d, np.where(sr1_d == 2, n1_d, 0)).astype(np.float64) / 4.0

            pg_d = np.array([float(np.mean(g_d[offs[p] : offs[p + 1]])) for p in range(107)])
            p12_d = np.array([float(np.mean(y12_d[offs[p] : offs[p + 1]])) for p in range(107)])
            p15_d = np.array([float(np.mean(y15_d[offs[p] : offs[p + 1]])) for p in range(107)])
            pfar_d = np.array([float(np.mean(yfar_d[offs[p] : offs[p + 1]])) for p in range(107)])
            pr4_d = np.array([float(np.mean(yr4_d[offs[p] : offs[p + 1]])) for p in range(107)])

            _, cg_d = aggregate_protein_to_component(pg_d, comp_ids, agg="sum")
            _, c12_d = aggregate_protein_to_component(p12_d, comp_ids, agg="sum")
            _, c15_d = aggregate_protein_to_component(p15_d, comp_ids, agg="sum")
            _, cfar_d = aggregate_protein_to_component(pfar_d, comp_ids, agg="sum")
            _, cr4_d = aggregate_protein_to_component(pr4_d, comp_ids, agg="sum")

            bg_d = unstratified_component_bootstrap_ratio(cg_d, comp_n, n_boot=5000, seed=27182)
            b12_d = unstratified_component_bootstrap_ratio(c12_d, cg_d, n_boot=5000, seed=27182)
            b15_d = unstratified_component_bootstrap_ratio(c15_d, cg_d, n_boot=5000, seed=27182)
            bfar_d = unstratified_component_bootstrap_ratio(cfar_d, cg_d, n_boot=5000, seed=27182)
            br4_d = unstratified_component_bootstrap_ratio(cr4_d, cg_d, n_boot=5000, seed=27182)

            # Evaluate DQ_p4 vs DQ_p1 on this delta label
            rk_d = ((g_d == 0) & (ptm_far < 0.50)).astype(np.float64)
            ev_d = evaluate_methods_const_fraction_bootstrap(
                {"DQ_p1": rules["DQ_p1"], "DQ_p4": rules["DQ_p4"], "TierGate_q0.70": rules["TierGate_q0.70"]},
                {"DQ_p1": yfar_d, "DQ_p4": yfar_d, "TierGate_q0.70": yfar_d},
                {"DQ_p1": rk_d, "DQ_p4": rk_d, "TierGate_q0.70": rk_d},
                comp_ids, sched, k_refs=(20,), n_boot=2000, boot_seed=27182, n_rounds_point=10000, n_rounds_boot=1000,
            )
            dq_diff = summarize_boot_array(
                float(ev_d["point"]["DQ_p4"]["hits"][0] - ev_d["point"]["DQ_p1"]["hits"][0]),
                ev_d["boot"]["DQ_p4"]["norm107_hits"][:, 0] - ev_d["boot"]["DQ_p1"]["norm107_hits"][:, 0],
            )
            delta_rows.append(
                {
                    "mode": mode,
                    "delta": d_val,
                    "n_pos_G_proteins": int(np.sum(pg_d > 0)),
                    "pool_G_rate": round(bg_d["point_est"], 5),
                    "cond_12": round(b12_d["point_est"], 5),
                    "cond_r1_rand4": round(br4_d["point_est"], 5),
                    "cond_15": round(b15_d["point_est"], 5),
                    "cond_far": round(bfar_d["point_est"], 5),
                    "K20_DQp1": round(float(ev_d["point"]["DQ_p1"]["hits"][0]), 4),
                    "K20_DQp4": round(float(ev_d["point"]["DQ_p4"]["hits"][0]), 4),
                    "K20_Tier070": round(float(ev_d["point"]["TierGate_q0.70"]["hits"][0]), 4),
                    "K20_DQp4_minus_DQp1": round(dq_diff["point_est"], 4),
                    "K20_DQp4_minus_DQp1_ci95_lo": round(dq_diff["ci95_lo"], 4),
                    "K20_DQp4_minus_DQp1_ci95_hi": round(dq_diff["ci95_hi"], 4),
                }
            )

    write_csv(TBL_V3_DIR / "v3_04_within_protein_auroc.csv", auroc_rows)
    write_csv(TBL_V3_DIR / "v3_04_ability_AB_permutation.csv", perm_rows)
    write_csv(TBL_V3_DIR / "v3_04_ml_boundary_consolidated.csv", consolidated_rows)
    write_csv(TBL_V3_DIR / "v3_04_multiseed_retrain_variance.csv", retrain_rows)
    write_csv(TBL_V3_DIR / "v3_04_bootstrap_fix_audit.csv", boot_audit_rows)
    write_csv(TBL_V3_DIR / "v3_04_homology_sensitivity_sw.csv", hom_rows)
    write_csv(TBL_V3_DIR / "v3_04_delta_threshold_sensitivity.csv", delta_rows)

    return {
        "auroc": auroc_rows,
        "perm": perm_rows,
        "retrain": retrain_rows,
        "boot_audit": boot_audit_rows,
        "homology": hom_rows,
        "hom_audit": hom_audit,
        "delta": delta_rows,
    }


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)
    res = run_act4_and_robustness()
    elapsed = time.time() - t0
    print(f"[v3_04] Completed in {elapsed:.2f}s | Peak RSS {current_peak_rss_mb():.1f} MB")

    print("\n--- Exact Gotoh SW Homology Regimes ---")
    for rname, info in res["hom_audit"]["regimes"].items():
        print(
            f"  {rname:12s}: {info['n_components']:3d} components | {info['n_multi_protein_components']} multi-prot "
            f"(max_sz={info['max_component_size']}, prots_in_multi={info['n_proteins_in_multi_components']}, edges={info['n_homology_edges']})"
        )

    print("\n--- Within-Protein Macro AUROC (min_pos=1) ---")
    by_m = defaultdict(dict)
    for r in res["auroc"]:
        if r["min_pos"] == 1:
            by_m[r["mode"]][r["method"]] = r["macro_auroc"]
    for mode in MODES_ALL:
        d = by_m[mode]
        print(
            f"  {mode:15s}: D_far={d['D_far']:.4f} | DQ_p4={d['DQ_p4']:.4f} | Tier0.70={d['TierGate_q0.70']:.4f} | "
            f"LR_all5={d['LR_all5']:.4f} | HGBDT={d['HGBDT_all5']:.4f} | DeepSets={d['DeepSets_ens3']:.4f}"
        )

    print("\n--- Within-Protein Permutation Prior Share at K=20 ---")
    for r in res["perm"]:
        if r["K_ref"] == 20 and r["method"] in ("DQ_p4", "TierGate_q0.70", "LR_all5", "DeepSets_ens3"):
            print(
                f"  {r['mode']:15s} | {r['method']:15s}: orig={r['orig_hits']:.2f}, perm={r['perm_hits_mean']:.2f}, "
                f"rand={r['random_hits']:.2f} | prior_share={100*r['prior_share_of_gain']:5.1f}%, within={100*r['within_share_of_gain']:4.1f}%"
            )

    print("\n--- Bootstrap Fix Audit (Old m=1-frozen vs Fixed Unstratified Const-Fraction) ---")
    for r in res["boot_audit"]:
        print(
            f"  {r['mode']:10s} | {r['homology_regime']:10s} | {r['contrast']:20s} | "
            f"frozen: {r['old_frozen_proteins']:2d} -> {r['new_frozen_proteins']} | "
            f"shrink: {r['old_shrinkage_bias']:+.3f} -> {r['new_shrinkage_bias']:+.3f}"
        )


if __name__ == "__main__":
    main()
