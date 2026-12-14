#!/usr/bin/env python3
"""Section 3: 4-level nested structural-information LR ladder (0 / 1 / 4 / 10 pairwise distances)
on fixed X_conf (15 dims) for both Y_5 (r1+r5) and Y_f (r1+far), with strict TM-masking audits
(including DeepSets 7N unused-3-pair masking audit), B=10,000 paired bootstrap (R_boot=1,000 [0,1000)
of 10,000 rounds, including direct L3-L1 contrasts) at K=20 and K=50, and theoretical alignment-pair table.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.budget_cross_eval import (
    evaluate_within_folds_budget_grid,
    paired_component_bootstrap_multi_k,
    summarize_paired_boot_diff,
)
from src.features import build_geometry_and_pair_features
from src.models_tabular import compute_prob_metrics, compute_within_protein_auroc
from src.nested_geometry_lr import (
    NESTED_LEVEL_SPECS,
    build_nested_level_matrix,
    fit_nested_lr_5fold,
    mask_unauthorized_distances,
    nested_level_feature_names,
    theoretical_unique_pair_counts,
)
from src.runtime import configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL

OUT_ROOT = CS_ROOT / "results" / "budget_screening"
TBL_DIR = OUT_ROOT / "tables"
OOF_DIR = OUT_ROOT / "oof"
LOG_DIR = OUT_ROOT / "logs"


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


def load_pidx_to_pdbs() -> list[set[str]]:
    out: list[set[str]] = []
    with (CS_ROOT / "configs" / "component_mapping_107_to_103.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(set(tok for tok in r["pdb_4char_set"].split(";") if tok))
    return out


def verify_deepsets_7n_unused_pair_masking(
    plddt64: np.ndarray,
    ptm64: np.ndarray,
    pae64: np.ndarray,
    d_clip64: np.ndarray,
    rank_order: np.ndarray,
    far: np.ndarray,
) -> float:
    """Verify DeepSets node_X depends ONLY on 7 unique pairs (4 from r1 + 3 from far to rest3):
    corrupting the 3 intra-rest3 pairs in d_clip64 with 999.0 must leave node_X bit-identical.
    """
    n_g = d_clip64.shape[0]
    r1 = rank_order[:, 0]
    d_corrupt = d_clip64.copy()
    for g in range(n_g):
        c1, c2 = int(r1[g]), int(far[g])
        rest = [k for k in range(5) if k != c1 and k != c2]
        assert len(rest) == 3
        for a_i in range(3):
            for b_i in range(a_i + 1, 3):
                ra, rb = rest[a_i], rest[b_i]
                d_corrupt[g, ra, rb] = 999.0
                d_corrupt[g, rb, ra] = 999.0
    f_orig = build_geometry_and_pair_features(plddt64, ptm64, pae64, d_clip64, rank_order, far)
    f_mask = build_geometry_and_pair_features(plddt64, ptm64, pae64, d_corrupt, rank_order, far)
    diff = float(np.max(np.abs(f_orig["node_X"] - f_mask["node_X"])))
    assert diff == 0.0, f"DeepSets 7N node_X masking violated: diff={diff}"
    return diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 3 nested geometry LR ladder & theoretical pair table.")
    parser.add_argument(
        "--reuse-oof",
        action="store_true",
        help="Reuse existing verified nested_lr_{mode}_float64.npz OOFs & params_audit when recomputing contrasts/tables.",
    )
    args = parser.parse_args()

    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    for d in (TBL_DIR, OOF_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((CS_ROOT / "configs" / "budget_screening_config.json").read_text(encoding="utf-8"))
    cache_dir = CS_ROOT / "results" / "cache"
    pidx_to_pdbs = load_pidx_to_pdbs()
    c_grid = tuple(float(c) for c in cfg["nested_geometry_lr_protocol"]["c_grid"])
    n_inner = int(cfg["nested_geometry_lr_protocol"]["n_inner_splits"])
    n_boot = int(cfg["budget_crossing_protocol"]["bootstrap_primary_B"])
    boot_seed = int(cfg["budget_crossing_protocol"]["bootstrap_seed"])
    budget_tie_seed = int(cfg["budget_crossing_protocol"]["budget_tie_seed"])

    prev_params_path = TBL_DIR / "nested_geometry_lr_params_and_masking.json"
    prev_params_all = (
        json.loads(prev_params_path.read_text(encoding="utf-8"))
        if (args.reuse_oof and prev_params_path.exists())
        else {}
    )

    summary_rows: list[dict] = []
    contrast_rows: list[dict] = []
    align_budget_rows: list[dict] = []
    params_audit: dict[str, dict] = {}

    for mode in MODES_ALL:
        t_m = time.time()
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        ft = np.load(cache_dir / f"features_{mode}_float32.npz", allow_pickle=False)
        sc = np.load(cache_dir / f"schedule_{mode}_int32.npz", allow_pickle=False)
        oof_prev = np.load(cache_dir / f"oof_scores_{mode}_float64.npz", allow_pickle=False)

        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        w = d["group_weight"]
        ptm64 = d["ptm64"]
        d_clip64 = d["d_clip64"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        r5 = rank_order[:, 4]
        far = d["far_idx_clip"]
        rows_i = np.arange(len(p_idx))

        ptm_r5 = ptm64[rows_i, r5]
        ptm_far = ptm64[rows_i, far]
        g0 = d["G_d000"]
        y5 = d["Y_r5_d000"]
        yf = d["Y_far_clip_d000"]

        comp_ids = d["component_id_per_prot"]
        fold_prim = d["fold_primary_per_prot"]
        sched_global = sc["schedule_global"]
        x_conf = ft["X_conf"]

        # Build feature matrices for all 4 nested levels + strict unauthorized-distance masking checks
        x_levels: dict[str, np.ndarray] = {}
        masking_checks: dict[str, dict] = {}
        for spec in NESTED_LEVEL_SPECS:
            lid = spec["level_id"]
            d_arg = None if lid == "L0_conf_0dist" else d_clip64
            xm = build_nested_level_matrix(x_conf, d_arg, rank_order, lid)
            assert xm.shape[1] == len(nested_level_feature_names(lid))
            x_levels[lid] = xm

            # Strict masking invariance check: corrupt ALL unauthorized entries of d_clip64 with 999.0
            d_masked = mask_unauthorized_distances(d_clip64, rank_order, lid, fill_value=999.0)
            xm_masked = build_nested_level_matrix(x_conf, d_masked if lid != "L0_conf_0dist" else None, rank_order, lid)
            max_feat_diff = float(np.max(np.abs(xm - xm_masked)))
            assert max_feat_diff == 0.0, f"Masking invariance violated for {mode} {lid}: diff={max_feat_diff}"
            masking_checks[lid] = {
                "n_features": int(xm.shape[1]),
                "n_dist_pairs": int(spec["n_dist_pairs_for_ranking"]),
                "feature_names": list(nested_level_feature_names(lid)),
                "unauthorized_masking_max_feature_diff": max_feat_diff,
            }

        # Fit 4 nested levels for both Y_5 and Y_f (or reuse verified OOFs if --reuse-oof)
        ds_7n_mask_diff = verify_deepsets_7n_unused_pair_masking(
            d["plddt64"], ptm64, d["pae64"], d_clip64, rank_order, far
        )
        oof_path = OOF_DIR / f"nested_lr_{mode}_float64.npz"
        if args.reuse_oof and oof_path.exists() and mode in prev_params_all:
            loaded_oof = np.load(oof_path, allow_pickle=False)
            oof_store = {k: loaded_oof[k] for k in loaded_oof.files}
            mode_params = prev_params_all[mode]
            mode_params["masking_checks"] = masking_checks
            mode_params["deepsets_7n_unused_3pair_masking_max_node_diff"] = ds_7n_mask_diff
        else:
            oof_store = {}
            mode_params = {
                "masking_checks": masking_checks,
                "deepsets_7n_unused_3pair_masking_max_node_diff": ds_7n_mask_diff,
                "models": {},
            }

            for target_tag, y_vec in (("Y5", y5), ("Yf", yf)):
                for spec in NESTED_LEVEL_SPECS:
                    lid = spec["level_id"]
                    key = f"{lid}_{target_tag}"
                    fit_res = fit_nested_lr_5fold(
                        x_levels[lid],
                        y_vec,
                        w,
                        p_idx,
                        fold_prim,
                        comp_ids,
                        pidx_to_pdbs,
                        c_grid=c_grid,
                        n_inner_splits=n_inner,
                        seed=2026,
                        enforce_isolation=True,
                    )
                    oof_store[f"{key}_raw"] = fit_res["oof_raw"]
                    oof_store[f"{key}_cal"] = fit_res["oof_cal"]

                    # End-to-end masking verification on fold 0 for L0, L1, L2 (using corrupted unauthorized distances)
                    end_to_end_mask_diff = 0.0
                    if lid != "L3_conf_10all":
                        d_masked = mask_unauthorized_distances(d_clip64, rank_order, lid, fill_value=999.0)
                        xm_masked = build_nested_level_matrix(
                            x_conf, d_masked if lid != "L0_conf_0dist" else None, rank_order, lid
                        )
                        f0_mask = fold_prim[p_idx] == 0
                        from src.models_tabular import fit_predict_lr_component_cv

                        res_m0 = fit_predict_lr_component_cv(
                            xm_masked[~f0_mask],
                            y_vec[~f0_mask],
                            w[~f0_mask],
                            comp_ids[p_idx[~f0_mask]],
                            p_idx[~f0_mask],
                            xm_masked[f0_mask],
                            p_idx[f0_mask],
                            comp_ids,
                            pidx_to_pdbs,
                            c_grid=c_grid,
                            n_inner_splits=n_inner,
                            random_state=2026,
                            enforce_isolation=True,
                        )
                        end_to_end_mask_diff = float(np.max(np.abs(fit_res["oof_raw"][f0_mask] - res_m0["test_prob_raw"])))
                        assert end_to_end_mask_diff == 0.0, f"End-to-end masking diff={end_to_end_mask_diff}"

                    prev_diff = None
                    if lid == "L0_conf_0dist" and target_tag == "Y5":
                        prev_diff = float(np.max(np.abs(fit_res["oof_raw"] - oof_prev["LR_conf_Y_r5"])))
                    elif lid == "L3_conf_10all" and target_tag == "Y5":
                        prev_diff = float(np.max(np.abs(fit_res["oof_raw"] - oof_prev["LR_conf_geom_Y_r5"])))
                    elif lid == "L0_conf_0dist" and target_tag == "Yf":
                        prev_diff = float(np.max(np.abs(fit_res["oof_raw"] - oof_prev["LR_conf_Y_far"])))
                    elif lid == "L3_conf_10all" and target_tag == "Yf":
                        prev_diff = float(np.max(np.abs(fit_res["oof_raw"] - oof_prev["LR_conf_geom_Y_far"])))

                    mode_params["models"][key] = {
                        "target_label": "Y_r5_d000" if target_tag == "Y5" else "Y_far_clip_d000",
                        "fold_params": fit_res["fold_params"],
                        "mean_coef": {
                            fn: round(float(cv), 6)
                            for fn, cv in zip(nested_level_feature_names(lid), fit_res["mean_coef"])
                        },
                        "fold0_masked_oof_max_abs_diff": end_to_end_mask_diff,
                        "round1_cache_max_abs_diff": prev_diff,
                    }

            np.savez_compressed(oof_path, **oof_store)
        params_audit[mode] = mode_params

        # Evaluate all 8 nested LR models over full equal-quota grid (and collect K=20, K=50, prob & within-protein AUROC)
        eval_cache: dict[str, dict] = {}
        for target_tag, review_tgt, y_vec, ptm_c2 in (
            ("Y5", "r5", y5, ptm_r5),
            ("Yf", "far", yf, ptm_far),
        ):
            for spec in NESTED_LEVEL_SPECS:
                lid = spec["level_id"]
                key = f"{lid}_{target_tag}"
                p_raw = oof_store[f"{key}_raw"]
                p_cal = oof_store[f"{key}_cal"]

                grid = evaluate_within_folds_budget_grid(
                    p_raw, y_vec, g0, ptm_c2, offs, fold_prim, sched_global, chunk_rounds=500, budget_tie_seed=budget_tie_seed
                )
                pts = {pt["K"]: pt for pt in grid["points"]}
                pm_raw = compute_prob_metrics(y_vec, p_raw, w)
                pm_cal = compute_prob_metrics(y_vec, p_cal, w)
                wp1 = compute_within_protein_auroc(p_raw, y_vec, offs, comp_ids, min_pos=1, min_neg=1, n_boot=2000, boot_seed=boot_seed)
                wp5 = compute_within_protein_auroc(p_raw, y_vec, offs, comp_ids, min_pos=5, min_neg=5, n_boot=2000, boot_seed=boot_seed)
                wp10 = compute_within_protein_auroc(p_raw, y_vec, offs, comp_ids, min_pos=10, min_neg=10, n_boot=2000, boot_seed=boot_seed)

                eval_cache[key] = {"pts": pts, "pm_raw": pm_raw, "wp1": wp1, "grid": grid}

                summary_rows.append(
                    {
                        "mode": mode,
                        "target_label": target_tag,
                        "review_target": review_tgt,
                        "level_id": lid,
                        "n_dist_pairs_ranking": spec["n_dist_pairs_for_ranking"],
                        "n_features": len(nested_level_feature_names(lid)),
                        "hits_k20": round(pts[20]["expected_hits"], 4),
                        "precision_k20": round(pts[20]["precision"], 4),
                        "ret_target_k20": round(pts[20]["retention_of_target_full"], 4),
                        "ret_pool_G_k20": round(pts[20]["retention_of_pool_G"], 4),
                        "G0_slots_k20": round(pts[20]["expected_G0_slots"], 4),
                        "low_pTM_slots_k20": round(pts[20]["expected_low_pTM_slots"], 4),
                        "G0_and_low_pTM_slots_k20": round(pts[20]["expected_G0_and_low_pTM_slots"], 4),
                        "hits_k50": round(pts[50]["expected_hits"], 4),
                        "precision_k50": round(pts[50]["precision"], 4),
                        "ret_target_k50": round(pts[50]["retention_of_target_full"], 4),
                        "ret_pool_G_k50": round(pts[50]["retention_of_pool_G"], 4),
                        "G0_slots_k50": round(pts[50]["expected_G0_slots"], 4),
                        "low_pTM_slots_k50": round(pts[50]["expected_low_pTM_slots"], 4),
                        "G0_and_low_pTM_slots_k50": round(pts[50]["expected_G0_and_low_pTM_slots"], 4),
                        "full_hits_k107": round(pts[107]["expected_hits"], 4),
                        "weighted_AP": round(pm_raw["ap"], 4),
                        "weighted_AUROC": round(pm_raw["auroc"], 4),
                        "weighted_brier_raw": round(pm_raw["brier"], 6),
                        "weighted_brier_platt": round(pm_cal["brier"], 6),
                        "within_prot_AUROC_min1": round(wp1["macro_auroc"], 4),
                        "within_prot_AUROC_min1_ci95": f"[{wp1['ci95_lo']:.4f},{wp1['ci95_hi']:.4f}]",
                        "within_prot_AUROC_min5": round(wp5["macro_auroc"], 4),
                        "within_prot_AUROC_min10": round(wp10["macro_auroc"], 4),
                        "n_elig_prot_min1": wp1["n_eligible_proteins"],
                    }
                )

        # Paired B=10,000 bootstrap (R_boot=1,000 [0,1000) of 10,000 rounds) for K=20 (k=4) & K=50 (k=10)
        rankings_boot: dict[str, tuple[np.ndarray, list[tuple[str, np.ndarray]]]] = {}
        for target_tag, y_vec in (("Y5", y5), ("Yf", yf)):
            for spec in NESTED_LEVEL_SPECS:
                lid = spec["level_id"]
                key = f"{lid}_{target_tag}"
                rankings_boot[key] = (oof_store[f"{key}_raw"], [(key, y_vec)])
        # Also include LR_pair, LR_all5, DeepSets_ens3 on Y_f for side-by-side comparison
        rankings_boot["LR_pair_Yf"] = (oof_prev["LR_pair"], [("LR_pair_Yf", yf)])
        rankings_boot["LR_all5_Yf"] = (oof_prev["LR_all5"], [("LR_all5_Yf", yf)])
        rankings_boot["DeepSets_ens3_Yf"] = (oof_prev["DeepSets_ens3"], [("DeepSets_ens3_Yf", yf)])

        boot_res = paired_component_bootstrap_multi_k(
            rankings_boot,
            fold_prim,
            comp_ids,
            sched_global,
            k_per_fold_list=[4, 10],
            n_boot=n_boot,
            boot_seed=boot_seed,
            round_start=0,
            round_end=1000,
            budget_tie_seed=budget_tie_seed,
        )

        # Compute adjacent, direct L3-L1 (+9 extra pairs), & cumulative paired contrasts at K=20 (idx 0) and K=50 (idx 1)
        level_pairs = [
            ("L1_minus_L0 (single_pair_D5)", "L1_conf_D5", "L0_conf_0dist"),
            ("L2_minus_L1 (plus_3_anchor_pairs)", "L2_conf_4anchor", "L1_conf_D5"),
            ("L3_minus_L2 (plus_6_non_anchor_pairs)", "L3_conf_10all", "L2_conf_4anchor"),
            ("L3_minus_L1 (plus_9_extra_pairs_vs_single_D5)", "L3_conf_10all", "L1_conf_D5"),
            ("L2_minus_L0 (4_anchor_vs_0)", "L2_conf_4anchor", "L0_conf_0dist"),
            ("L3_minus_L0 (all_10_vs_0)", "L3_conf_10all", "L0_conf_0dist"),
        ]
        for target_tag in ("Y5", "Yf"):
            for ki, K_val in ((0, 20), (1, 50)):
                total_pt = (
                    eval_cache[f"L3_conf_10all_{target_tag}"]["pts"][K_val]["expected_hits"]
                    - eval_cache[f"L0_conf_0dist_{target_tag}"]["pts"][K_val]["expected_hits"]
                )
                for c_name, hi_l, lo_l in level_pairs:
                    k_hi = f"{hi_l}_{target_tag}"
                    k_lo = f"{lo_l}_{target_tag}"
                    pt_d = (
                        eval_cache[k_hi]["pts"][K_val]["expected_hits"]
                        - eval_cache[k_lo]["pts"][K_val]["expected_hits"]
                    )
                    draws_d = boot_res[k_hi][ki] - boot_res[k_lo][ki]
                    st = summarize_paired_boot_diff(draws_d, pt_d)
                    # Only report share of total gain when total gain > 0.2 hits (avoid dividing by near-zero)
                    share_str = (
                        f"{(pt_d / total_pt):.4f}" if total_pt > 0.2 else "NA_near_zero_total"
                    )
                    contrast_rows.append(
                        {
                            "mode": mode,
                            "target_label": target_tag,
                            "K": K_val,
                            "contrast": c_name,
                            "n_boot": n_boot,
                            "n_rounds_total": 10000,
                            "n_rounds_per_boot": 1000,
                            "boot_round_slice": "[0,1000)",
                            **st,
                            "share_of_L3_minus_L0": share_str,
                        }
                    )

        # Build theoretical alignment-pair vs Hits@20 & Hits@50 table (for all workflows in Sec 3)
        plddt64 = d["plddt64"]
        gap64 = (plddt64[rows_i, r1] - plddt64[rows_i, r5]).astype(np.float64)
        q5_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, r5]).astype(np.float64)
        d5_64 = d_clip64[rows_i, r1, r5]
        df_64 = d_clip64[rows_i, r1, far]
        qf_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, far])
        s5_64 = d5_64 * q5_64
        sf_64 = df_64 * qf_64

        workflow_specs = [
            # (workflow_id, label_zh, score_vec, review_tgt, train_label, ranking_pairs_per_prot)
            ("gap_r5", "gap 排序，复核 r5", gap64, "r5", "rule_none", 0),
            ("gapQ5_r5", "gap×Q5 排序，复核 r5", gap64 * q5_64, "r5", "rule_none", 0),
            ("gapQ5_far", "gap×Q5 排序，入选后找 far", gap64 * q5_64, "far", "rule_none", 0),
            ("LR_L0_r5", "L0 纯置信度 LR(15)，复核 r5", oof_store["L0_conf_0dist_Y5_raw"], "r5", "Y5", 0),
            ("LR_L0_far", "L0 纯置信度 LR(15)，入选后找 far", oof_store["L0_conf_0dist_Yf_raw"], "far", "Yf", 0),
            ("S5_r5", "S5 (D5×Q5) 排序，复核 r5", s5_64, "r5", "rule_none", 1),
            ("S5_far", "S5 排序，入选后找 far（复用 D5）", s5_64, "far", "rule_none", 1),
            ("LR_L1_r5", "L1 LR(15+D5)，复核 r5", oof_store["L1_conf_D5_Y5_raw"], "r5", "Y5", 1),
            ("LR_L1_far", "L1 LR(15+D5)，入选后找 far（复用 D5）", oof_store["L1_conf_D5_Yf_raw"], "far", "Yf", 1),
            ("Sf_far", "Sf (Df×Qf) 排序，复核 far", sf_64, "far", "rule_none", 4),
            ("LR_L2_r5", "L2 LR(15+4锚点)，复核 r5", oof_store["L2_conf_4anchor_Y5_raw"], "r5", "Y5", 4),
            ("LR_L2_far", "L2 LR(15+4锚点)，复核 far", oof_store["L2_conf_4anchor_Yf_raw"], "far", "Yf", 4),
            ("LR_pair_far", "LR_pair（原10维候选对），复核 far", oof_prev["LR_pair"], "far", "Yf", 4),
            ("DeepSets_ens3_far", "DeepSets_ens3（仅5节点7对距，未用边矩阵），复核 far", oof_prev["DeepSets_ens3"], "far", "Yf", 7),
            ("LR_L3_r5", "L3 LR(15+全部10对)，复核 r5", oof_store["L3_conf_10all_Y5_raw"], "r5", "Y5", 10),
            ("LR_L3_far", "L3 LR(15+全部10对)，复核 far", oof_store["L3_conf_10all_Yf_raw"], "far", "Yf", 10),
            ("LR_all5_far", "LR_all5（原22维全组含rest3内部3对），复核 far", oof_prev["LR_all5"], "far", "Yf", 10),
        ]

        # Evaluate workflows at K=20 & K=50
        wf_evals = {}
        for wid, _, sc_v, r_tgt, _, _ in workflow_specs:
            y_v = y5 if r_tgt == "r5" else yf
            p_c2 = ptm_r5 if r_tgt == "r5" else ptm_far
            g_res = evaluate_within_folds_budget_grid(
                sc_v, y_v, g0, p_c2, offs, fold_prim, sched_global, chunk_rounds=500, budget_tie_seed=budget_tie_seed
            )
            wf_evals[wid] = {pt["K"]: pt for pt in g_res["points"]}

        for K_val in (20, 50):
            base_zero_rule = wf_evals["gapQ5_r5"][K_val]["expected_hits"]
            base_zero_lr = wf_evals["LR_L0_r5"][K_val]["expected_hits"]
            for wid, lbl_zh, _, r_tgt, tr_lbl, r_pairs in workflow_specs:
                pt = wf_evals[wid][K_val]
                cnts = theoretical_unique_pair_counts(r_pairs, r_tgt, n_proteins=107, k_budget=K_val)
                align_budget_rows.append(
                    {
                        "mode": mode,
                        "K": K_val,
                        "N_proteins": 107,
                        "workflow_id": wid,
                        "workflow_zh": lbl_zh,
                        "review_target": r_tgt,
                        "train_label": tr_lbl,
                        "theoretical_formula": cnts["formula"],
                        "ranking_stage_unique_pairs": cnts["ranking_stage_pairs"],
                        "selection_stage_extra_pairs": cnts["selection_stage_extra_pairs"],
                        "total_unique_pairs": cnts["total_unique_pairs"],
                        "expected_hits": round(pt["expected_hits"], 4),
                        "precision": round(pt["precision"], 4),
                        "delta_vs_gapQ5_r5": round(pt["expected_hits"] - base_zero_rule, 4),
                        "delta_vs_LR_L0_r5": round(pt["expected_hits"] - base_zero_lr, 4),
                        "G0_slots": round(pt["expected_G0_slots"], 4),
                        "low_pTM_slots": round(pt["expected_low_pTM_slots"], 4),
                        "G0_and_low_pTM_slots": round(pt["expected_G0_and_low_pTM_slots"], 4),
                        "note": "理论唯一无序候选对信息需求（基于公开预计算评分；非实测时间或实验成本）",
                    }
                )

        print(f"  [{mode}] nested LR + B={n_boot} (R_boot=1000 of 10000) done in {time.time() - t_m:.2f}s")

    write_csv(TBL_DIR / "nested_geometry_lr_summary.csv", summary_rows)
    write_csv(TBL_DIR / "nested_geometry_lr_paired_contrasts.csv", contrast_rows)
    write_csv(TBL_DIR / "theoretical_alignment_budget_table.csv", align_budget_rows)
    (TBL_DIR / "nested_geometry_lr_params_and_masking.json").write_text(
        json.dumps(params_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_bs_log(
        "run_nested_geometry_ladder.py",
        f"{sys.executable} scripts/run_nested_geometry_ladder.py" + (" --reuse-oof" if args.reuse_oof else ""),
        elapsed,
        peak_mb,
        note=(
            f"4 modes x 2 targets x 4 nested LR levels verified (incl. L3-L1 & DeepSets 7N=749 masking=0.0); "
            f"B={n_boot}, R_boot=1000 [0,1000) of 10000 rounds."
        ),
    )
    print(f"Section 3 nested geometry ladder completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
