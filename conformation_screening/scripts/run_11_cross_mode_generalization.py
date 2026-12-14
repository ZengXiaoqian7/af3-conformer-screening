#!/usr/bin/env python3
"""Task 11: Joint generalization to unseen proteins AND unseen perturbation modes.

Evaluates 4 primary directions (vanilla/afsample2 -> msa_subsampling/clustering) +
2 supplementary directions (vanilla <-> afsample2) using frozen source fold models
(zero target-domain tuning or recalibration), paired against target-mode rules and
independent in-mode holdout references.
Separately reports ranking (Hits@20, AP, within-protein AUROC) and probability
reliability (mean_pred - pos_rate, fixed-bin calibration table, weighted Brier),
plus equal-weighted pTM & PAE distribution shifts across the 4 modes.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import append_run_log, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL
from src.components_and_distances import assert_split_isolation
from src.models_tabular import compute_prob_metrics, compute_within_protein_auroc, predict_frozen_lr
from src.models_set import predict_frozen_deepsets
from src.sampling_and_eval import (
    evaluate_within_folds_ragged,
    paired_component_bootstrap_k20,
    simulate_budget_curve_ragged,
)


DIRECTIONS = [
    ("primary", "vanilla", "msa_subsampling"),
    ("primary", "vanilla", "clustering"),
    ("primary", "afsample2", "msa_subsampling"),
    ("primary", "afsample2", "clustering"),
    ("supplementary", "vanilla", "afsample2"),
    ("supplementary", "afsample2", "vanilla"),
]

FIXED_CAL_BINS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0001)


def load_pidx_to_pdbs() -> list[set[str]]:
    out: list[set[str]] = []
    with (CS_ROOT / "configs" / "component_mapping_107_to_103.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(set(tok for tok in r["pdb_4char_set"].split(";") if tok))
    return out


def weighted_quantiles(vals: np.ndarray, w: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    order = np.argsort(vals, kind="mergesort")
    v = vals[order]
    ww = w[order]
    cw = np.cumsum(ww) / float(np.sum(ww))
    return [float(np.interp(q, cw, v)) for q in qs]


def fixed_bin_calibration_rows(
    direction_lbl: str,
    source_mode: str,
    target_mode: str,
    model_name: str,
    y_true: np.ndarray,
    prob: np.ndarray,
    w: np.ndarray,
) -> list[dict]:
    rows = []
    w_tot = float(np.sum(w))
    for i in range(len(FIXED_CAL_BINS) - 1):
        lo, hi = FIXED_CAL_BINS[i], FIXED_CAL_BINS[i + 1]
        m = (prob >= lo) & (prob < hi)
        n_b = int(np.sum(m))
        w_b = float(np.sum(w[m]))
        if n_b == 0 or w_b <= 0:
            rows.append(
                {
                    "direction": direction_lbl,
                    "source_mode": source_mode,
                    "target_mode": target_mode,
                    "model": model_name,
                    "bin_label": f"[{lo:.2f},{min(hi, 1.0):.2f})",
                    "raw_count": 0,
                    "W_bin": 0.0,
                    "W_share": 0.0,
                    "weighted_mean_pred": "NA",
                    "weighted_emp_rate": "NA",
                    "bin_bias_pred_minus_emp": "NA",
                }
            )
            continue
        mp = float(np.average(prob[m], weights=w[m]))
        er = float(np.average(y_true[m], weights=w[m]))
        rows.append(
            {
                "direction": direction_lbl,
                "source_mode": source_mode,
                "target_mode": target_mode,
                "model": model_name,
                "bin_label": f"[{lo:.2f},{min(hi, 1.0):.2f})",
                "raw_count": n_b,
                "W_bin": round(w_b, 4),
                "W_share": round(w_b / w_tot, 5),
                "weighted_mean_pred": round(mp, 5),
                "weighted_emp_rate": round(er, 5),
                "bin_bias_pred_minus_emp": round(mp - er, 5),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    cfg = json.loads((CS_ROOT / "configs" / "protocol_config.json").read_text(encoding="utf-8"))
    cache_dir = CS_ROOT / "results" / "cache"
    tbl_dir = CS_ROOT / "results" / "tables"

    chunk_rounds = int(cfg["protocol"]["simulation_chunk_rounds"])
    boot_n = int(cfg["protocol"]["bootstrap_n_resamples"])
    boot_seed = int(cfg["protocol"]["bootstrap_seed"])
    pidx_to_pdbs = load_pidx_to_pdbs()

    with (cache_dir / "frozen_source_models.pkl").open("rb") as f:
        frozen_models = pickle.load(f)

    # Load all target mode arrays, features, schedules, and in-mode OOF caches
    modes_gt = {m: np.load(cache_dir / f"mode_{m}_float64.npz", allow_pickle=False) for m in MODES_ALL}
    modes_ft = {m: np.load(cache_dir / f"features_{m}_float32.npz", allow_pickle=False) for m in MODES_ALL}
    modes_sc = {m: np.load(cache_dir / f"schedule_{m}_int32.npz", allow_pickle=False)["schedule_global"] for m in MODES_ALL}
    modes_oof = {m: np.load(cache_dir / f"oof_scores_{m}_float64.npz", allow_pickle=False) for m in MODES_ALL}

    fold_primary = modes_gt["vanilla"]["fold_primary_per_prot"]
    comp_ids = modes_gt["vanilla"]["component_id_per_prot"]

    # 1. Equal-weighted pTM, PAE, pLDDT distribution shifts across all 4 modes
    dist_shift_rows = []
    for m in MODES_ALL:
        gt = modes_gt[m]
        w = gt["group_weight"]
        ptm = gt["ptm64"]
        pae = gt["pae64"]
        pld = gt["plddt64"]
        r1 = gt["rank_order"][:, 0]
        r5 = gt["rank_order"][:, 4]
        far = gt["far_idx_clip"]
        rows_i = np.arange(len(w))
        w5 = np.repeat(w / 5.0, 5)

        for scope_lbl, ptm_v, pae_v, pld_v, w_v in [
            ("all_5_candidates", ptm.ravel(), pae.ravel(), pld.ravel(), w5),
            ("r1_anchor", ptm[rows_i, r1], pae[rows_i, r1], pld[rows_i, r1], w),
            ("r5_lowest_pLDDT", ptm[rows_i, r5], pae[rows_i, r5], pld[rows_i, r5], w),
            ("far_candidate", ptm[rows_i, far], pae[rows_i, far], pld[rows_i, far], w),
        ]:
            ptm_q10, ptm_q50, ptm_q90 = weighted_quantiles(ptm_v, w_v, (0.10, 0.50, 0.90))
            pae_q10, pae_q50, pae_q90 = weighted_quantiles(pae_v, w_v, (0.10, 0.50, 0.90))
            dist_shift_rows.append(
                {
                    "mode": m,
                    "candidate_scope": scope_lbl,
                    "W_total": round(float(np.sum(w_v)), 4),
                    "pTM_mean": round(float(np.average(ptm_v, weights=w_v)), 4),
                    "pTM_p10": round(ptm_q10, 4),
                    "pTM_median": round(ptm_q50, 4),
                    "pTM_p90": round(ptm_q90, 4),
                    "pTM_lt0p5_frac": round(float(np.average(ptm_v < 0.5, weights=w_v)), 4),
                    "PAE_mean": round(float(np.average(pae_v, weights=w_v)), 4),
                    "PAE_p10": round(pae_q10, 4),
                    "PAE_median": round(pae_q50, 4),
                    "PAE_p90": round(pae_q90, 4),
                    "pLDDT_mean": round(float(np.average(pld_v, weights=w_v)), 3),
                    "pLDDT_lt70_frac": round(float(np.average(pld_v < 70.0, weights=w_v)), 4),
                }
            )

    # 2. Evaluate all 6 transfer directions + target in-mode holdout reference
    gen_rows = []
    cal_bin_rows = []

    for dir_tier, src_mode, tgt_mode in DIRECTIONS:
        dir_lbl = f"{src_mode}->{tgt_mode}"
        tgt_gt = modes_gt[tgt_mode]
        tgt_ft = modes_ft[tgt_mode]
        tgt_sched = modes_sc[tgt_mode]
        tgt_oof = modes_oof[tgt_mode]

        offs = tgt_gt["protein_offsets"]
        p_idx = tgt_gt["protein_idx"]
        w = tgt_gt["group_weight"]
        y_far = tgt_gt["Y_far_clip_d000"]
        y_r5 = tgt_gt["Y_r5_d000"]
        fold_row = fold_primary[p_idx]

        # Build frozen predictions fold-by-fold on unseen test components
        src_bundles = frozen_models[src_mode]

        def apply_frozen_tabular_5fold(bundle_key: str, x_tgt: np.ndarray, calibrated: bool = False) -> np.ndarray:
            preds = np.zeros(len(p_idx), dtype=np.float64)
            for f_id in range(5):
                te = fold_row == f_id
                tr_prots = np.where(fold_primary != f_id)[0]
                te_prots = np.unique(p_idx[te])
                assert_split_isolation(tr_prots, te_prots, comp_ids, pidx_to_pdbs)
                b_f = src_bundles[bundle_key][f_id]
                preds[te] = predict_frozen_lr(b_f, x_tgt[te], calibrated=calibrated)
            return preds

        def apply_frozen_deepsets_5fold(node_tgt: np.ndarray) -> np.ndarray:
            seed_preds = []
            for sd, fold_list in src_bundles["DeepSets_by_seed"].items():
                p_sd = np.zeros(len(p_idx), dtype=np.float64)
                for f_id in range(5):
                    te = fold_row == f_id
                    tr_prots = np.where(fold_primary != f_id)[0]
                    te_prots = np.unique(p_idx[te])
                    assert_split_isolation(tr_prots, te_prots, comp_ids, pidx_to_pdbs)
                    p_sd[te] = predict_frozen_deepsets(fold_list[f_id], node_tgt[te], num_threads=4)
                seed_preds.append(p_sd)
            return np.mean(np.stack(seed_preds, axis=0), axis=0)

        # Target-mode rules & in-mode holdout references
        rule_dq = tgt_oof["D_far_Q_far"]
        rule_gap_q5 = tgt_oof["gap_Q5"]
        inmode_lr_all5 = tgt_oof["LR_all5"]
        inmode_ds = tgt_oof["DeepSets_ens3"]
        inmode_lr_conf = tgt_oof["LR_conf_Y_r5"]
        inmode_lr_cg = tgt_oof["LR_conf_geom_Y_r5"]

        # Frozen transferred models
        tr_lr_pair = apply_frozen_tabular_5fold("LR_pair_far", tgt_ft["X_pair"], calibrated=False)
        tr_lr_all5 = apply_frozen_tabular_5fold("LR_all5_far", tgt_ft["X_all5"], calibrated=False)
        tr_lr_all5_cal = apply_frozen_tabular_5fold("LR_all5_far", tgt_ft["X_all5"], calibrated=True)
        tr_ds = apply_frozen_deepsets_5fold(tgt_ft["node_X"])
        tr_lr_conf_r5 = apply_frozen_tabular_5fold("LR_conf_Y_r5", tgt_ft["X_conf"], calibrated=False)
        tr_lr_cg_r5 = apply_frozen_tabular_5fold("LR_conf_geom_Y_r5", tgt_ft["X_conf_geom"], calibrated=False)

        # Paired component bootstrap on target mode (fixed r1+far models vs rule_dq, and r1+r5 models vs rule_gap_q5)
        eval_items_far = [
            ("rule_D_far_Q_far", "rule", False, rule_dq),
            ("transfer_LR_pair", "transfer", True, tr_lr_pair),
            ("transfer_LR_all5", "transfer", True, tr_lr_all5),
            ("transfer_LR_all5_srcPlatt", "transfer", True, tr_lr_all5_cal),
            ("transfer_DeepSets_ens3", "transfer", True, tr_ds),
            ("inmode_ref_LR_all5", "in_mode_reference", True, inmode_lr_all5),
            ("inmode_ref_DeepSets_ens3", "in_mode_reference", True, inmode_ds),
        ]
        boot_far = paired_component_bootstrap_k20(
            {k: sc for k, _, _, sc in eval_items_far},
            {k: y_far for k, _, _, _ in eval_items_far},
            fold_primary, comp_ids, tgt_sched, n_boot=boot_n, boot_seed=boot_seed, k_per_fold=4,
        )
        wf_rule_dq = evaluate_within_folds_ragged(rule_dq, y_far, offs, fold_primary, tgt_sched, k_per_fold=4, chunk_rounds=chunk_rounds)["total_hits_k20"]
        pos_rate_far = float(np.average(y_far, weights=w))

        for m_nm, role_lbl, is_prob, sc in eval_items_far:
            wf = evaluate_within_folds_ragged(sc, y_far, offs, fold_primary, tgt_sched, k_per_fold=4, chunk_rounds=chunk_rounds)
            gs = simulate_budget_curve_ragged(sc, y_far, tgt_sched, chunk_rounds=chunk_rounds)
            wp = compute_within_protein_auroc(sc, y_far, offs, comp_ids, min_pos=1, min_neg=1, n_boot=boot_n, boot_seed=boot_seed)
            diff_pt = wf["total_hits_k20"] - wf_rule_dq
            bd = boot_far[m_nm] - boot_far["rule_D_far_Q_far"]
            pm = compute_prob_metrics(y_far, sc, w) if is_prob else None
            ap_v = pm["ap"] if pm else compute_prob_metrics(y_far, np.clip(sc, 0, 1), w)["ap"]

            gen_rows.append(
                {
                    "direction_tier": dir_tier,
                    "direction": dir_lbl,
                    "source_mode": src_mode,
                    "target_mode": tgt_mode,
                    "selection_target": "r1+far",
                    "model_role": role_lbl,
                    "model": m_nm,
                    "n_target_proteins": 107,
                    "target_weighted_pos_rate": round(pos_rate_far, 5),
                    "within_fold_hits_k20": round(wf["total_hits_k20"], 4),
                    "precision_k20": round(wf["precision_k20"], 4),
                    "delta_hits_k20_vs_rule": round(diff_pt, 4) if m_nm != "rule_D_far_Q_far" else 0.0,
                    "delta_ci95_lo": round(float(np.quantile(bd, 0.025)), 4) if m_nm != "rule_D_far_Q_far" else 0.0,
                    "delta_ci95_hi": round(float(np.quantile(bd, 0.975)), 4) if m_nm != "rule_D_far_Q_far" else 0.0,
                    "prob_gt_rule": round(float(np.mean(bd > 0.0)), 4) if m_nm != "rule_D_far_Q_far" else "",
                    "global_oof_hits_k21": round(float(gs["mean_hits"][21]), 4),
                    "weighted_AP": round(ap_v, 4),
                    "within_prot_AUROC": round(wp["macro_auroc"], 4),
                    "within_prot_AUROC_ci95_lo": round(wp["ci95_lo"], 4),
                    "within_prot_AUROC_ci95_hi": round(wp["ci95_hi"], 4),
                    "mean_pred_prob": round(pm["mean_pred"], 5) if pm else "NA",
                    "cal_bias_pred_minus_pos": round(pm["cal_bias"], 5) if pm else "NA",
                    "weighted_brier": round(pm["brier"], 6) if pm else "NA",
                    "weighted_log_loss": round(pm["log_loss"], 6) if pm else "NA",
                }
            )
            if is_prob and m_nm in ("transfer_LR_all5", "transfer_DeepSets_ens3", "inmode_ref_LR_all5", "inmode_ref_DeepSets_ens3"):
                cal_bin_rows.extend(fixed_bin_calibration_rows(dir_lbl, src_mode, tgt_mode, m_nm, y_far, sc, w))

        # Also evaluate r1+r5 alignment-free transfer models vs gap*Q_5
        eval_items_r5 = [
            ("rule_gap_Q5", "rule", False, rule_gap_q5),
            ("transfer_LR_conf_r5", "transfer", True, tr_lr_conf_r5),
            ("transfer_LR_conf_geom_r5", "transfer", True, tr_lr_cg_r5),
            ("inmode_ref_LR_conf_r5", "in_mode_reference", True, inmode_lr_conf),
            ("inmode_ref_LR_conf_geom_r5", "in_mode_reference", True, inmode_lr_cg),
        ]
        boot_r5 = paired_component_bootstrap_k20(
            {k: sc for k, _, _, sc in eval_items_r5},
            {k: y_r5 for k, _, _, _ in eval_items_r5},
            fold_primary, comp_ids, tgt_sched, n_boot=boot_n, boot_seed=boot_seed, k_per_fold=4,
        )
        wf_rule_gq5 = evaluate_within_folds_ragged(rule_gap_q5, y_r5, offs, fold_primary, tgt_sched, k_per_fold=4, chunk_rounds=chunk_rounds)["total_hits_k20"]
        pos_rate_r5 = float(np.average(y_r5, weights=w))

        for m_nm, role_lbl, is_prob, sc in eval_items_r5:
            wf = evaluate_within_folds_ragged(sc, y_r5, offs, fold_primary, tgt_sched, k_per_fold=4, chunk_rounds=chunk_rounds)
            gs = simulate_budget_curve_ragged(sc, y_r5, tgt_sched, chunk_rounds=chunk_rounds)
            wp = compute_within_protein_auroc(sc, y_r5, offs, comp_ids, min_pos=1, min_neg=1, n_boot=boot_n, boot_seed=boot_seed)
            diff_pt = wf["total_hits_k20"] - wf_rule_gq5
            bd = boot_r5[m_nm] - boot_r5["rule_gap_Q5"]
            pm = compute_prob_metrics(y_r5, sc, w) if is_prob else None
            ap_v = pm["ap"] if pm else compute_prob_metrics(y_r5, np.clip(sc / max(float(np.max(sc)), 1e-6), 0, 1), w)["ap"]

            gen_rows.append(
                {
                    "direction_tier": dir_tier,
                    "direction": dir_lbl,
                    "source_mode": src_mode,
                    "target_mode": tgt_mode,
                    "selection_target": "r1+r5",
                    "model_role": role_lbl,
                    "model": m_nm,
                    "n_target_proteins": 107,
                    "target_weighted_pos_rate": round(pos_rate_r5, 5),
                    "within_fold_hits_k20": round(wf["total_hits_k20"], 4),
                    "precision_k20": round(wf["precision_k20"], 4),
                    "delta_hits_k20_vs_rule": round(diff_pt, 4) if m_nm != "rule_gap_Q5" else 0.0,
                    "delta_ci95_lo": round(float(np.quantile(bd, 0.025)), 4) if m_nm != "rule_gap_Q5" else 0.0,
                    "delta_ci95_hi": round(float(np.quantile(bd, 0.975)), 4) if m_nm != "rule_gap_Q5" else 0.0,
                    "prob_gt_rule": round(float(np.mean(bd > 0.0)), 4) if m_nm != "rule_gap_Q5" else "",
                    "global_oof_hits_k21": round(float(gs["mean_hits"][21]), 4),
                    "weighted_AP": round(ap_v, 4),
                    "within_prot_AUROC": round(wp["macro_auroc"], 4),
                    "within_prot_AUROC_ci95_lo": round(wp["ci95_lo"], 4),
                    "within_prot_AUROC_ci95_hi": round(wp["ci95_hi"], 4),
                    "mean_pred_prob": round(pm["mean_pred"], 5) if pm else "NA",
                    "cal_bias_pred_minus_pos": round(pm["cal_bias"], 5) if pm else "NA",
                    "weighted_brier": round(pm["brier"], 6) if pm else "NA",
                    "weighted_log_loss": round(pm["log_loss"], 6) if pm else "NA",
                }
            )

    write_csv(tbl_dir / "11_mode_ptm_pae_distribution_shift.csv", dist_shift_rows)
    write_csv(tbl_dir / "11_cross_mode_joint_generalization.csv", gen_rows)
    write_csv(tbl_dir / "11_cross_mode_calibration_bins.csv", cal_bin_rows)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_run_log(
        "run_11_cross_mode_generalization.py",
        f"{sys.executable} scripts/run_11_cross_mode_generalization.py",
        elapsed,
        peak_mb,
    )
    print(f"Task 11 completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")
    print("\n--- Cross-Mode Joint Generalization Summary (r1+far) ---")
    for r in gen_rows:
        if r["selection_target"] == "r1+far" and r["model"] in (
            "rule_D_far_Q_far",
            "transfer_LR_all5",
            "transfer_DeepSets_ens3",
            "inmode_ref_LR_all5",
            "inmode_ref_DeepSets_ens3",
        ):
            print(
                f"  [{r['direction_tier'][:4]}] {r['direction']:26s} | {r['model']:24s} | "
                f"Hits@20={r['within_fold_hits_k20']:6.3f} (Δ={r['delta_hits_k20_vs_rule']:+6.3f} [{r['delta_ci95_lo']:+.2f},{r['delta_ci95_hi']:+.2f}]) | "
                f"AP={r['weighted_AP']:.3f} | wpAUC={r['within_prot_AUROC']:.3f} | Brier={str(r['weighted_brier']):8s} | bias={str(r['cal_bias_pred_minus_pos']):8s}"
            )


if __name__ == "__main__":
    main()
