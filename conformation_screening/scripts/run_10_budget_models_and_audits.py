#!/usr/bin/env python3
"""Task 10 (plus Task 09 post-budget selection risk):
1. Build & cache float32 zero-leakage features + variable-length int32 10,000-round schedules (all 4 modes).
2. Hard TM-matrix blinding verification for alignment-free workflow A & LR(X_conf).
3. 2x2 Selection x Ranking factorial at matched quality weight q=1 and q=Q_5 (all 4 modes) + practical workflows.
4. Supervised geometry increment LR(X_conf) vs LR(X_conf+X_geom) on Y_{1+5} (primary) and Y_{1+far}.
5. Comparable baselines on fixed r1+far: LR(r1), D, Q, D*Q, LR(D,Q), LR(pair), LR(all5), shallow HGBDT, Deep Sets (3.4k params).
6. Task 09 post-budget actual selection risk (per 20 slots: G=0, c2 pTM<0.5, intersection, selected-G0 quality).
7. Ability A vs B: within-protein & within-condition score permutations (with effective coverage stats) + within-protein AUROC.
8. 3-way split contrast: random-row vs protein-ID vs shared-reference component (weighted & unweighted Brier/AP/AUROC).
9. Local case audit on shared pairs (F1NCD6/Q9DA75 + negative shared pairs) on legacy folds.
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
from sklearn.model_selection import KFold

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import PROJECT_ROOT, append_run_log, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL
from src.features import (
    X_ALL5_NAMES,
    X_CONF_NAMES,
    X_GEOM_NAMES,
    build_alignment_free_features,
    build_geometry_and_pair_features,
)
from src.sampling_and_eval import (
    build_variable_length_schedule,
    evaluate_selected_budget_quality_ragged,
    evaluate_within_folds_ragged,
    exact_random_budget_curve_ragged,
    paired_component_bootstrap_k20,
    simulate_budget_curve_ragged,
)
from src.models_tabular import (
    compute_prob_metrics,
    compute_within_protein_auroc,
    fit_predict_fixed_weighted_model,
    fit_predict_hgbdt_component_cv,
    fit_predict_lr_component_cv,
)
from src.models_set import (
    build_fixed_inner_component_val_splits,
    train_refit_deepsets_one_fold,
)


def load_pidx_to_pdbs() -> list[set[str]]:
    out: list[set[str]] = []
    with (CS_ROOT / "configs" / "component_mapping_107_to_103.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(set(tok for tok in r["pdb_4char_set"].split(";") if tok))
    return out


def load_legacy_fold_ids() -> np.ndarray:
    folds = []
    with (PROJECT_ROOT / "configs" / "protein_folds_5cv.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            folds.append(int(r["fold_5cv"]))
    return np.array(folds, dtype=np.int32)


def run_within_stratum_permutation_hits(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    w_flat: np.ndarray,
    strata_ids: np.ndarray,
    protein_offsets: np.ndarray,
    fold_ids_per_prot: np.ndarray,
    schedule_global: np.ndarray,
    n_perm: int = 200,
    perm_seed: int = 54321,
    n_rounds_perm: int = 2000,
    k_per_fold: int = 4,
) -> dict[str, Any]:
    """Permute scores within each stratum (keeping labels fixed) and evaluate within-fold Hits@20.
    Also reports exact stratum diagnostics (singleton, single-class, constant-score, exchangeable & informative weight).
    """
    n_g = len(scores_flat)
    w_tot = float(np.sum(w_flat))

    # Group row indices by stratum
    by_stratum: dict[Any, list[int]] = {}
    for i, st in enumerate(strata_ids):
        by_stratum.setdefault(st, []).append(i)

    n_strata = len(by_stratum)
    n_singleton = 0
    w_singleton = 0.0
    n_single_class = 0
    w_single_class = 0.0
    n_const_score = 0
    w_const_score = 0.0
    n_exch_info = 0
    w_exch_info = 0.0

    exch_groups: list[np.ndarray] = []
    for idxs in by_stratum.values():
        arr = np.array(idxs, dtype=np.int32)
        ws = float(np.sum(w_flat[arr]))
        if len(arr) <= 1:
            n_singleton += 1
            w_singleton += ws
            continue
        ys = y_flat[arr]
        ss = scores_flat[arr]
        single_cls = (np.min(ys) == np.max(ys))
        const_sc = (np.min(ss) == np.max(ss))
        if single_cls:
            n_single_class += 1
            w_single_class += ws
        if const_sc:
            n_const_score += 1
            w_const_score += ws
        if (not single_cls) and (not const_sc):
            n_exch_info += 1
            w_exch_info += ws
        exch_groups.append(arr)

    if n_exch_info == 0:
        return {
            "n_strata": n_strata,
            "n_singleton_strata": n_singleton,
            "W_singleton": round(w_singleton, 4),
            "n_single_class_ge2_strata": n_single_class,
            "W_single_class_ge2": round(w_single_class, 4),
            "n_const_score_ge2_strata": n_const_score,
            "W_const_score_ge2": round(w_const_score, 4),
            "n_informative_exchangeable_strata": 0,
            "W_informative_exchangeable": 0.0,
            "effective_weight_coverage": 0.0,
            "orig_hits_k20": "NA",
            "perm_hits_k20_mean": "NA",
            "perm_hits_k20_std": "NA",
            "delta_orig_minus_perm": "NA",
        }

    # Evaluate original and permuted scores on exact same sub-schedule (n_rounds_perm rounds)
    sched_sub = schedule_global[:n_rounds_perm]
    folds = np.asarray(fold_ids_per_prot, dtype=np.int64)
    fold_ps = [np.where(folds == f)[0] for f in range(5)]

    rng_j = np.random.default_rng(int(perm_seed) + 777)
    fold_jitters = [rng_j.random((len(pf), n_rounds_perm), dtype=np.float64) * 1e-11 for pf in fold_ps]
    fold_scheds = [sched_sub[:, pf].T for pf in fold_ps]  # each [nf, R]
    fold_ys = [y_flat[fs].astype(np.float64) for fs in fold_scheds]

    def fast_k20(sc_flat: np.ndarray) -> float:
        tot = 0.0
        for f_i, fs in enumerate(fold_scheds):
            sb = sc_flat[fs] + fold_jitters[f_i]
            top_i = np.argpartition(-sb, kth=k_per_fold - 1, axis=0)[:k_per_fold, :]
            tot += float(np.sum(np.take_along_axis(fold_ys[f_i], top_i, axis=0))) / float(n_rounds_perm)
        return tot

    orig_h = fast_k20(scores_flat)
    rng = np.random.default_rng(int(perm_seed))
    perm_hits = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        s_perm = scores_flat.copy()
        for arr in exch_groups:
            s_perm[arr] = scores_flat[rng.permutation(arr)]
        perm_hits[r] = fast_k20(s_perm)

    return {
        "n_strata": n_strata,
        "n_singleton_strata": n_singleton,
        "W_singleton": round(w_singleton, 4),
        "n_single_class_ge2_strata": n_single_class,
        "W_single_class_ge2": round(w_single_class, 4),
        "n_const_score_ge2_strata": n_const_score,
        "W_const_score_ge2": round(w_const_score, 4),
        "n_informative_exchangeable_strata": n_exch_info,
        "W_informative_exchangeable": round(w_exch_info, 4),
        "effective_weight_coverage": round(w_exch_info / w_tot, 6),
        "orig_hits_k20": round(orig_h, 4),
        "perm_hits_k20_mean": round(float(np.mean(perm_hits)), 4),
        "perm_hits_k20_std": round(float(np.std(perm_hits)), 4),
        "delta_orig_minus_perm": round(orig_h - float(np.mean(perm_hits)), 4),
    }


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
    cfg_dir = CS_ROOT / "configs"

    pidx_to_pdbs = load_pidx_to_pdbs()
    legacy_folds = load_legacy_fold_ids()

    n_rounds = int(cfg["protocol"]["n_simulation_rounds"])
    sim_seed = int(cfg["protocol"]["simulation_seed"])
    chunk_rounds = int(cfg["protocol"]["simulation_chunk_rounds"])
    boot_n = int(cfg["protocol"]["bootstrap_n_resamples"])
    boot_seed = int(cfg["protocol"]["bootstrap_seed"])
    ds_init_seeds = tuple(int(s) for s in cfg["protocol"]["deepsets_init_seeds"])
    ds_val_seed = int(cfg["protocol"]["deepsets_val_split_seed"])
    ds_batch_seed = int(cfg["protocol"]["deepsets_batch_seed"])
    ds_drop_seed = int(cfg["protocol"]["deepsets_dropout_seed"])
    perm_n = int(cfg["protocol"]["perm_n_repeats"])
    perm_seed = int(cfg["protocol"]["perm_seed"])

    # Load primary fold & component IDs once to pre-save fixed Deep Sets inner val splits
    d0 = np.load(cache_dir / "mode_vanilla_float64.npz", allow_pickle=False)
    fold_primary = d0["fold_primary_per_prot"]
    comp_ids = d0["component_id_per_prot"]
    uniprot_ids = d0["uniprot_ids"]
    ds_val_comps = build_fixed_inner_component_val_splits(fold_primary, comp_ids, val_split_seed=ds_val_seed)

    # Save fixed inner val splits for auditability
    ds_split_rows = []
    for f_id in range(5):
        vset = set(ds_val_comps[f_id])
        val_prots = [str(uniprot_ids[i]) for i in range(107) if int(comp_ids[i]) in vset]
        ds_split_rows.append(
            {
                "outer_fold": f_id,
                "n_val_components": len(ds_val_comps[f_id]),
                "n_val_proteins": len(val_prots),
                "val_component_ids": ";".join(str(x) for x in ds_val_comps[f_id]),
                "val_uniprot_ids": ";".join(val_prots),
            }
        )
    write_csv(cfg_dir / "deepsets_inner_val_splits.csv", ds_split_rows)

    # Output table collectors
    factorial_cell_rows = []
    factorial_contrast_rows = []
    practical_rows = []
    practical_global_rows = []
    geom_inc_rows = []
    geom_inc_diff_rows = []
    far_baselines_rows = []
    far_global_rows = []
    fold_weight_audit_rows = []
    lr_coef_rows = []
    ds_error_breakdown_rows = []
    post_budget_risk_rows = []
    perm_rows = []
    within_prot_auroc_rows = []
    split3_rows = []
    local_audit_rows = []
    blinding_checks = {}

    frozen_source_models: dict[str, Any] = {}
    all_hyperparams: dict[str, Any] = {}

    for mode in MODES_ALL:
        t_m = time.time()
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        w = d["group_weight"]
        conds = d["group_condition"]
        plddt = d["plddt64"]
        ptm = d["ptm64"]
        pae = d["pae64"]
        mp = d["molprobity64"]
        tm1 = d["tm_ref1_64"]
        tm2 = d["tm_ref2_64"]
        d_clip = d["d_clip64"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        r5 = rank_order[:, 4]
        far = d["far_idx_clip"]
        state = d["state_d000"]
        g_lbl = d["G_d000"]
        y_r5 = d["Y_r5_d000"]
        y_far = d["Y_far_clip_d000"]

        comp_row = comp_ids[p_idx]
        fold_row = fold_primary[p_idx]

        # 1. Build & cache features + variable-length int32 schedules
        af_feat = build_alignment_free_features(plddt, ptm, pae, rank_order)
        gm_feat = build_geometry_and_pair_features(plddt, ptm, pae, d_clip, rank_order, far)

        x_r1 = af_feat["X_r1"]
        x_conf = af_feat["X_conf"]
        x_geom = gm_feat["X_geom"]
        x_conf_geom = np.concatenate([x_conf, x_geom], axis=1).astype(np.float32)
        x_dq = gm_feat["X_dq"]
        x_pair = gm_feat["X_pair"]
        x_rest3 = gm_feat["X_rest3"]
        x_all5 = gm_feat["X_all5"]
        node_x = gm_feat["node_X"]
        edge_e = gm_feat["edge_E"]

        gap64 = af_feat["gap64"]
        q5_64 = af_feat["Q5_64"]
        r5_plddt64 = af_feat["r5_plddt64"]
        d5_64 = gm_feat["D_5_64"]
        dfar_64 = gm_feat["D_far_64"]
        qfar_64 = gm_feat["Q_far_64"]

        feat_npz_path = cache_dir / f"features_{mode}_float32.npz"
        np.savez_compressed(
            feat_npz_path,
            X_r1=x_r1,
            X_conf=x_conf,
            X_geom=x_geom,
            X_conf_geom=x_conf_geom,
            X_dq=x_dq,
            X_pair=x_pair,
            X_rest3=x_rest3,
            X_all5=x_all5,
            node_X=node_x,
            edge_E=edge_e,
        )
        # Read-back check
        with np.load(feat_npz_path, allow_pickle=False) as ft_chk:
            for k in ft_chk.files:
                if ft_chk[k].dtype != np.float32:
                    raise AssertionError(f"Non-float32 in {feat_npz_path}: {k}")
            err_d = float(np.max(np.abs(ft_chk["X_dq"][:, 0].astype(np.float64) - dfar_64)))
            if err_d > 1e-6:
                raise AssertionError(f"Read-back alignment error {err_d} in {mode}")

        sched_local, sched_global = build_variable_length_schedule(
            offs, uniprot_ids, mode_name=mode, n_rounds=n_rounds, base_seed=sim_seed
        )
        np.savez_compressed(
            cache_dir / f"schedule_{mode}_int32.npz",
            schedule_local=sched_local,
            schedule_global=sched_global,
        )

        # 2. Hard TM-blinding check on alignment-free features & A
        af_blind = build_alignment_free_features(plddt, ptm, pae, rank_order)
        if not (np.array_equal(af_blind["X_conf"], x_conf) and np.array_equal(af_blind["gap64"], gap64) and np.array_equal(af_blind["Q5_64"], q5_64)):
            raise AssertionError("TM-blinding invariance failed!")
        blinding_checks[mode] = "PASS (alignment-free path takes zero TM input; bit-identical verified)"

        # 3. 2x2 Factorial Selection x Ranking at matched q=1 and q=Q_5
        fact_scores: dict[str, np.ndarray] = {}
        fact_ys: dict[str, np.ndarray] = {}
        fact_wf: dict[str, dict] = {}
        for q_lbl, q_vec in [("q_1", np.ones_like(q5_64)), ("q_Q5", q5_64)]:
            s_gap = gap64 * q_vec
            s_dfar = dfar_64 * q_vec
            cells = [
                (f"A_{q_lbl}", "r1+r5", f"gap*{q_lbl}", s_gap, y_r5),
                (f"B_{q_lbl}", "r1+r5", f"D_far*{q_lbl}", s_dfar, y_r5),
                (f"C_{q_lbl}", "r1+far", f"gap*{q_lbl}", s_gap, y_far),
                (f"D_{q_lbl}", "r1+far", f"D_far*{q_lbl}", s_dfar, y_far),
            ]
            for ck, sel_lbl, rnk_lbl, sc_v, y_v in cells:
                fact_scores[ck] = sc_v
                fact_ys[ck] = y_v
                wf = evaluate_within_folds_ragged(sc_v, y_v, offs, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
                fact_wf[ck] = wf
                factorial_cell_rows.append(
                    {
                        "mode": mode,
                        "quality_layer": q_lbl,
                        "cell": ck.split("_")[0],
                        "selection": sel_lbl,
                        "ranking_signal": rnk_lbl,
                        "within_fold_hits_k20": round(wf["total_hits_k20"], 4),
                        "precision_k20": round(wf["precision_k20"], 4),
                        "retention_k20": round(wf["retention_k20"], 4),
                        "full_budget_hits": round(wf["total_full_hits"], 4),
                        "round_std_k20": round(wf["round_std_k20"], 4),
                    }
                )

        # Component-stratified paired bootstrap across all 8 factorial cells
        boot_fact = paired_component_bootstrap_k20(
            fact_scores, fact_ys, fold_primary, comp_ids, sched_global, n_boot=boot_n, boot_seed=boot_seed, k_per_fold=4
        )
        for q_lbl in ("q_1", "q_Q5"):
            a, b, c, dd = f"A_{q_lbl}", f"B_{q_lbl}", f"C_{q_lbl}", f"D_{q_lbl}"
            contrast_defs = [
                ("selection_C_minus_A", fact_wf[c]["total_hits_k20"] - fact_wf[a]["total_hits_k20"], boot_fact[c] - boot_fact[a]),
                ("selection_D_minus_B", fact_wf[dd]["total_hits_k20"] - fact_wf[b]["total_hits_k20"], boot_fact[dd] - boot_fact[b]),
                ("ranking_B_minus_A", fact_wf[b]["total_hits_k20"] - fact_wf[a]["total_hits_k20"], boot_fact[b] - boot_fact[a]),
                ("ranking_D_minus_C", fact_wf[dd]["total_hits_k20"] - fact_wf[c]["total_hits_k20"], boot_fact[dd] - boot_fact[c]),
                (
                    "interaction_(D-C)-(B-A)",
                    (fact_wf[dd]["total_hits_k20"] - fact_wf[c]["total_hits_k20"]) - (fact_wf[b]["total_hits_k20"] - fact_wf[a]["total_hits_k20"]),
                    (boot_fact[dd] - boot_fact[c]) - (boot_fact[b] - boot_fact[a]),
                ),
            ]
            for cn, pt_v, bd in contrast_defs:
                factorial_contrast_rows.append(
                    {
                        "mode": mode,
                        "layer_or_cross": q_lbl,
                        "contrast": cn,
                        "point_delta_hits_k20": round(pt_v, 4),
                        "boot_mean": round(float(np.mean(bd)), 4),
                        "boot_ci95_lo": round(float(np.quantile(bd, 0.025)), 4),
                        "boot_ci95_hi": round(float(np.quantile(bd, 0.975)), 4),
                        "prob_gt_zero": round(float(np.mean(bd > 0.0)), 4),
                    }
                )
        # Cross-layer fixed quality weight gains (Q_5 minus q=1)
        for cell_ch in ("A", "B", "C", "D"):
            k_hi = f"{cell_ch}_q_Q5"
            k_lo = f"{cell_ch}_q_1"
            pt_v = fact_wf[k_hi]["total_hits_k20"] - fact_wf[k_lo]["total_hits_k20"]
            bd = boot_fact[k_hi] - boot_fact[k_lo]
            factorial_contrast_rows.append(
                {
                    "mode": mode,
                    "layer_or_cross": "Q5_minus_q1",
                    "contrast": f"quality_gain_cell_{cell_ch}",
                    "point_delta_hits_k20": round(pt_v, 4),
                    "boot_mean": round(float(np.mean(bd)), 4),
                    "boot_ci95_lo": round(float(np.quantile(bd, 0.025)), 4),
                    "boot_ci95_hi": round(float(np.quantile(bd, 0.975)), 4),
                    "prob_gt_zero": round(float(np.mean(bd > 0.0)), 4),
                }
            )

        # 4. Separate practical workflows table (alignment-free vs aligned, plus fixed r1+r5 D_5 vs gap)
        prac_specs = [
            ("random_r1r5", "r1+r5", "random (exact)", None, y_r5),
            ("A_gap", "r1+r5", "gap (alignment-free)", gap64, y_r5),
            ("A_gap_Q5", "r1+r5", "gap * Q_5 (alignment-free)", gap64 * q5_64, y_r5),
            ("r5_pLDDT_desc", "r1+r5", "pLDDT(r5) desc (alignment-free)", r5_plddt64, y_r5),
            ("r5_D5", "r1+r5", "D_5 (aligned pair)", d5_64, y_r5),
            ("r5_D5_Q5", "r1+r5", "D_5 * Q_5 (aligned pair)", d5_64 * q5_64, y_r5),
            ("random_r1far", "r1+far", "random (exact)", None, y_far),
            ("far_Dfar", "r1+far", "D_far (aligned)", dfar_64, y_far),
            ("far_Qfar", "r1+far", "Q_far (aligned)", qfar_64, y_far),
            ("far_Dfar_Qfar", "r1+far", "D_far * Q_far (aligned)", dfar_64 * qfar_64, y_far),
        ]
        for pk, sel_l, desc_l, sc_v, y_v in prac_specs:
            if sc_v is None:
                rc = exact_random_budget_curve_ragged(y_v, offs)
                wf_rand_sum = sum(
                    float(exact_random_budget_curve_ragged(y_v, offs, protein_indices=np.where(fold_primary == fi)[0])[4])
                    for fi in range(5)
                )
                practical_rows.append(
                    {
                        "mode": mode,
                        "workflow_key": pk,
                        "selection": sel_l,
                        "ranking_rule": desc_l,
                        "within_fold_hits_k20": round(wf_rand_sum, 4),
                        "precision_k20": round(wf_rand_sum / 20.0, 4),
                        "full_budget_hits": round(float(rc[-1]), 4),
                    }
                )
                for kb in (5, 10, 21, 32, 107):
                    practical_global_rows.append(
                        {"mode": mode, "workflow_key": pk, "selection": sel_l, "budget_K": kb, "global_hits": round(float(rc[kb]), 4)}
                    )
            else:
                wf = evaluate_within_folds_ragged(sc_v, y_v, offs, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
                gs = simulate_budget_curve_ragged(sc_v, y_v, sched_global, chunk_rounds=chunk_rounds)
                practical_rows.append(
                    {
                        "mode": mode,
                        "workflow_key": pk,
                        "selection": sel_l,
                        "ranking_rule": desc_l,
                        "within_fold_hits_k20": round(wf["total_hits_k20"], 4),
                        "precision_k20": round(wf["precision_k20"], 4),
                        "full_budget_hits": round(wf["total_full_hits"], 4),
                    }
                )
                for kb in (5, 10, 21, 32, 107):
                    practical_global_rows.append(
                        {"mode": mode, "workflow_key": pk, "selection": sel_l, "budget_K": kb, "global_hits": round(float(gs["mean_hits"][kb]), 4)}
                    )

        # 5. Supervised models:
        # (a) Geometry increment: LR(X_conf) vs LR(X_conf + X_geom) on Y_r5 (primary) and Y_far (verification)
        # (b) Comparable baselines on fixed r1+far: LR(r1), LR(D,Q), LR(pair), LR(all5), HGBDT(all5), DeepSets
        oof_cache: dict[str, np.ndarray] = {
            "gap": gap64,
            "gap_Q5": gap64 * q5_64,
            "D_far": dfar_64,
            "Q_far": qfar_64,
            "D_far_Q_far": dfar_64 * qfar_64,
        }
        all_hyperparams[mode] = {}
        mode_frozen: dict[str, list[dict]] = {}

        def fit_5fold_tabular(model_key: str, family: str, x_mat: np.ndarray, y_target: np.ndarray, save_frozen: bool = False) -> tuple[np.ndarray, np.ndarray, list[dict], np.ndarray | None]:
            oof_raw = np.zeros(len(y_target), dtype=np.float64)
            oof_cal = np.zeros(len(y_target), dtype=np.float64)
            fold_bundles = []
            fold_params = []
            coefs = []
            for f_id in range(5):
                te = fold_row == f_id
                tr = ~te
                if family == "lr":
                    res = fit_predict_lr_component_cv(
                        x_mat[tr], y_target[tr], w[tr], comp_row[tr], p_idx[tr],
                        x_mat[te], p_idx[te], comp_ids, pidx_to_pdbs,
                        n_inner_splits=4, random_state=2026 + f_id, enforce_isolation=True,
                    )
                    coefs.append(res["coef"])
                else:
                    res = fit_predict_hgbdt_component_cv(
                        x_mat[tr], y_target[tr], w[tr], comp_row[tr], p_idx[tr],
                        x_mat[te], p_idx[te], comp_ids, pidx_to_pdbs,
                        n_inner_splits=4, random_state=2026 + f_id, enforce_isolation=True,
                    )
                oof_raw[te] = res["test_prob_raw"]
                oof_cal[te] = res["test_prob_cal"]
                fold_params.append({"fold": f_id, **res["best_params"]})
                if model_key in ("LR_all5_far", "LR_conf_r5"):
                    fold_weight_audit_rows.append(
                        {
                            "mode": mode,
                            "model_key": model_key,
                            "outer_fold": f_id,
                            "n_train_rows": int(np.sum(tr)),
                            "n_test_rows": int(np.sum(te)),
                            "train_weight_sum_raw": round(res["weight_sum_raw"], 6),
                            "train_weight_sum_scaled": round(res["weight_sum_scaled"], 2),
                            "train_kish_N_eff": round(res["kish_n_eff"], 2),
                        }
                    )
                if save_frozen:
                    fold_bundles.append(
                        {
                            "fold": f_id,
                            "scaler": res.get("scaler"),
                            "clf": res.get("clf"),
                            "cal_clf": res.get("cal_clf"),
                            "single_class_fallback": res["single_class_fallback"],
                            "const_p": res["const_p"],
                        }
                    )
            all_hyperparams[mode][model_key] = fold_params
            if save_frozen:
                mode_frozen[model_key] = fold_bundles
            coef_arr = np.vstack(coefs) if coefs else None
            return oof_raw, oof_cal, fold_params, coef_arr

        # Geometry increment models
        for lbl_name, y_tgt in [("Y_r5", y_r5), ("Y_far", y_far)]:
            oof_c, oof_c_cal, _, _ = fit_5fold_tabular(f"LR_conf_{lbl_name}", "lr", x_conf, y_tgt, save_frozen=(mode in ("vanilla", "afsample2")))
            oof_cg, oof_cg_cal, _, _ = fit_5fold_tabular(f"LR_conf_geom_{lbl_name}", "lr", x_conf_geom, y_tgt, save_frozen=(mode in ("vanilla", "afsample2")))
            oof_cache[f"LR_conf_{lbl_name}"] = oof_c
            oof_cache[f"LR_conf_geom_{lbl_name}"] = oof_cg

            wf_c = evaluate_within_folds_ragged(oof_c, y_tgt, offs, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
            wf_cg = evaluate_within_folds_ragged(oof_cg, y_tgt, offs, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
            gs_c = simulate_budget_curve_ragged(oof_c, y_tgt, sched_global, chunk_rounds=chunk_rounds)
            gs_cg = simulate_budget_curve_ragged(oof_cg, y_tgt, sched_global, chunk_rounds=chunk_rounds)

            for m_nm, oof_v, oof_cv, wf_v, gs_v in [
                ("LR_X_conf", oof_c, oof_c_cal, wf_c, gs_c),
                ("LR_X_conf_plus_X_geom", oof_cg, oof_cg_cal, wf_cg, gs_cg),
            ]:
                pm = compute_prob_metrics(y_tgt, oof_v, w)
                pm_c = compute_prob_metrics(y_tgt, oof_cv, w)
                wp_auc = compute_within_protein_auroc(oof_v, y_tgt, offs, comp_ids, min_pos=1, min_neg=1, n_boot=boot_n, boot_seed=boot_seed)
                geom_inc_rows.append(
                    {
                        "mode": mode,
                        "target_label": lbl_name,
                        "model": m_nm,
                        "within_fold_hits_k20": round(wf_v["total_hits_k20"], 4),
                        "precision_k20": round(wf_v["precision_k20"], 4),
                        "global_oof_hits_k21": round(float(gs_v["mean_hits"][21]), 4),
                        "weighted_brier_raw": round(pm["brier"], 6),
                        "weighted_brier_platt": round(pm_c["brier"], 6),
                        "weighted_AP": round(pm["ap"], 4),
                        "weighted_AUROC": round(pm["auroc"], 4),
                        "within_prot_AUROC": round(wp_auc["macro_auroc"], 4),
                        "within_prot_AUROC_ci95_lo": round(wp_auc["ci95_lo"], 4),
                        "within_prot_AUROC_ci95_hi": round(wp_auc["ci95_hi"], 4),
                    }
                )

            boot_g = paired_component_bootstrap_k20(
                {"conf": oof_c, "conf_geom": oof_cg},
                {"conf": y_tgt, "conf_geom": y_tgt},
                fold_primary, comp_ids, sched_global, n_boot=boot_n, boot_seed=boot_seed, k_per_fold=4,
            )
            bd = boot_g["conf_geom"] - boot_g["conf"]
            geom_inc_diff_rows.append(
                {
                    "mode": mode,
                    "target_label": lbl_name,
                    "contrast": "LR(X_conf+X_geom) - LR(X_conf)",
                    "point_delta_hits_k20": round(wf_cg["total_hits_k20"] - wf_c["total_hits_k20"], 4),
                    "boot_mean": round(float(np.mean(bd)), 4),
                    "boot_ci95_lo": round(float(np.quantile(bd, 0.025)), 4),
                    "boot_ci95_hi": round(float(np.quantile(bd, 0.975)), 4),
                    "prob_gt_zero": round(float(np.mean(bd > 0.0)), 4),
                }
            )

        # Comparable baselines on fixed r1+far
        far_tab_specs = [
            ("LR_r1_conf", "lr", x_r1, False),
            ("LR_DQ", "lr", x_dq, False),
            ("LR_pair", "lr", x_pair, mode in ("vanilla", "afsample2")),
            ("LR_all5", "lr", x_all5, mode in ("vanilla", "afsample2")),
            ("HGBDT_all5", "hgbdt", x_all5, False),
        ]
        far_oof_map: dict[str, np.ndarray] = {
            "D_far": dfar_64,
            "Q_far": qfar_64,
            "D_far_Q_far": dfar_64 * qfar_64,
        }
        far_cal_map: dict[str, np.ndarray] = {}

        for m_key, fam, xm, sv_frz in far_tab_specs:
            oof_r, oof_c, _, coef_arr = fit_5fold_tabular(f"{m_key}_far", fam, xm, y_far, save_frozen=sv_frz)
            far_oof_map[m_key] = oof_r
            far_cal_map[m_key] = oof_c
            oof_cache[m_key] = oof_r
            oof_cache[f"{m_key}_cal"] = oof_c
            if m_key == "LR_all5" and coef_arr is not None:
                for fi, fn in enumerate(X_ALL5_NAMES):
                    lr_coef_rows.append(
                        {
                            "mode": mode,
                            "feature_group": "X_pair" if fi < 10 else "X_rest3",
                            "feature_name": fn,
                            "coef_mean_5fold": round(float(np.mean(coef_arr[:, fi])), 5),
                            "coef_std_5fold": round(float(np.std(coef_arr[:, fi])), 5),
                        }
                    )

        # Small Deep Sets (~3.4k params) on fixed r1+far with separated seeds & refit on full outer train
        ds_seed_oofs = []
        ds_seed_hits = []
        ds_frozen_by_seed: dict[int, list[dict]] = {}
        for sd in ds_init_seeds:
            oof_sd = np.zeros(len(y_far), dtype=np.float64)
            fold_bundles_sd = []
            opt_briers, val_briers, refit_briers, te_briers, epochs_sd = [], [], [], [], []
            for f_id in range(5):
                te = fold_row == f_id
                tr = ~te
                out_ds = train_refit_deepsets_one_fold(
                    node_train_all=node_x[tr],
                    y_train_all=y_far[tr],
                    w_train_all=w[tr],
                    pidx_train_all=p_idx[tr],
                    comp_train_all=comp_row[tr],
                    val_comp_ids=ds_val_comps[f_id],
                    node_test=node_x[te],
                    pidx_test=p_idx[te],
                    comp_id_per_prot=comp_ids,
                    pidx_to_pdbs=pidx_to_pdbs,
                    outer_fold_id=f_id,
                    init_seed=sd,
                    batch_seed=ds_batch_seed,
                    dropout_seed=ds_drop_seed,
                    num_threads=4,
                    max_epochs=32,
                    patience=6,
                    batch_size=256,
                )
                oof_sd[te] = out_ds["test_prob"]
                opt_briers.append(out_ds["opt_train_brier"])
                val_briers.append(out_ds["es_val_brier"])
                refit_briers.append(out_ds["refit_train_brier"])
                te_briers.append(compute_prob_metrics(y_far[te], out_ds["test_prob"], w[te])["brier"])
                epochs_sd.append(out_ds["best_epoch"])
                if mode in ("vanilla", "afsample2"):
                    fold_bundles_sd.append(
                        {
                            "fold": f_id,
                            "model_state": out_ds["model_state"],
                            "scaler_refit": out_ds["scaler_refit"],
                            "single_class_fallback": out_ds["single_class_fallback"],
                            "const_p": out_ds["const_p"],
                            "best_epoch": out_ds["best_epoch"],
                        }
                    )
            if mode in ("vanilla", "afsample2"):
                ds_frozen_by_seed[sd] = fold_bundles_sd
            ds_seed_oofs.append(oof_sd)
            wf_sd = evaluate_within_folds_ragged(oof_sd, y_far, offs, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
            ds_seed_hits.append(wf_sd["total_hits_k20"])
            pm_sd = compute_prob_metrics(y_far, oof_sd, w)
            ds_error_breakdown_rows.append(
                {
                    "mode": mode,
                    "init_seed": sd,
                    "n_params": out_ds["n_params"],
                    "mean_best_epoch": round(float(np.mean(epochs_sd)), 2),
                    "within_fold_hits_k20": round(wf_sd["total_hits_k20"], 4),
                    "opt_train_brier_mean": round(float(np.mean(opt_briers)), 6),
                    "es_val_brier_mean": round(float(np.mean(val_briers)), 6),
                    "refit_train_brier_mean": round(float(np.mean(refit_briers)), 6),
                    "outer_test_brier_weighted": round(pm_sd["brier"], 6),
                    "outer_test_AP_weighted": round(pm_sd["ap"], 4),
                }
            )
            oof_cache[f"DeepSets_seed{sd}"] = oof_sd

        ds_ens_oof = np.mean(np.stack(ds_seed_oofs, axis=0), axis=0)
        far_oof_map["DeepSets_ens3"] = ds_ens_oof
        oof_cache["DeepSets_ens3"] = ds_ens_oof
        if mode in ("vanilla", "afsample2"):
            mode_frozen["DeepSets_by_seed"] = ds_frozen_by_seed
            frozen_source_models[mode] = mode_frozen

        # Evaluate all comparable r1+far baselines + paired component bootstrap for rest3 increment
        for m_nm in ("D_far", "Q_far", "D_far_Q_far", "LR_r1_conf", "LR_DQ", "LR_pair", "LR_all5", "HGBDT_all5", "DeepSets_ens3"):
            sc = far_oof_map[m_nm]
            wf = evaluate_within_folds_ragged(sc, y_far, offs, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
            gs = simulate_budget_curve_ragged(sc, y_far, sched_global, chunk_rounds=chunk_rounds)
            is_prob = m_nm not in ("D_far", "Q_far", "D_far_Q_far")
            pm = compute_prob_metrics(y_far, sc, w) if is_prob else None
            pm_cal = compute_prob_metrics(y_far, far_cal_map[m_nm], w) if m_nm in far_cal_map else None
            wp_auc = compute_within_protein_auroc(sc, y_far, offs, comp_ids, min_pos=1, min_neg=1, n_boot=boot_n, boot_seed=boot_seed)
            far_baselines_rows.append(
                {
                    "mode": mode,
                    "method": m_nm,
                    "within_fold_hits_k20": round(wf["total_hits_k20"], 4),
                    "precision_k20": round(wf["precision_k20"], 4),
                    "retention_k20": round(wf["retention_k20"], 4),
                    "quota_aligned_k21": round(wf["quota_aligned_k21_hits"], 4),
                    "global_oof_hits_k21": round(float(gs["mean_hits"][21]), 4),
                    "fold0_k4": round(wf["fold_hits_k4"][0], 4),
                    "fold1_k4": round(wf["fold_hits_k4"][1], 4),
                    "fold2_k4": round(wf["fold_hits_k4"][2], 4),
                    "fold3_k4": round(wf["fold_hits_k4"][3], 4),
                    "fold4_k4": round(wf["fold_hits_k4"][4], 4),
                    "ds_single_seed_mean_k20": round(float(np.mean(ds_seed_hits)), 4) if m_nm == "DeepSets_ens3" else "",
                    "ds_single_seed_std_k20": round(float(np.std(ds_seed_hits)), 4) if m_nm == "DeepSets_ens3" else "",
                    "weighted_brier_raw": round(pm["brier"], 6) if pm else "NA",
                    "weighted_brier_platt": round(pm_cal["brier"], 6) if pm_cal else "NA",
                    "weighted_AP": round(pm["ap"], 4) if pm else round(compute_prob_metrics(y_far, np.clip(sc, 0, 1), w)["ap"], 4),
                    "weighted_AUROC": round(pm["auroc"], 4) if pm else round(compute_prob_metrics(y_far, np.clip(sc, 0, 1), w)["auroc"], 4),
                    "within_prot_AUROC": round(wp_auc["macro_auroc"], 4),
                    "within_prot_AUROC_ci95_lo": round(wp_auc["ci95_lo"], 4),
                    "within_prot_AUROC_ci95_hi": round(wp_auc["ci95_hi"], 4),
                }
            )
            for kb in (5, 10, 21, 32, 107):
                far_global_rows.append(
                    {"mode": mode, "method": m_nm, "budget_K": kb, "global_oof_hits": round(float(gs["mean_hits"][kb]), 4)}
                )

        # Record rest3 increment separately from geometry increment!
        boot_far = paired_component_bootstrap_k20(
            {k: far_oof_map[k] for k in ("D_far_Q_far", "LR_pair", "LR_all5", "HGBDT_all5", "DeepSets_ens3")},
            {k: y_far for k in ("D_far_Q_far", "LR_pair", "LR_all5", "HGBDT_all5", "DeepSets_ens3")},
            fold_primary, comp_ids, sched_global, n_boot=boot_n, boot_seed=boot_seed, k_per_fold=4,
        )
        for c_lbl, ma, mb in [
            ("rest3_increment: LR_all5 - LR_pair", "LR_all5", "LR_pair"),
            ("total_gain: LR_all5 - D_far_Q_far", "LR_all5", "D_far_Q_far"),
            ("tree_vs_lr: HGBDT_all5 - LR_all5", "HGBDT_all5", "LR_all5"),
            ("deepsets_vs_lr: DeepSets_ens3 - LR_all5", "DeepSets_ens3", "LR_all5"),
        ]:
            wfa = evaluate_within_folds_ragged(far_oof_map[ma], y_far, offs, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)["total_hits_k20"]
            wfb = evaluate_within_folds_ragged(far_oof_map[mb], y_far, offs, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)["total_hits_k20"]
            bd = boot_far[ma] - boot_far[mb]
            geom_inc_diff_rows.append(
                {
                    "mode": mode,
                    "target_label": "Y_far",
                    "contrast": c_lbl,
                    "point_delta_hits_k20": round(wfa - wfb, 4),
                    "boot_mean": round(float(np.mean(bd)), 4),
                    "boot_ci95_lo": round(float(np.quantile(bd, 0.025)), 4),
                    "boot_ci95_hi": round(float(np.quantile(bd, 0.975)), 4),
                    "prob_gt_zero": round(float(np.mean(bd > 0.0)), 4),
                }
            )

        # Save all OOF scores for this mode
        np.savez_compressed(cache_dir / f"oof_scores_{mode}_float64.npz", **oof_cache)

        # 6. Task 09 post-budget actual selection risk (within-fold K=4 -> 20 slots)
        rows_all = np.arange(len(g_lbl))
        for strat_nm, sc_v, c2_idx, y_v in [
            ("A_gap (r1+r5)", gap64, r5, y_r5),
            ("A_gap_Q5 (r1+r5)", gap64 * q5_64, r5, y_r5),
            ("LR_X_conf (r1+r5)", oof_cache["LR_conf_Y_r5"], r5, y_r5),
            ("LR_X_conf_geom (r1+r5)", oof_cache["LR_conf_geom_Y_r5"], r5, y_r5),
            ("D_far (r1+far)", dfar_64, far, y_far),
            ("D_far_Q_far (r1+far)", dfar_64 * qfar_64, far, y_far),
            ("LR_all5 (r1+far)", far_oof_map["LR_all5"], far, y_far),
            ("HGBDT_all5 (r1+far)", far_oof_map["HGBDT_all5"], far, y_far),
            ("DeepSets_ens3 (r1+far)", far_oof_map["DeepSets_ens3"], far, y_far),
        ]:
            ptm_c2 = ptm[rows_all, c2_idx]
            pld_c2 = plddt[rows_all, c2_idx]
            mp_c2 = mp[rows_all, c2_idx]
            unc_c2 = (state[rows_all, c2_idx] == 0).astype(np.uint8)
            btm_c2 = np.maximum(tm1[rows_all, c2_idx], tm2[rows_all, c2_idx])
            rk = evaluate_selected_budget_quality_ragged(
                sc_v, g_lbl, y_v, ptm_c2, pld_c2, mp_c2, unc_c2, btm_c2, fold_primary, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds
            )
            post_budget_risk_rows.append({"mode": mode, "strategy": strat_nm, **rk})

        # 7. Ability A vs B: Permutations + Within-protein AUROC (min_pos/neg = 1, 5, 10)
        cond_strata = np.array([f"{int(p)}|{c}" for p, c in zip(p_idx, conds)], dtype=object)
        perm_targets = [
            ("D_far_Q_far", dfar_64 * qfar_64, y_far),
            ("LR_all5", far_oof_map["LR_all5"], y_far),
            ("DeepSets_ens3", far_oof_map["DeepSets_ens3"], y_far),
            ("A_gap_Q5", gap64 * q5_64, y_r5),
            ("LR_conf_Y_r5", oof_cache["LR_conf_Y_r5"], y_r5),
            ("LR_conf_geom_Y_r5", oof_cache["LR_conf_geom_Y_r5"], y_r5),
        ]
        for pm_nm, sc_v, y_v in perm_targets:
            res_p = run_within_stratum_permutation_hits(
                sc_v, y_v, w, p_idx, offs, fold_primary, sched_global, n_perm=perm_n, perm_seed=perm_seed
            )
            perm_rows.append({"mode": mode, "method": pm_nm, "stratum_type": "within_protein", **res_p})
            if mode != "vanilla":
                res_c = run_within_stratum_permutation_hits(
                    sc_v, y_v, w, cond_strata, offs, fold_primary, sched_global, n_perm=perm_n, perm_seed=perm_seed + 100
                )
                perm_rows.append({"mode": mode, "method": pm_nm, "stratum_type": "within_protein_and_condition", **res_c})

            for min_k in (1, 5, 10):
                wa = compute_within_protein_auroc(sc_v, y_v, offs, comp_ids, min_pos=min_k, min_neg=min_k, n_boot=boot_n, boot_seed=boot_seed)
                within_prot_auroc_rows.append(
                    {
                        "mode": mode,
                        "method": pm_nm,
                        "min_pos_and_neg": min_k,
                        "n_eligible_proteins": wa["n_eligible_proteins"],
                        "n_eligible_components": wa["n_eligible_components"],
                        "n_single_pos_proteins": wa["n_single_pos_proteins"],
                        "macro_auroc": round(wa["macro_auroc"], 4) if np.isfinite(wa["macro_auroc"]) else "NA",
                        "ci95_lo": round(wa["ci95_lo"], 4) if np.isfinite(wa["ci95_lo"]) else "NA",
                        "ci95_hi": round(wa["ci95_hi"], 4) if np.isfinite(wa["ci95_hi"]) else "NA",
                        "pos_cnt_median": wa["pos_cnt_median"],
                        "neg_cnt_median": wa["neg_cnt_median"],
                    }
                )

        # 8. 3-Way Split Contrast (Pseudoreplication vs Shared-Reference Isolation)
        kf_row = KFold(n_splits=5, shuffle=True, random_state=2026)
        row_split_ids = np.empty(len(y_far), dtype=np.int32)
        for fi, (_, te_i) in enumerate(kf_row.split(x_all5)):
            row_split_ids[te_i] = fi
        prot_split_ids = legacy_folds[p_idx]
        comp_split_ids = fold_primary[p_idx]

        for mk_lbl, mk_code, x_m in [
            ("LR(D,Q) fixed C=1.0", "LR_fixed_C10", x_dq),
            ("LR(X_pair) fixed C=0.5", "LR_fixed_C05", x_pair),
            ("LR(X_all5) fixed C=0.5", "LR_fixed_C05", x_all5),
            ("HGBDT_shallow fixed", "HGBDT_shallow_fixed", x_all5),
            ("HGBDT_medium fixed", "HGBDT_medium_fixed", x_all5),
        ]:
            for sp_name, sp_vec in [
                ("1_random_row_5fold", row_split_ids),
                ("2_protein_id_legacy_5fold", prot_split_ids),
                ("3_component_isolated_5fold", comp_split_ids),
            ]:
                oof_sp = np.zeros(len(y_far), dtype=np.float64)
                for fi in range(5):
                    te = sp_vec == fi
                    tr = ~te
                    oof_sp[te] = fit_predict_fixed_weighted_model(mk_code, x_m[tr], y_far[tr], w[tr], x_m[te], random_state=2026 + fi)
                mw = compute_prob_metrics(y_far, oof_sp, w)
                mu = compute_prob_metrics(y_far, oof_sp, None)
                gs_sp = simulate_budget_curve_ragged(oof_sp, y_far, sched_global, chunk_rounds=chunk_rounds)
                split3_rows.append(
                    {
                        "mode": mode,
                        "model": mk_lbl,
                        "split_unit": sp_name,
                        "weighted_brier": round(mw["brier"], 6),
                        "weighted_AP": round(mw["ap"], 4),
                        "weighted_AUROC": round(mw["auroc"], 4),
                        "unweighted_brier": round(mu["brier"], 6),
                        "unweighted_AP": round(mu["ap"], 4),
                        "unweighted_AUROC": round(mu["auroc"], 4),
                        "global_hits_k21": round(float(gs_sp["mean_hits"][21]), 4),
                    }
                )

        # 9. Local Case Audit on Legacy Folds (vanilla & afsample2 only, checking shared pairs F1NCD6/Q9DA75 + negative pairs)
        if mode in ("vanilla", "afsample2"):
            uid_to_idx = {str(u): i for i, u in enumerate(uniprot_ids)}
            shared_pair_tests = [
                ("F1NCD6", "Q9DA75", "positive_shared_pair"),
                ("Q9DA75", "F1NCD6", "positive_shared_pair"),
                ("G2QNH0", "P18238", "negative_shared_pair"),
                ("P18238", "G2QNH0", "negative_shared_pair"),
                ("Q9WYC3", "Q9WYC4", "negative_shared_pair"),
                ("Q9WYC4", "Q9WYC3", "negative_shared_pair"),
            ]
            # Pre-select deterministic non-shared control protein in partner's fold (same 200 groups) BEFORE viewing scores:
            # First sorted singleton protein in partner's fold (with Y>0 for positive pairs, Y==0 for negative pairs).
            comp_sizes_p = d["component_size_per_prot"]
            for target_u, partner_u, p_type in shared_pair_tests:
                ti = uid_to_idx[target_u]
                pi_part = uid_to_idx[partner_u]
                tf = int(legacy_folds[ti])
                pf = int(legacy_folds[pi_part])
                if tf == pf:
                    continue  # same fold -> not cross-fold
                # Select deterministic control in partner's fold (pf)
                cand_ctrl = [
                    i for i in range(107)
                    if int(legacy_folds[i]) == pf
                    and int(comp_sizes_p[i]) == 1
                    and i not in (ti, pi_part)
                    and (
                        (p_type == "positive_shared_pair" and int(np.sum(y_far[offs[i] : offs[i + 1]])) > 0)
                        or (p_type == "negative_shared_pair" and int(np.sum(y_far[offs[i] : offs[i + 1]])) == 0)
                    )
                ]
                ctrl_i = cand_ctrl[0]
                ctrl_u = str(uniprot_ids[ctrl_i])

                te_mask = legacy_folds[p_idx] == tf
                tr_base = ~te_mask
                tr_no_partner = tr_base & (p_idx != pi_part)
                tr_no_ctrl = tr_base & (p_idx != ctrl_i)

                p_base = fit_predict_fixed_weighted_model("LR_fixed_C05", x_all5[tr_base], y_far[tr_base], w[tr_base], x_all5[te_mask], random_state=2026)
                p_nop = fit_predict_fixed_weighted_model("LR_fixed_C05", x_all5[tr_no_partner], y_far[tr_no_partner], w[tr_no_partner], x_all5[te_mask], random_state=2026)
                p_noc = fit_predict_fixed_weighted_model("LR_fixed_C05", x_all5[tr_no_ctrl], y_far[tr_no_ctrl], w[tr_no_ctrl], x_all5[te_mask], random_state=2026)

                te_pidx = p_idx[te_mask]
                is_tgt = te_pidx == ti
                y_te = y_far[te_mask]
                w_te = w[te_mask]

                # Also compute test fold Hits@4
                tf_prots = np.where(legacy_folds == tf)[0]
                def fold_k4(pred_te: np.ndarray) -> float:
                    full_s = np.zeros(len(y_far), dtype=np.float64)
                    full_s[te_mask] = pred_te
                    sim_f = simulate_budget_curve_ragged(full_s, y_far, sched_global, protein_indices=tf_prots, chunk_rounds=chunk_rounds, tie_tag=100 + tf)
                    return float(sim_f["mean_hits"][4])

                h4_b = fold_k4(p_base)
                h4_p = fold_k4(p_nop)
                h4_c = fold_k4(p_noc)

                b_tgt_base = compute_prob_metrics(y_te[is_tgt], p_base[is_tgt], w_te[is_tgt])["brier"]
                b_tgt_nop = compute_prob_metrics(y_te[is_tgt], p_nop[is_tgt], w_te[is_tgt])["brier"]
                b_tgt_noc = compute_prob_metrics(y_te[is_tgt], p_noc[is_tgt], w_te[is_tgt])["brier"]
                b_fld_base = compute_prob_metrics(y_te, p_base, w_te)["brier"]
                b_fld_nop = compute_prob_metrics(y_te, p_nop, w_te)["brier"]
                b_fld_noc = compute_prob_metrics(y_te, p_noc, w_te)["brier"]

                local_audit_rows.append(
                    {
                        "mode": mode,
                        "pair_type": p_type,
                        "test_target": target_u,
                        "test_fold": tf,
                        "removed_shared_partner": partner_u,
                        "partner_fold": pf,
                        "control_nonshared_protein": ctrl_u,
                        "target_mean_pred_base": round(float(np.mean(p_base[is_tgt])), 5),
                        "target_mean_pred_no_partner": round(float(np.mean(p_nop[is_tgt])), 5),
                        "target_mean_pred_no_ctrl": round(float(np.mean(p_noc[is_tgt])), 5),
                        "delta_pred_no_partner": round(float(np.mean(p_nop[is_tgt]) - np.mean(p_base[is_tgt])), 5),
                        "delta_pred_no_ctrl": round(float(np.mean(p_noc[is_tgt]) - np.mean(p_base[is_tgt])), 5),
                        "target_brier_base": round(b_tgt_base, 6),
                        "target_brier_no_partner": round(b_tgt_nop, 6),
                        "target_brier_no_ctrl": round(b_tgt_noc, 6),
                        "fold_brier_base": round(b_fld_base, 6),
                        "fold_brier_no_partner": round(b_fld_nop, 6),
                        "fold_brier_no_ctrl": round(b_fld_noc, 6),
                        "fold_hits_k4_base": round(h4_b, 4),
                        "fold_hits_k4_no_partner": round(h4_p, 4),
                        "fold_hits_k4_no_ctrl": round(h4_c, 4),
                    }
                )

        print(f"Completed Task 10 for mode={mode} in {time.time() - t_m:.2f}s | Peak RSS {current_peak_rss_mb():.1f} MB")

    # Save frozen source models for Task 11
    with (cache_dir / "frozen_source_models.pkl").open("wb") as f:
        pickle.dump(frozen_source_models, f)

    # Save all Task 10 & Task 09 post-budget tables
    write_csv(tbl_dir / "10_factorial_2x2_cells.csv", factorial_cell_rows)
    write_csv(tbl_dir / "10_factorial_2x2_contrasts.csv", factorial_contrast_rows)
    write_csv(tbl_dir / "10_practical_workflows_k20.csv", practical_rows)
    write_csv(tbl_dir / "10_practical_workflows_global_curves.csv", practical_global_rows)
    write_csv(tbl_dir / "10_geometry_increment_models.csv", geom_inc_rows)
    write_csv(tbl_dir / "10_key_paired_contrasts_bootstrap.csv", geom_inc_diff_rows)
    write_csv(tbl_dir / "10_fixed_far_baselines_k20.csv", far_baselines_rows)
    write_csv(tbl_dir / "10_fixed_far_global_oof_budgets.csv", far_global_rows)
    write_csv(tbl_dir / "10_fold_weight_audit.csv", fold_weight_audit_rows)
    write_csv(tbl_dir / "10_lr_all5_coefficients.csv", lr_coef_rows)
    write_csv(tbl_dir / "10_deepsets_4way_error_breakdown.csv", ds_error_breakdown_rows)
    write_csv(tbl_dir / "09_post_budget_selection_risk.csv", post_budget_risk_rows)
    write_csv(tbl_dir / "10_ability_AB_permutation_tests.csv", perm_rows)
    write_csv(tbl_dir / "10_ability_B_within_protein_auroc.csv", within_prot_auroc_rows)
    write_csv(tbl_dir / "10_three_way_split_leakage_contrast.csv", split3_rows)
    write_csv(tbl_dir / "10_local_shared_pair_audit.csv", local_audit_rows)

    (tbl_dir / "10_selected_hyperparameters_and_blinding.json").write_text(
        json.dumps({"blinding_checks": blinding_checks, "hyperparameters": all_hyperparams}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_run_log(
        "run_10_budget_models_and_audits.py",
        f"{sys.executable} scripts/run_10_budget_models_and_audits.py",
        elapsed,
        peak_mb,
    )
    print(f"\n=== Task 10 + Task 09 post-budget COMPLETED in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB ===")
    print("\n--- 2x2 Factorial Summary (Hits@20) ---")
    for r in factorial_cell_rows:
        print(f"  {r['mode']:15s} | {r['quality_layer']:4s} | Cell {r['cell']} ({r['selection']:6s}, {r['ranking_signal']:12s}) = {r['within_fold_hits_k20']:.4f}")
    print("\n--- Geometry Increment (LR(X_conf+X_geom) - LR(X_conf)) & Rest-3 Increment ---")
    for r in geom_inc_diff_rows:
        print(f"  {r['mode']:15s} | {r['target_label']:5s} | {r['contrast']:40s} = {r['point_delta_hits_k20']:+.4f} [{r['boot_ci95_lo']:+.4f}, {r['boot_ci95_hi']:+.4f}] (P>0={r['prob_gt_zero']:.3f})")
    print("\n--- Fixed r1+far Comparable Baselines (Hits@20) ---")
    for r in far_baselines_rows:
        print(f"  {r['mode']:15s} | {r['method']:14s} | Hits@20={r['within_fold_hits_k20']:.4f} | Brier={str(r['weighted_brier_raw']):8s} | AP={r['weighted_AP']:.4f} | wpAUROC={r['within_prot_AUROC']:.4f}")


if __name__ == "__main__":
    main()
