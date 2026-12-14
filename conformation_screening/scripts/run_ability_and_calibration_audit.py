#!/usr/bin/env python3
"""Section 4: Ability A/B within-protein & within-(protein,condition) permutation tests (200 repeats on
all 10,000 rounds at K=20 and K=50), within-protein macro AUROC (min=1/5/10), and unified 4-model
cross-mode calibration table + detailed afsample2->clustering [0.35, 0.50) bin sample-overlap audit.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.budget_cross_eval import (
    evaluate_within_folds_budget_grid,
    paired_component_bootstrap_multi_k,
    summarize_paired_boot_diff,
)
from src.components_and_distances import assert_split_isolation
from src.models_set import predict_frozen_deepsets
from src.models_tabular import compute_prob_metrics, compute_within_protein_auroc, predict_frozen_lr
from src.runtime import configure_runtime_limits, current_peak_rss_mb
from src.sampling_and_eval import _round_boundary_jitter, exact_random_budget_curve_ragged
from src.schema_unpack import MODES_ALL

OUT_ROOT = CS_ROOT / "results" / "budget_screening"
TBL_DIR = OUT_ROOT / "tables"
OOF_DIR = OUT_ROOT / "oof"
LOG_DIR = OUT_ROOT / "logs"

CAL_BINS = (
    (0.0, 0.05, "[0.00,0.05)"),
    (0.05, 0.10, "[0.05,0.10)"),
    (0.10, 0.20, "[0.10,0.20)"),
    (0.20, 0.35, "[0.20,0.35)"),
    (0.35, 0.50, "[0.35,0.50)"),
    (0.50, 0.70, "[0.50,0.70)"),
    (0.70, 1.000001, "[0.70,1.00]"),
)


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


@njit(cache=True)
def _eval_fold_hits_k20_k50_numba(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    g_fold: np.ndarray,      # [nf, R] int32
    jitter_fold: np.ndarray, # [nf, R] float64
    k1: int,
    k2: int,
) -> tuple[float, float]:
    """Fast exact within-fold mean Hits@k1 and Hits@k2 over all R rounds using partial selection sort."""
    nf, n_r = g_fold.shape
    sum_k1 = 0.0
    sum_k2 = 0.0
    # Insertion sort on nf <= 22 elements is fastest in Numba with zero heap allocations
    s_buf = np.empty(nf, dtype=np.float64)
    j_buf = np.empty(nf, dtype=np.float64)
    y_buf = np.empty(nf, dtype=np.float64)

    for r in range(n_r):
        for i in range(nf):
            gi = g_fold[i, r]
            s_buf[i] = scores_flat[gi]
            j_buf[i] = jitter_fold[i, r]
            y_buf[i] = y_flat[gi]
        # Descending insertion sort by (s_buf, j_buf)
        for i in range(1, nf):
            sv = s_buf[i]
            jv = j_buf[i]
            yv = y_buf[i]
            pos = i - 1
            while pos >= 0 and (s_buf[pos] < sv or (s_buf[pos] == sv and j_buf[pos] < jv)):
                s_buf[pos + 1] = s_buf[pos]
                j_buf[pos + 1] = j_buf[pos]
                y_buf[pos + 1] = y_buf[pos]
                pos -= 1
            s_buf[pos + 1] = sv
            j_buf[pos + 1] = jv
            y_buf[pos + 1] = yv
        h1 = 0.0
        for i in range(k1):
            h1 += y_buf[i]
        h2 = h1
        for i in range(k1, k2):
            h2 += y_buf[i]
        sum_k1 += h1
        sum_k2 += h2
    inv_r = 1.0 / float(n_r)
    return sum_k1 * inv_r, sum_k2 * inv_r


def run_permutation_test_multi_k(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    w_flat: np.ndarray,
    strata_ids: np.ndarray,
    fold_g_list: list[np.ndarray],
    fold_jitter_list: list[np.ndarray],
    n_repeats: int = 200,
    perm_seed: int = 54321,
) -> dict[str, float | int]:
    """Run exact within-stratum score permutation across all 10,000 rounds at K=20 (k=4) & K=50 (k=10)."""
    sc = np.asarray(scores_flat, dtype=np.float64)
    y = np.asarray(y_flat, dtype=np.float64)

    # Audit strata structure
    order_st = np.argsort(strata_ids, kind="mergesort")
    st_sorted = strata_ids[order_st]
    change = np.nonzero(np.diff(st_sorted))[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(st_sorted)]])

    n_strata = len(starts)
    n_singleton = 0
    w_singleton = 0.0
    n_single_class_ge2 = 0
    w_single_class_ge2 = 0.0
    n_const_score_ge2 = 0
    w_const_score_ge2 = 0.0
    n_informative = 0
    w_informative = 0.0
    exchangeable_blocks: list[np.ndarray] = []

    for s_i, e_i in zip(starts, ends):
        idx = order_st[s_i:e_i]
        w_s = float(np.sum(w_flat[idx]))
        if len(idx) == 1:
            n_singleton += 1
            w_singleton += w_s
            continue
        exchangeable_blocks.append(idx)
        ys = y[idx]
        ss = sc[idx]
        is_single_cls = float(np.min(ys)) == float(np.max(ys))
        is_const_sc = float(np.min(ss)) == float(np.max(ss))
        if is_single_cls:
            n_single_class_ge2 += 1
            w_single_class_ge2 += w_s
        if is_const_sc:
            n_const_score_ge2 += 1
            w_const_score_ge2 += w_s
        if (not is_single_cls) and (not is_const_sc):
            n_informative += 1
            w_informative += w_s

    # Original K=20 & K=50
    orig_k20 = 0.0
    orig_k50 = 0.0
    for gf, jf in zip(fold_g_list, fold_jitter_list):
        h1, h2 = _eval_fold_hits_k20_k50_numba(sc, y, gf, jf, 4, 10)
        orig_k20 += h1
        orig_k50 += h2

    # Permute scores inside every multi-row stratum
    rng = np.random.default_rng(int(perm_seed))
    perm_k20 = np.zeros(n_repeats, dtype=np.float64)
    perm_k50 = np.zeros(n_repeats, dtype=np.float64)
    sc_perm = sc.copy()
    for rep in range(n_repeats):
        sc_perm[:] = sc
        for idx in exchangeable_blocks:
            sc_perm[idx] = rng.permutation(sc[idx])
        pk20 = 0.0
        pk50 = 0.0
        for gf, jf in zip(fold_g_list, fold_jitter_list):
            h1, h2 = _eval_fold_hits_k20_k50_numba(sc_perm, y, gf, jf, 4, 10)
            pk20 += h1
            pk50 += h2
        perm_k20[rep] = pk20
        perm_k50[rep] = pk50

    w_tot = float(np.sum(w_flat))
    return {
        "n_strata": n_strata,
        "n_singleton_strata": n_singleton,
        "W_singleton": round(w_singleton, 4),
        "n_single_class_ge2_strata": n_single_class_ge2,
        "W_single_class_ge2": round(w_single_class_ge2, 4),
        "n_const_score_ge2_strata": n_const_score_ge2,
        "W_const_score_ge2": round(w_const_score_ge2, 4),
        "n_informative_exchangeable_strata": n_informative,
        "W_informative_exchangeable": round(w_informative, 4),
        "effective_exchangeable_weight_cov": round(w_informative / w_tot, 6) if w_tot > 0 else float("nan"),
        "orig_hits_k20": round(orig_k20, 4),
        "perm_hits_k20_mean": round(float(np.mean(perm_k20)), 4),
        "perm_hits_k20_std": round(float(np.std(perm_k20)), 4),
        "delta_orig_minus_perm_k20": round(orig_k20 - float(np.mean(perm_k20)), 4),
        "orig_hits_k50": round(orig_k50, 4),
        "perm_hits_k50_mean": round(float(np.mean(perm_k50)), 4),
        "perm_hits_k50_std": round(float(np.std(perm_k50)), 4),
        "delta_orig_minus_perm_k50": round(orig_k50 - float(np.mean(perm_k50)), 4),
    }


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    cfg = json.loads((CS_ROOT / "configs" / "budget_screening_config.json").read_text(encoding="utf-8"))
    cache_dir = CS_ROOT / "results" / "cache"
    n_perm = int(cfg["ability_and_calibration_protocol"]["perm_n_repeats"])
    perm_seed = int(cfg["ability_and_calibration_protocol"]["perm_seed"])
    boot_seed = int(cfg["budget_crossing_protocol"]["bootstrap_seed"])
    n_boot = int(cfg["budget_crossing_protocol"]["bootstrap_primary_B"])
    budget_tie_seed = int(cfg["budget_crossing_protocol"]["budget_tie_seed"])

    perm_rows: list[dict] = []
    wp_auroc_rows: list[dict] = []
    unified_cal_rows: list[dict] = []
    cross_mode_k20_k50_rows: list[dict] = []
    bin_035_050_audit_rows: list[dict] = []
    bin_035_050_overlap_rows: list[dict] = []

    # Cache loaded modes for Part B (cross-mode calibration)
    mode_data_cache: dict[str, dict] = {}

    # === Part A: Ability A/B permutation (200 repeats, all 10,000 rounds, K=20 & K=50) + within-protein AUROC ===
    for mode in MODES_ALL:
        t_m = time.time()
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        ft = np.load(cache_dir / f"features_{mode}_float32.npz", allow_pickle=False)
        sc = np.load(cache_dir / f"schedule_{mode}_int32.npz", allow_pickle=False)
        oof_prev = np.load(cache_dir / f"oof_scores_{mode}_float64.npz", allow_pickle=False)
        oof_nest = np.load(OOF_DIR / f"nested_lr_{mode}_float64.npz", allow_pickle=False)

        uids = d["uniprot_ids"]
        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        conds = d["group_condition"]
        w = d["group_weight"]
        ptm64 = d["ptm64"]
        d_clip64 = d["d_clip64"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        r5 = rank_order[:, 4]
        far = d["far_idx_clip"]
        rows_i = np.arange(len(p_idx))
        g0 = d["G_d000"]
        y5 = d["Y_r5_d000"]
        yf = d["Y_far_clip_d000"]
        comp_ids = d["component_id_per_prot"]
        fold_prim = d["fold_primary_per_prot"]
        sched_global = sc["schedule_global"]

        mode_data_cache[mode] = {
            "d": d, "ft": ft, "sc": sc, "oof_prev": oof_prev, "oof_nest": oof_nest,
        }

        plddt64 = d["plddt64"]
        q5_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, r5]).astype(np.float64)
        gap64 = (plddt64[rows_i, r1] - plddt64[rows_i, r5]).astype(np.float64)
        s5_64 = d_clip64[rows_i, r1, r5] * q5_64
        sf_64 = d_clip64[rows_i, r1, far] * np.minimum(ptm64[rows_i, r1], ptm64[rows_i, far])
        gap_q5 = gap64 * q5_64

        # Pre-compute fold schedule & deterministic jitter once per mode
        fold_g_list = []
        fold_j_list = []
        for fi in range(5):
            p_sub = np.where(fold_prim == fi)[0]
            nf = len(p_sub)
            g_f = sched_global[:, p_sub].T.copy().astype(np.int32)
            j_f = np.empty((nf, 10000), dtype=np.float64)
            for start in range(0, 10000, 500):
                j_f[:, start : start + 500] = _round_boundary_jitter(nf, start, 500, budget_tie_seed, 100 + fi, p_sub)
            fold_g_list.append(g_f)
            fold_j_list.append(j_f)

        # Build integer (protein, condition) stratum IDs
        cond_keys = [f"{int(p_idx[i])}|{conds[i]}" for i in range(len(p_idx))]
        uniq_ck = {k: idx for idx, k in enumerate(sorted(set(cond_keys)))}
        pc_strata = np.array([uniq_ck[k] for k in cond_keys], dtype=np.int64)

        strata_specs = [("within_protein", p_idx.astype(np.int64))]
        if mode != "vanilla":
            strata_specs.append(("within_protein_and_condition", pc_strata))

        models_ab = [
            ("gap_Q5", "Y5", gap_q5, y5),
            ("S5_D5Q5", "Y5", s5_64, y5),
            ("LR_L0_Y5", "Y5", oof_nest["L0_conf_0dist_Y5_raw"], y5),
            ("LR_L1_Y5", "Y5", oof_nest["L1_conf_D5_Y5_raw"], y5),
            ("LR_L2_Y5", "Y5", oof_nest["L2_conf_4anchor_Y5_raw"], y5),
            ("LR_L3_Y5", "Y5", oof_nest["L3_conf_10all_Y5_raw"], y5),
            ("Sf_DfQf", "Yf", sf_64, yf),
            ("LR_L0_Yf", "Yf", oof_nest["L0_conf_0dist_Yf_raw"], yf),
            ("LR_L1_Yf", "Yf", oof_nest["L1_conf_D5_Yf_raw"], yf),
            ("LR_L3_Yf", "Yf", oof_nest["L3_conf_10all_Yf_raw"], yf),
            ("LR_pair", "Yf", oof_prev["LR_pair"], yf),
            ("LR_all5", "Yf", oof_prev["LR_all5"], yf),
            ("DeepSets_ens3", "Yf", oof_prev["DeepSets_ens3"], yf),
        ]

        # Exact analytical random expectation at K=20 & K=50 for Y5 and Yf
        rand_exact = {}
        for t_tag, y_v in (("Y5", y5), ("Yf", yf)):
            r20 = r50 = 0.0
            for fi in range(5):
                p_sub = np.where(fold_prim == fi)[0]
                rc = exact_random_budget_curve_ragged(y_v, offs, p_sub)
                r20 += float(rc[4])
                r50 += float(rc[10])
            rand_exact[t_tag] = (r20, r50)

        # Collect permutation results & residual over baseline
        perm_cache_mode: dict[tuple[str, str], dict] = {}
        for st_name, st_vec in strata_specs:
            for m_nm, t_tag, sc_v, y_v in models_ab:
                res_p = run_permutation_test_multi_k(
                    sc_v, y_v, w, st_vec, fold_g_list, fold_j_list,
                    n_repeats=n_perm, perm_seed=perm_seed,
                )
                perm_cache_mode[(st_name, m_nm)] = res_p

            # Compute residual vs baseline (S5 for Y5, Sf for Yf) and vs analytical random
            for m_nm, t_tag, _, _ in models_ab:
                res_p = perm_cache_mode[(st_name, m_nm)]
                base_nm = "S5_D5Q5" if t_tag == "Y5" else "Sf_DfQf"
                base_p = perm_cache_mode[(st_name, base_nm)]
                r20_ex, r50_ex = rand_exact[t_tag]
                perm_rows.append(
                    {
                        "mode": mode,
                        "stratum_type": st_name,
                        "target_label": t_tag,
                        "method": m_nm,
                        "n_perm_repeats": n_perm,
                        "n_rounds": 10000,
                        **res_p,
                        "perm_residual_minus_random_k20": round(res_p["perm_hits_k20_mean"] - r20_ex, 4),
                        "perm_residual_minus_base_rule_k20": round(
                            res_p["perm_hits_k20_mean"] - base_p["perm_hits_k20_mean"], 4
                        ),
                        "perm_residual_minus_random_k50": round(res_p["perm_hits_k50_mean"] - r50_ex, 4),
                        "perm_residual_minus_base_rule_k50": round(
                            res_p["perm_hits_k50_mean"] - base_p["perm_hits_k50_mean"], 4
                        ),
                        "interpretation_guard": "置换残余仅提示跨蛋白差异，不等同于能力A因果贡献",
                    }
                )

        # Within-protein macro AUROC at min_pos=min_neg in {1, 5, 10}
        for m_nm, t_tag, sc_v, y_v in models_ab:
            for m_min in (1, 5, 10):
                wp = compute_within_protein_auroc(sc_v, y_v, offs, comp_ids, min_pos=m_min, min_neg=m_min, n_boot=2000, boot_seed=boot_seed)
                wp_auroc_rows.append(
                    {
                        "mode": mode,
                        "target_label": t_tag,
                        "method": m_nm,
                        "min_pos_and_neg": m_min,
                        "n_eligible_proteins": wp["n_eligible_proteins"],
                        "n_eligible_components": wp["n_eligible_components"],
                        "n_single_pos_proteins": wp["n_single_pos_proteins"],
                        "macro_auroc": round(wp["macro_auroc"], 4),
                        "ci95_lo": round(wp["ci95_lo"], 4),
                        "ci95_hi": round(wp["ci95_hi"], 4),
                        "pos_cnt_median": wp["pos_cnt_median"],
                        "neg_cnt_median": wp["neg_cnt_median"],
                    }
                )

        print(f"  [{mode}] Ability A/B permutation (200x10000, K=20 & 50) + AUROC done in {time.time() - t_m:.2f}s")

    # Save Part A immediately so outputs are persisted before Part B
    write_csv(TBL_DIR / "ability_AB_permutation_k20_k50.csv", perm_rows)
    write_csv(TBL_DIR / "ability_B_within_protein_auroc_all.csv", wp_auroc_rows)

    # Load pidx_to_pdbs for explicit isolation assertion on cross-mode evaluation
    pidx_to_pdbs = []
    with (CS_ROOT / "configs" / "component_mapping_107_to_103.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pidx_to_pdbs.append(set(tok for tok in r["pdb_4char_set"].split(";") if tok))

    # === Part B: Unified 4-model Cross-Mode Calibration Table & afsample2->clustering [0.35, 0.50) audit ===
    with (cache_dir / "frozen_source_models.pkl").open("rb") as f:
        frozen = pickle.load(f)

    directions = [
        ("primary", "vanilla", "msa_subsampling"),
        ("primary", "vanilla", "clustering"),
        ("primary", "afsample2", "msa_subsampling"),
        ("primary", "afsample2", "clustering"),
        ("supplementary", "vanilla", "afsample2"),
        ("supplementary", "afsample2", "vanilla"),
    ]

    for tier, src_mode, tgt_mode in directions:
        dir_lbl = f"{src_mode}->{tgt_mode}"
        td = mode_data_cache[tgt_mode]["d"]
        tft = mode_data_cache[tgt_mode]["ft"]
        tsc = mode_data_cache[tgt_mode]["sc"]
        toof = mode_data_cache[tgt_mode]["oof_prev"]

        uids = td["uniprot_ids"]
        offs = td["protein_offsets"]
        p_idx = td["protein_idx"]
        w = td["group_weight"]
        g0 = td["G_d000"]
        yf = td["Y_far_clip_d000"]
        comp_ids = td["component_id_per_prot"]
        fold_prim = td["fold_primary_per_prot"]
        sched_global = tsc["schedule_global"]
        rows_i = np.arange(len(p_idx))
        ptm_far = td["ptm64"][rows_i, td["far_idx_clip"]]
        sf_rule = toof["D_far_Q_far"]

        # Predict strictly on unseen target outer fold using frozen source fold models (zero target recalibration!)
        fold_row = fold_prim[p_idx]
        src_bundles = frozen[src_mode]
        tr_lr_all5 = np.zeros(len(yf), dtype=np.float64)
        for fi in range(5):
            te = fold_row == fi
            assert_split_isolation(np.where(fold_prim != fi)[0], np.unique(p_idx[te]), comp_ids, pidx_to_pdbs)
            tr_lr_all5[te] = predict_frozen_lr(src_bundles["LR_all5_far"][fi], tft["X_all5"][te], calibrated=False)

        ds_seed_preds = []
        for sd_k, fold_list in src_bundles["DeepSets_by_seed"].items():
            p_sd = np.zeros(len(yf), dtype=np.float64)
            for fi in range(5):
                te = fold_row == fi
                assert_split_isolation(np.where(fold_prim != fi)[0], np.unique(p_idx[te]), comp_ids, pidx_to_pdbs)
                p_sd[te] = predict_frozen_deepsets(fold_list[fi], tft["node_X"][te], num_threads=1)
            ds_seed_preds.append(p_sd)
        tr_ds_ens3 = np.mean(np.stack(ds_seed_preds, axis=0), axis=0)

        in_lr_all5 = toof["LR_all5"]
        in_ds_ens3 = toof["DeepSets_ens3"]

        # Evaluate K=20 & K=50 + B=10,000 paired CI vs target Sf rule
        four_models = [
            ("transfer_LR_all5", tr_lr_all5),
            ("inmode_ref_LR_all5", in_lr_all5),
            ("transfer_DeepSets_ens3", tr_ds_ens3),
            ("inmode_ref_DeepSets_ens3", in_ds_ens3),
        ]

        g_rule = evaluate_within_folds_budget_grid(sf_rule, yf, g0, ptm_far, offs, fold_prim, sched_global, budget_tie_seed=budget_tie_seed)
        pts_rule = {pt["K"]: pt for pt in g_rule["points"]}

        b_in = {"Sf_rule": (sf_rule, [("Sf_rule", yf)])}
        pts_map_dir = {}
        for m_lbl, p_vec in four_models:
            g_m = evaluate_within_folds_budget_grid(p_vec, yf, g0, ptm_far, offs, fold_prim, sched_global, budget_tie_seed=budget_tie_seed)
            pts_map_dir[m_lbl] = {pt["K"]: pt for pt in g_m["points"]}
            b_in[m_lbl] = (p_vec, [(m_lbl, yf)])

        b_dir = paired_component_bootstrap_multi_k(
            b_in, fold_prim, comp_ids, sched_global,
            k_per_fold_list=[4, 10],
            n_boot=n_boot,
            boot_seed=boot_seed,
            round_start=0,
            round_end=1000,
            budget_tie_seed=budget_tie_seed,
        )

        # Global + per-bin unified rows for all 4 models in this direction
        for m_lbl, p_vec in four_models:
            pm = compute_prob_metrics(yf, p_vec, w)
            wp1 = compute_within_protein_auroc(p_vec, yf, offs, comp_ids, min_pos=1, min_neg=1, n_boot=2000, boot_seed=boot_seed)
            st20 = summarize_paired_boot_diff(
                b_dir[m_lbl][0] - b_dir["Sf_rule"][0],
                pts_map_dir[m_lbl][20]["expected_hits"] - pts_rule[20]["expected_hits"],
            )
            st50 = summarize_paired_boot_diff(
                b_dir[m_lbl][1] - b_dir["Sf_rule"][1],
                pts_map_dir[m_lbl][50]["expected_hits"] - pts_rule[50]["expected_hits"],
            )
            cross_mode_k20_k50_rows.append(
                {
                    "tier": tier,
                    "direction": dir_lbl,
                    "source_mode": src_mode,
                    "target_mode": tgt_mode,
                    "model": m_lbl,
                    "rule_Sf_k20": round(pts_rule[20]["expected_hits"], 4),
                    "model_k20": round(pts_map_dir[m_lbl][20]["expected_hits"], 4),
                    "delta_k20_vs_rule": st20["point_est"],
                    "delta_k20_ci95": f"[{st20['ci95_lo']:+.4f},{st20['ci95_hi']:+.4f}]",
                    "rule_Sf_k50": round(pts_rule[50]["expected_hits"], 4),
                    "model_k50": round(pts_map_dir[m_lbl][50]["expected_hits"], 4),
                    "delta_k50_vs_rule": st50["point_est"],
                    "delta_k50_ci95": f"[{st50['ci95_lo']:+.4f},{st50['ci95_hi']:+.4f}]",
                    "weighted_AP": round(pm["ap"], 4),
                    "weighted_brier": round(pm["brier"], 6),
                    "weighted_log_loss": round(pm["log_loss"], 6),
                    "within_prot_AUROC": round(wp1["macro_auroc"], 4),
                    "global_mean_pred": round(pm["mean_pred"], 5),
                    "global_pos_rate": round(pm["pos_rate"], 5),
                    "global_cal_bias": round(pm["cal_bias"], 5),
                    "G0_and_low_pTM_k20": round(pts_map_dir[m_lbl][20]["expected_G0_and_low_pTM_slots"], 4),
                    "G0_and_low_pTM_k50": round(pts_map_dir[m_lbl][50]["expected_G0_and_low_pTM_slots"], 4),
                }
            )

            # Global row in unified calibration table
            unified_cal_rows.append(
                {
                    "tier": tier,
                    "direction": dir_lbl,
                    "source_mode": src_mode,
                    "target_mode": tgt_mode,
                    "model": m_lbl,
                    "bin_label": "ALL_GLOBAL",
                    "raw_count": int(len(yf)),
                    "W_bin": round(float(np.sum(w)), 4),
                    "W_share": 1.0,
                    "weighted_mean_pred": round(pm["mean_pred"], 5),
                    "weighted_emp_rate": round(pm["pos_rate"], 5),
                    "bias_pred_minus_emp": round(pm["cal_bias"], 5),
                    "weighted_brier": round(pm["brier"], 6),
                }
            )
            # Fixed bins
            w_tot = float(np.sum(w))
            for lo, hi, blbl in CAL_BINS:
                m_bin = (p_vec >= lo) & (p_vec < hi)
                cnt_b = int(np.sum(m_bin))
                wb = float(np.sum(w[m_bin])) if cnt_b > 0 else 0.0
                if cnt_b > 0 and wb > 0:
                    mp = float(np.average(p_vec[m_bin], weights=w[m_bin]))
                    er = float(np.average(yf[m_bin], weights=w[m_bin]))
                    bb = mp - er
                    br = float(np.average((p_vec[m_bin] - yf[m_bin]) ** 2, weights=w[m_bin]))
                else:
                    mp = er = bb = br = float("nan")
                unified_cal_rows.append(
                    {
                        "tier": tier,
                        "direction": dir_lbl,
                        "source_mode": src_mode,
                        "target_mode": tgt_mode,
                        "model": m_lbl,
                        "bin_label": blbl,
                        "raw_count": cnt_b,
                        "W_bin": round(wb, 4),
                        "W_share": round(wb / w_tot, 5),
                        "weighted_mean_pred": round(mp, 5) if np.isfinite(mp) else "NA",
                        "weighted_emp_rate": round(er, 5) if np.isfinite(er) else "NA",
                        "bias_pred_minus_emp": round(bb, 5) if np.isfinite(bb) else "NA",
                        "weighted_brier": round(br, 6) if np.isfinite(br) else "NA",
                    }
                )

        # Special audit of afsample2 -> clustering [0.35, 0.50) bin
        if dir_lbl == "afsample2->clustering":
            bin_masks = {}
            for m_lbl, p_vec in four_models:
                mb = (p_vec >= 0.35) & (p_vec < 0.50)
                bin_masks[m_lbl] = mb
                wb = float(np.sum(w[mb]))
                mp = float(np.average(p_vec[mb], weights=w[mb]))
                er = float(np.average(yf[mb], weights=w[mb]))
                # Per-protein contribution inside this bin
                p_contrib = []
                for pi in range(107):
                    pm_i = mb & (p_idx == pi)
                    if np.any(pm_i):
                        wi = float(np.sum(w[pm_i]))
                        eri = float(np.mean(yf[pm_i]))
                        p_contrib.append((wi, str(uids[pi]), int(np.sum(pm_i)), eri))
                p_contrib.sort(reverse=True)
                top5_str = "; ".join(f"{u}(n={c},W={wi:.3f},pos={er_i:.2f})" for wi, u, c, er_i in p_contrib[:5])
                pm_g = compute_prob_metrics(yf, p_vec, w)
                bin_035_050_audit_rows.append(
                    {
                        "direction": dir_lbl,
                        "bin_label": "[0.35,0.50)",
                        "model": m_lbl,
                        "raw_count": int(np.sum(mb)),
                        "W_bin": round(wb, 4),
                        "W_share": round(wb / 107.0, 5),
                        "n_proteins_in_bin": len(p_contrib),
                        "weighted_mean_pred": round(mp, 5),
                        "weighted_emp_rate": round(er, 5),
                        "bin_bias_pred_minus_emp": round(mp - er, 5),
                        "global_cal_bias": round(pm_g["cal_bias"], 5),
                        "global_brier": round(pm_g["brier"], 6),
                        "top5_proteins_by_weight": top5_str,
                    }
                )

            # Pairwise sample overlap (Jaccard & shared fraction) across the 4 models in [0.35, 0.50)
            m_names = [m for m, _ in four_models]
            for i in range(len(m_names)):
                for j in range(i + 1, len(m_names)):
                    ma, mb = bin_masks[m_names[i]], bin_masks[m_names[j]]
                    inter = int(np.sum(ma & mb))
                    union = int(np.sum(ma | mb))
                    w_inter = float(np.sum(w[ma & mb]))
                    w_union = float(np.sum(w[ma | mb]))
                    bin_035_050_overlap_rows.append(
                        {
                            "direction": dir_lbl,
                            "bin_label": "[0.35,0.50)",
                            "model_A": m_names[i],
                            "model_B": m_names[j],
                            "n_A": int(np.sum(ma)),
                            "n_B": int(np.sum(mb)),
                            "n_intersection": inter,
                            "n_union": union,
                            "jaccard_raw": round(inter / float(union), 4) if union > 0 else 0.0,
                            "jaccard_weighted": round(w_inter / float(w_union), 4) if w_union > 0 else 0.0,
                        }
                    )

    write_csv(TBL_DIR / "ability_AB_permutation_k20_k50.csv", perm_rows)
    write_csv(TBL_DIR / "ability_B_within_protein_auroc_all.csv", wp_auroc_rows)
    write_csv(TBL_DIR / "cross_mode_unified_calibration_table.csv", unified_cal_rows)
    write_csv(TBL_DIR / "cross_mode_ranking_k20_k50_summary.csv", cross_mode_k20_k50_rows)
    write_csv(TBL_DIR / "afsample2_to_clustering_bin_035_050_audit.csv", bin_035_050_audit_rows)
    write_csv(TBL_DIR / "afsample2_to_clustering_bin_035_050_overlap.csv", bin_035_050_overlap_rows)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_bs_log(
        "run_ability_and_calibration_audit.py",
        f"{sys.executable} scripts/run_ability_and_calibration_audit.py",
        elapsed,
        peak_mb,
        note="Ability A/B (200x10000 K=20&50), AUROC min=1/5/10, and unified 4-model calibration completed.",
    )
    print(f"Section 4 ability & calibration audit completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
