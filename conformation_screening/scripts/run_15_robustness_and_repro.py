#!/usr/bin/env python3
"""Task 15 Core Checks:
1. Variable-length int32 balanced sampler verification (200, 853, 915 & index > 255) + analytical vs simulated random check.
2. Separate tie-break seed sensitivity: (a) selection tie seeds (5 seeds), (b) budget boundary tie seeds (5 seeds).
3. Distance clipping (D_raw vs D_clip) retrain comparison under fixed tie-order & fixed component folds.
4. Fold-scheme & alternate-split retrain comparison (primary component seed=2026 vs alt component seed=2027 vs legacy protein split).
5. Margin threshold sensitivity delta in {0.0, 0.02, 0.05} across all 4 modes (full retrain).
6. Leave-one-doubleton-component-out sensitivity (separately dropping each of the 4 shared-PDB doubletons).
7. Core invariance assertions: K=0 -> 0 hits, monotonic curves, full-budget convergence on fixed pairs.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import PROJECT_ROOT, append_run_log, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL, canonical_candidate_id, canonical_tie_priority
from src.components_and_distances import compute_rank_orders_and_far, evaluate_pair_y
from src.features import build_geometry_and_pair_features
from src.models_tabular import (
    compute_prob_metrics,
    fit_predict_hgbdt_component_cv,
    fit_predict_lr_component_cv,
)
from src.sampling_and_eval import (
    evaluate_within_folds_ragged,
    exact_random_budget_curve_ragged,
    simulate_budget_curve_ragged,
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


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fit_5fold_tabular_generic(
    family: str,
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    w: np.ndarray,
    p_idx: np.ndarray,
    fold_ids_per_prot: np.ndarray,
    comp_ids_per_prot: np.ndarray,
    pidx_to_pdbs: list[set[str]],
    seed: int = 2026,
    enforce_isolation: bool = True,
) -> np.ndarray:
    oof = np.zeros(len(y_mat), dtype=np.float64)
    fold_row = fold_ids_per_prot[p_idx]
    comp_row = comp_ids_per_prot[p_idx] if enforce_isolation else p_idx
    for fi in range(5):
        te = fold_row == fi
        tr = ~te
        if family == "lr":
            res = fit_predict_lr_component_cv(
                x_mat[tr], y_mat[tr], w[tr], comp_row[tr], p_idx[tr],
                x_mat[te], p_idx[te], comp_ids_per_prot, pidx_to_pdbs,
                n_inner_splits=4, random_state=seed + fi, enforce_isolation=enforce_isolation,
            )
        else:
            res = fit_predict_hgbdt_component_cv(
                x_mat[tr], y_mat[tr], w[tr], comp_row[tr], p_idx[tr],
                x_mat[te], p_idx[te], comp_ids_per_prot, pidx_to_pdbs,
                n_inner_splits=4, random_state=seed + fi, enforce_isolation=enforce_isolation,
            )
        oof[te] = res["test_prob_raw"]
    return oof


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    cfg = json.loads((CS_ROOT / "configs" / "protocol_config.json").read_text(encoding="utf-8"))
    cache_dir = CS_ROOT / "results" / "cache"
    tbl_dir = CS_ROOT / "results" / "tables"

    chunk_rounds = int(cfg["protocol"]["simulation_chunk_rounds"])
    sel_tie_seeds = [int(s) for s in cfg["protocol"]["tie_break_sensitivity_seeds"]]
    bgt_tie_seeds = [int(s) for s in cfg["protocol"]["budget_tie_sensitivity_seeds"]]
    pidx_to_pdbs = load_pidx_to_pdbs()
    legacy_folds = load_legacy_fold_ids()

    sampler_audit_rows = []
    tie_sens_rows = []
    clip_vs_raw_rows = []
    fold_comp_rows = []
    delta_sens_rows = []
    leave_doubleton_rows = []
    invariance_audit = {}

    for mode in MODES_ALL:
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        ft = np.load(cache_dir / f"features_{mode}_float32.npz", allow_pickle=False)
        sc = np.load(cache_dir / f"schedule_{mode}_int32.npz", allow_pickle=False)
        oof = np.load(cache_dir / f"oof_scores_{mode}_float64.npz", allow_pickle=False)

        uids = d["uniprot_ids"]
        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        conds = d["group_condition"]
        seeds = d["group_seed"]
        w = d["group_weight"]
        plddt = d["plddt64"]
        ptm = d["ptm64"]
        pae = d["pae64"]
        d_clip = d["d_clip64"]
        d_raw = d["d_raw64"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        far_clip = d["far_idx_clip"]
        far_raw = d["far_idx_raw"]
        comp_ids = d["component_id_per_prot"]
        comp_sizes = d["component_size_per_prot"]
        fold_prim = d["fold_primary_per_prot"]
        fold_alt = d["fold_alt_per_prot"]

        sched_local = sc["schedule_local"]
        sched_global = sc["schedule_global"]
        y_far = d["Y_far_clip_d000"]
        y_far_raw = d["Y_far_raw_d000"]
        y_r5 = d["Y_r5_d000"]
        state0 = d["state_d000"]
        g0 = d["G_d000"]

        # 1. Variable-length int32 sampler verification & analytical vs simulated random expectation
        n_ps = np.diff(offs)
        max_np = int(np.max(n_ps))
        min_np = int(np.min(n_ps))
        max_local_idx = int(np.max(sched_local))
        max_balance_gap = 0
        for pi in range(107):
            cnts = np.bincount(sched_local[:, pi], minlength=int(n_ps[pi]))
            gap = int(cnts.max() - cnts.min())
            if gap > max_balance_gap:
                max_balance_gap = gap
        # Compare analytical vs simulated random using constant score 0.0 (pure random tie-break)
        rand_exact_g = exact_random_budget_curve_ragged(y_far, offs)
        rand_sim_g = simulate_budget_curve_ragged(np.zeros(len(y_far), dtype=np.float64), y_far, sched_global, chunk_rounds=chunk_rounds, budget_tie_seed=13344)
        wf_rand_sim = evaluate_within_folds_ragged(np.zeros(len(y_far), dtype=np.float64), y_far, offs, fold_prim, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
        sampler_audit_rows.append(
            {
                "mode": mode,
                "schedule_dtype": str(sched_local.dtype),
                "n_rounds": int(sched_local.shape[0]),
                "min_n_p": min_np,
                "max_n_p": max_np,
                "max_local_index_seen": max_local_idx,
                "has_index_gt_255": int(max_local_idx > 255),
                "max_visit_count_diff": max_balance_gap,
                "exact_random_k20_within_fold": round(wf_rand_sim["total_random_k20"], 4),
                "sim_random_k20_within_fold": round(wf_rand_sim["total_hits_k20"], 4),
                "abs_err_k20": round(abs(wf_rand_sim["total_hits_k20"] - wf_rand_sim["total_random_k20"]), 4),
                "exact_random_k21_global": round(float(rand_exact_g[21]), 4),
                "sim_random_k21_global": round(float(rand_sim_g["mean_hits"][21]), 4),
                "abs_err_k21": round(abs(float(rand_sim_g["mean_hits"][21]) - float(rand_exact_g[21])), 4),
            }
        )

        # Invariance assertions: K=0 -> 0, monotonic, full-budget convergence on fixed pair
        full_y_far_exact = float(rand_exact_g[-1])
        full_y_r5_exact = float(exact_random_budget_curve_ragged(y_r5, offs)[-1])
        for m_check, sc_check, target_full in [
            ("D_far_Q_far", oof["D_far_Q_far"], full_y_far_exact),
            ("LR_all5", oof["LR_all5"], full_y_far_exact),
            ("DeepSets_ens3", oof["DeepSets_ens3"], full_y_far_exact),
            ("gap_Q5", oof["gap_Q5"], full_y_r5_exact),
            ("LR_conf_Y_r5", oof["LR_conf_Y_r5"], full_y_r5_exact),
        ]:
            y_c = y_r5 if "r5" in m_check or "gap" in m_check else y_far
            sim_c = simulate_budget_curve_ragged(sc_check, y_c, sched_global, chunk_rounds=chunk_rounds)
            mc = sim_c["mean_hits"]
            assert float(mc[0]) == 0.0, f"K=0 nonzero in {mode} {m_check}"
            assert not np.any(np.diff(mc) < -1e-12), f"Non-monotonic curve in {mode} {m_check}"
            # Note: for clustering where 10,000 % n_p != 0, balanced remainder introduces tiny O(1/(n_rounds)) sampling diff vs exact full mean
            tol_full = 1e-9 if mode != "clustering" else 0.015
            assert abs(float(mc[-1]) - target_full) < tol_full, f"Full budget mismatch in {mode} {m_check}: {mc[-1]} vs {target_full}"
        invariance_audit[mode] = "PASS (K=0 exact 0, monotonic K=0..107, fixed-pair full-budget convergence)"

        # 2a. Selection tie-break seed sensitivity (fixed budget_tie_seed=13344)
        rows_i = np.arange(len(y_far))
        for sd_sel in sel_tie_seeds:
            if sd_sel == 20261213:
                far_s = far_clip
                y_s = y_far
            else:
                tp_alt = np.empty((len(y_far), 5), dtype=np.uint64)
                for gi in range(len(y_far)):
                    u_s = str(uids[p_idx[gi]])
                    c_s = str(conds[gi])
                    sd_i = int(seeds[gi])
                    for sp in range(5):
                        tp_alt[gi, sp] = canonical_tie_priority(sd_sel, canonical_candidate_id(u_s, mode, c_s, sd_i, sp))
                rc_s = compute_rank_orders_and_far(plddt, d_clip, tp_alt)
                far_s = rc_s["far_idx"]
                y_s = evaluate_pair_y(state0, rc_s["rank_order"][:, 0], far_s)
            dq_s = d_clip[rows_i, r1, far_s] * np.minimum(ptm[rows_i, r1], ptm[rows_i, far_s])
            wf_s = evaluate_within_folds_ragged(dq_s, y_s, offs, fold_prim, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds, budget_tie_seed=13344)
            w_g = float(np.sum(w * g0))
            w_y = float(np.sum(w * y_s))
            tie_sens_rows.append(
                {
                    "mode": mode,
                    "tie_axis": "selection_tie_seed",
                    "seed_value": sd_sel,
                    "method": "1+far_DfarQfar",
                    "cond_retention_1plusfar": round(w_y / w_g, 6),
                    "within_fold_hits_k20": round(wf_s["total_hits_k20"], 4),
                    "full_budget_hits": round(wf_s["total_full_hits"], 4),
                }
            )

        # 2b. Budget boundary tie-break seed sensitivity (fixed selection_tie_seed=20261213)
        for sd_bgt in bgt_tie_seeds:
            for m_nm, sc_v, y_v in [
                ("1+far_DfarQfar", oof["D_far_Q_far"], y_far),
                ("1+far_LR_all5", oof["LR_all5"], y_far),
                ("1+r5_gapQ5", oof["gap_Q5"], y_r5),
                ("1+r5_LR_conf", oof["LR_conf_Y_r5"], y_r5),
            ]:
                wf_b = evaluate_within_folds_ragged(sc_v, y_v, offs, fold_prim, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds, budget_tie_seed=sd_bgt)
                tie_sens_rows.append(
                    {
                        "mode": mode,
                        "tie_axis": "budget_boundary_tie_seed",
                        "seed_value": sd_bgt,
                        "method": m_nm,
                        "cond_retention_1plusfar": "",
                        "within_fold_hits_k20": round(wf_b["total_hits_k20"], 4),
                        "full_budget_hits": round(wf_b["total_full_hits"], 4),
                    }
                )

        # 3. D_raw vs D_clip retrain comparison (fixed tie_seed=20261213, fixed component folds=2026)
        gm_raw = build_geometry_and_pair_features(plddt, ptm, pae, d_raw, rank_order, far_raw)
        dq_raw_sc = gm_raw["D_far_64"] * gm_raw["Q_far_64"]
        oof_lr_pair_raw = fit_5fold_tabular_generic("lr", gm_raw["X_pair"], y_far_raw, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, seed=2026)
        oof_lr_all5_raw = fit_5fold_tabular_generic("lr", gm_raw["X_all5"], y_far_raw, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, seed=2026)
        oof_hgb_raw = fit_5fold_tabular_generic("hgbdt", gm_raw["X_all5"], y_far_raw, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, seed=2026)

        for m_nm, sc_clip, sc_raw in [
            ("D_far_Q_far", oof["D_far_Q_far"], dq_raw_sc),
            ("LR_pair", oof["LR_pair"], oof_lr_pair_raw),
            ("LR_all5", oof["LR_all5"], oof_lr_all5_raw),
            ("HGBDT_all5", oof["HGBDT_all5"], oof_hgb_raw),
        ]:
            wf_c = evaluate_within_folds_ragged(sc_clip, y_far, offs, fold_prim, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
            wf_r = evaluate_within_folds_ragged(sc_raw, y_far_raw, offs, fold_prim, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
            clip_vs_raw_rows.append(
                {
                    "mode": mode,
                    "method": m_nm,
                    "hits_k20_D_clip": round(wf_c["total_hits_k20"], 4),
                    "hits_k20_D_raw": round(wf_r["total_hits_k20"], 4),
                    "delta_clip_minus_raw": round(wf_c["total_hits_k20"] - wf_r["total_hits_k20"], 4),
                    "full_hits_clip": round(wf_c["total_full_hits"], 4),
                    "full_hits_raw": round(wf_r["total_full_hits"], 4),
                }
            )

        # 4. Fixed D_clip: compare primary component folds (2026) vs alt component folds (2027) vs legacy protein folds (2026)
        for sp_lbl, f_vec, f_seed, enf_iso in [
            ("component_primary_2026", fold_prim, 2026, True),
            ("component_alt_2027", fold_alt, 2027, True),
            ("legacy_protein_only_2026", legacy_folds, 2026, False),
        ]:
            if sp_lbl == "component_primary_2026":
                sc_map = {
                    "D_far_Q_far": (oof["D_far_Q_far"], y_far),
                    "LR_pair": (oof["LR_pair"], y_far),
                    "LR_all5": (oof["LR_all5"], y_far),
                    "HGBDT_all5": (oof["HGBDT_all5"], y_far),
                    "LR_conf_r5": (oof["LR_conf_Y_r5"], y_r5),
                    "LR_conf_geom_r5": (oof["LR_conf_geom_Y_r5"], y_r5),
                }
            else:
                sc_map = {
                    "D_far_Q_far": (oof["D_far_Q_far"], y_far),
                    "LR_pair": (fit_5fold_tabular_generic("lr", ft["X_pair"], y_far, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, seed=f_seed, enforce_isolation=enf_iso), y_far),
                    "LR_all5": (fit_5fold_tabular_generic("lr", ft["X_all5"], y_far, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, seed=f_seed, enforce_isolation=enf_iso), y_far),
                    "HGBDT_all5": (fit_5fold_tabular_generic("hgbdt", ft["X_all5"], y_far, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, seed=f_seed, enforce_isolation=enf_iso), y_far),
                    "LR_conf_r5": (fit_5fold_tabular_generic("lr", ft["X_conf"], y_r5, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, seed=f_seed, enforce_isolation=enf_iso), y_r5),
                    "LR_conf_geom_r5": (fit_5fold_tabular_generic("lr", ft["X_conf_geom"], y_r5, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, seed=f_seed, enforce_isolation=enf_iso), y_r5),
                }
            wf_res_map = {}
            for m_nm, (sc_v, y_v) in sc_map.items():
                wf_v = evaluate_within_folds_ragged(sc_v, y_v, offs, f_vec, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)
                wf_res_map[m_nm] = wf_v
                pm = compute_prob_metrics(y_v, sc_v, w) if m_nm != "D_far_Q_far" else None
                fold_comp_rows.append(
                    {
                        "mode": mode,
                        "fold_scheme": sp_lbl,
                        "method": m_nm,
                        "within_fold_hits_k20": round(wf_v["total_hits_k20"], 4),
                        "weighted_brier": round(pm["brier"], 6) if pm else "NA",
                        "weighted_AP": round(pm["ap"], 4) if pm else "NA",
                        "fold_wins_vs_DQ": "",
                        "fold_wins_vs_LR_pair": "",
                    }
                )
            # Fill fold wins for this (mode, sp_lbl)
            dq_fh = wf_res_map["D_far_Q_far"]["fold_hits_k4"]
            lp_fh = wf_res_map["LR_pair"]["fold_hits_k4"]
            for r in fold_comp_rows:
                if r["mode"] == mode and r["fold_scheme"] == sp_lbl and r["method"] in ("LR_pair", "LR_all5", "HGBDT_all5"):
                    cur_fh = wf_res_map[r["method"]]["fold_hits_k4"]
                    w_dq = sum(1 for a, b in zip(cur_fh, dq_fh) if a > b + 1e-9)
                    w_lp = sum(1 for a, b in zip(cur_fh, lp_fh) if a > b + 1e-9)
                    r["fold_wins_vs_DQ"] = f"{w_dq}/5"
                    r["fold_wins_vs_LR_pair"] = "base" if r["method"] == "LR_pair" else f"{w_lp}/5"

        # 5. Margin threshold sensitivity delta in {0.0, 0.02, 0.05} (all 4 modes)
        for delta_v, d_tag in [(0.0, "d000"), (0.02, "d002"), (0.05, "d005")]:
            g_d = d[f"G_{d_tag}"]
            y_f_d = d[f"Y_far_clip_{d_tag}"]
            y_5_d = d[f"Y_r5_{d_tag}"]
            if d_tag == "d000":
                s_lp, s_la, s_hg = oof["LR_pair"], oof["LR_all5"], oof["HGBDT_all5"]
                s_lc, s_lcg = oof["LR_conf_Y_r5"], oof["LR_conf_geom_Y_r5"]
            else:
                s_lp = fit_5fold_tabular_generic("lr", ft["X_pair"], y_f_d, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, seed=2026)
                s_la = fit_5fold_tabular_generic("lr", ft["X_all5"], y_f_d, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, seed=2026)
                s_hg = fit_5fold_tabular_generic("hgbdt", ft["X_all5"], y_f_d, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, seed=2026)
                s_lc = fit_5fold_tabular_generic("lr", ft["X_conf"], y_5_d, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, seed=2026)
                s_lcg = fit_5fold_tabular_generic("lr", ft["X_conf_geom"], y_5_d, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, seed=2026)

            def k20_of(sc_v: np.ndarray, y_v: np.ndarray) -> float:
                return evaluate_within_folds_ragged(sc_v, y_v, offs, fold_prim, sched_global, k_per_fold=4, chunk_rounds=chunk_rounds)["total_hits_k20"]

            h_dq = k20_of(oof["D_far_Q_far"], y_f_d)
            h_lp = k20_of(s_lp, y_f_d)
            h_la = k20_of(s_la, y_f_d)
            h_hg = k20_of(s_hg, y_f_d)
            h_gq = k20_of(oof["gap_Q5"], y_5_d)
            h_lc = k20_of(s_lc, y_5_d)
            h_lcg = k20_of(s_lcg, y_5_d)

            pos_p_yf = sum(1 for pi in range(107) if np.any(y_f_d[offs[pi] : offs[pi + 1]] == 1))
            delta_sens_rows.append(
                {
                    "mode": mode,
                    "delta": delta_v,
                    "W_G": round(float(np.sum(w * g_d)), 4),
                    "W_Y_far": round(float(np.sum(w * y_f_d)), 4),
                    "W_Y_r5": round(float(np.sum(w * y_5_d)), 4),
                    "pos_proteins_Y_far": pos_p_yf,
                    "hits_k20_DfarQfar": round(h_dq, 4),
                    "hits_k20_LR_pair": round(h_lp, 4),
                    "hits_k20_LR_all5": round(h_la, 4),
                    "hits_k20_HGBDT_all5": round(h_hg, 4),
                    "delta_rest3_LR": round(h_la - h_lp, 4),
                    "hits_k20_gapQ5_r5": round(h_gq, 4),
                    "hits_k20_LR_conf_r5": round(h_lc, 4),
                    "hits_k20_LR_conf_geom_r5": round(h_lcg, 4),
                    "delta_geom_LR_r5": round(h_lcg - h_lc, 4),
                }
            )

        # 6. Leave-one-doubleton-component-out sensitivity (note fold sizes change -> kept strictly separate from main CI!)
        doubleton_cids = sorted(set(int(comp_ids[i]) for i in range(107) if int(comp_sizes[i]) == 2))
        assert len(doubleton_cids) == 4
        for drop_cid in doubleton_cids:
            drop_prots = np.where(comp_ids == drop_cid)[0]
            drop_members = ";".join(str(uids[i]) for i in drop_prots)
            drop_fold = int(fold_prim[drop_prots[0]])
            keep_mask_p = comp_ids != drop_cid
            # Keep only proteins != drop_cid by temporarily setting fold_id=-1 for dropped proteins
            f_sub = np.where(keep_mask_p, fold_prim, -1)
            for m_nm, sc_v, y_v in [
                ("D_far_Q_far", oof["D_far_Q_far"], y_far),
                ("LR_pair", oof["LR_pair"], y_far),
                ("LR_all5", oof["LR_all5"], y_far),
                ("HGBDT_all5", oof["HGBDT_all5"], y_far),
                ("DeepSets_ens3", oof["DeepSets_ens3"], y_far),
                ("gap_Q5_r5", oof["gap_Q5"], y_r5),
                ("LR_conf_r5", oof["LR_conf_Y_r5"], y_r5),
                ("LR_conf_geom_r5", oof["LR_conf_geom_Y_r5"], y_r5),
            ]:
                # Evaluate across the 5 folds excluding the 2 dropped proteins (fold drop_fold shrinks by 2, total 105)
                tot_h = 0.0
                for fi in range(5):
                    p_sub = np.where(f_sub == fi)[0]
                    sim_f = simulate_budget_curve_ragged(sc_v, y_v, sched_global, protein_indices=p_sub, chunk_rounds=chunk_rounds, tie_tag=100 + fi)
                    tot_h += float(sim_f["mean_hits"][4])
                leave_doubleton_rows.append(
                    {
                        "mode": mode,
                        "dropped_component_id": drop_cid,
                        "dropped_doubleton": drop_members,
                        "affected_fold": drop_fold,
                        "remaining_proteins": 105,
                        "method": m_nm,
                        "within_fold_hits_k20_of_105": round(tot_h, 4),
                    }
                )

    write_csv(tbl_dir / "15_sampler_and_random_expectation_audit.csv", sampler_audit_rows)
    write_csv(tbl_dir / "15_tie_seed_sensitivity.csv", tie_sens_rows)
    write_csv(tbl_dir / "15_distance_clip_vs_raw_retrain.csv", clip_vs_raw_rows)
    write_csv(tbl_dir / "15_fold_scheme_and_alt_retrain.csv", fold_comp_rows)
    write_csv(tbl_dir / "15_threshold_sensitivity_4modes.csv", delta_sens_rows)
    write_csv(tbl_dir / "15_leave_one_doubleton_out.csv", leave_doubleton_rows)
    (tbl_dir / "15_invariance_audit.json").write_text(
        json.dumps(invariance_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_run_log(
        "run_15_robustness_and_repro.py",
        f"{sys.executable} scripts/run_15_robustness_and_repro.py",
        elapsed,
        peak_mb,
    )
    print(f"Task 15 core checks completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")
    print("\n--- Sampler & Random Expectation Audit ---")
    for r in sampler_audit_rows:
        print(f"  {r['mode']:15s}: dtype={r['schedule_dtype']}, max_idx={r['max_local_index_seen']}, max_diff={r['max_visit_count_diff']}, exactK20={r['exact_random_k20_within_fold']:.4f} vs sim={r['sim_random_k20_within_fold']:.4f}")
    print("\n--- Threshold Sensitivity (delta=0, 0.02, 0.05) ---")
    for r in delta_sens_rows:
        print(f"  {r['mode']:15s} d={r['delta']:.2f}: DQ={r['hits_k20_DfarQfar']:.3f}, LRpair={r['hits_k20_LR_pair']:.3f}, LRall5={r['hits_k20_LR_all5']:.3f}, HGBDT={r['hits_k20_HGBDT_all5']:.3f} | r5: gapQ5={r['hits_k20_gapQ5_r5']:.3f}, LRconf={r['hits_k20_LR_conf_r5']:.3f}, LRcg={r['hits_k20_LR_conf_geom_r5']:.3f}")


if __name__ == "__main__":
    main()
