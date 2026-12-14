#!/usr/bin/env python3
"""Section 2: Multi-budget crossing analysis (K=0,5,...,105,107 within-fold & K=0..107 global OOF),
complete S5/Sf, D5*q/Df*q, gap*q/Df*q 2x2 factorial & interaction decomposition, divergence audit,
exact B=10,000 paired component-stratified bootstrap (primary R_boot=1,000 [0,1000) + R_boot=10,000
full verify + batch2 [5000,6000) + B=2,000 ref audit), hit-vs-low-confidence-risk trade-off table,
and full robustness checks (alt-fold 2027 retrain, delta=0/0.02/0.05 retrain, tie seeds,
leave-high-contrib, global allocation, and clustering high-budget rules vs supervised).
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
    audit_divergence_within_folds,
    evaluate_global_oof_budget_grid,
    evaluate_within_folds_budget_grid,
    paired_component_bootstrap_multi_k,
    summarize_paired_boot_diff,
)
from src.components_and_distances import compute_rank_orders_and_far, evaluate_pair_y
from src.nested_geometry_lr import (
    NESTED_LEVEL_SPECS,
    build_nested_level_matrix,
    fit_nested_lr_5fold,
)
from src.runtime import configure_runtime_limits, current_peak_rss_mb
from src.sampling_and_eval import exact_random_budget_curve_ragged
from src.schema_unpack import MODES_ALL, canonical_candidate_id, canonical_tie_priority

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


def first_sign_flip_k(k_list: list[int], delta_list: list[float]) -> str:
    """Descriptive only: first positive K where Delta(K) >= 0 after being negative."""
    saw_neg = False
    for k, dv in zip(k_list, delta_list):
        if k == 0:
            continue
        if dv < -1e-9:
            saw_neg = True
        elif saw_neg and dv >= 0.0:
            return f"K={k} (Delta={dv:+.4f})"
    return "no_sign_flip"


def build_hit_risk_tradeoff_and_global_flip_from_curves(
    within_rows: list[dict],
    global_rows: list[dict],
    sign_flip_summary: dict[str, dict],
) -> tuple[list[dict], dict[str, dict]]:
    """Build the joint Hits vs Low-Confidence Risk trade-off table across all 4 modes and key budgets,
    and attach exact global merged OOF first sign-flip points to sign_flip_summary.
    """
    wf_idx: dict[tuple[str, str, int], dict] = {
        (r["mode"], r["strategy_id"], int(r["K"])): r for r in within_rows
    }
    gl_idx: dict[tuple[str, str, int], float] = {
        (r["mode"], r["strategy_id"], int(r["K"])): float(r["expected_hits"]) for r in global_rows
    }
    for mode in MODES_ALL:
        ks_g = list(range(1, 108))
        d_g = [gl_idx[(mode, "D_Sf_far", k)] - gl_idx[(mode, "A_S5_r5", k)] for k in ks_g]
        if mode not in sign_flip_summary:
            sign_flip_summary[mode] = {}
        sign_flip_summary[mode]["S5_vs_Sf_global_oof_first_sign_flip"] = first_sign_flip_k(ks_g, d_g)

    tradeoff_rows: list[dict] = []
    key_strats = [
        ("A_S5_r5", "S5 (r5)"),
        ("C_S5_far", "S5->far"),
        ("D_Sf_far", "Sf (far)"),
        ("LR_L1_Y5_r5", "LR_L1 (+D5, r5)"),
        ("LR_all5_far", "LR_all5 (far)"),
        ("DeepSets_ens3_far", "DeepSets_ens3 (far)"),
    ]
    for mode in MODES_ALL:
        for K_v in (20, 35, 50, 60, 70, 80, 90, 100, 105, 107):
            ref = wf_idx[(mode, "LR_all5_far", K_v)]
            ref_h = float(ref["expected_hits"])
            ref_r = float(ref["expected_G0_and_low_pTM_slots"])
            for sid, lbl in key_strats:
                row = wf_idx[(mode, sid, K_v)]
                h = float(row["expected_hits"])
                g0_s = float(row["expected_G0_slots"])
                lp_s = float(row["expected_low_pTM_slots"])
                g0lp_s = float(row["expected_G0_and_low_pTM_slots"])
                dh = h - ref_h
                dr = g0lp_s - ref_r
                ratio_str = f"{(dr / dh):.2f}" if (dh > 0.05 and dr > 0.0) else "NA"
                tradeoff_rows.append(
                    {
                        "mode": mode,
                        "K": K_v,
                        "strategy_id": sid,
                        "strategy_label": lbl,
                        "review_target": row["review_target"],
                        "expected_hits": round(h, 4),
                        "expected_G0_slots": round(g0_s, 4),
                        "expected_low_pTM_slots": round(lp_s, 4),
                        "expected_G0_and_low_pTM_slots": round(g0lp_s, 4),
                        "delta_hits_vs_LR_all5": round(dh, 4),
                        "delta_G0_and_low_pTM_vs_LR_all5": round(dr, 4),
                        "extra_low_conf_slots_per_extra_hit_vs_LR_all5": ratio_str,
                        "note": "未覆盖指定双态且第二候选低置信度席数与命中数的联合权衡（不换算为固定实验成本）",
                    }
                )
    return tradeoff_rows, sign_flip_summary


def compute_supervised_decay_and_risk_bootstrap(
    within_rows: list[dict],
    n_boot: int = 10000,
    boot_seed: int = 27182,
    budget_tie_seed: int = 13344,
) -> list[dict]:
    """Compute direct B=10,000 component-stratified paired bootstrap CIs (R_boot=1,000 [0,1000),
    conditioned on fixed primary 5-fold splits & OOF scores) for:
      1. Cross-budget shift of supervised advantage: [H_model(50)-H_ref(50)] - [H_model(20)-H_ref(20)]
         (plus exact K=20 and K=50 endpoints) for LR_all5 & DeepSets_ens3 vs Sf and vs S5.
      2. Joint Hits & Low-Confidence Unhit Risk (G=0 & pTM<0.5) paired contrasts at K=20, 50, 80
         (including clustering K=80 Sf vs LR_all5 and Sf vs DeepSets_ens3).
    """
    cache_dir = CS_ROOT / "results" / "cache"
    wf_idx: dict[tuple[str, str, int], dict] = {
        (r["mode"], r["strategy_id"], int(r["K"])): r for r in within_rows
    }
    ks_eval = [20, 50, 80]
    kpf_eval = [4, 10, 16]
    cond_note = "条件于现有固定5折与折外预测分数（未在重采样内重训；B=10000, R_boot=1000 [0,1000)）"
    out_rows: list[dict] = []

    for mode in MODES_ALL:
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        sc = np.load(cache_dir / f"schedule_{mode}_int32.npz", allow_pickle=False)
        oof_prev = np.load(cache_dir / f"oof_scores_{mode}_float64.npz", allow_pickle=False)

        ptm64 = d["ptm64"]
        d_clip64 = d["d_clip64"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        r5 = rank_order[:, 4]
        far = d["far_idx_clip"]
        rows_i = np.arange(len(d["protein_idx"]))

        ptm_r5 = ptm64[rows_i, r5]
        ptm_far = ptm64[rows_i, far]
        g0 = d["G_d000"]
        y5 = d["Y_r5_d000"]
        yf = d["Y_far_clip_d000"]
        risk_r5 = ((g0 == 0) & (ptm_r5 < 0.5)).astype(np.int8)
        risk_far = ((g0 == 0) & (ptm_far < 0.5)).astype(np.int8)

        comp_ids = d["component_id_per_prot"]
        fold_prim = d["fold_primary_per_prot"]
        sched_global = sc["schedule_global"]

        q5_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, r5]).astype(np.float64)
        qf_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, far]).astype(np.float64)
        s5_64 = d_clip64[rows_i, r1, r5] * q5_64
        sf_64 = d_clip64[rows_i, r1, far] * qf_64

        rankings = {
            "S5": (s5_64, [("A_S5_r5__hits", y5), ("A_S5_r5__risk", risk_r5)]),
            "Sf": (sf_64, [("D_Sf_far__hits", yf), ("D_Sf_far__risk", risk_far)]),
            "LR_all5": (oof_prev["LR_all5"], [("LR_all5_far__hits", yf), ("LR_all5_far__risk", risk_far)]),
            "DeepSets_ens3": (
                oof_prev["DeepSets_ens3"],
                [("DeepSets_ens3_far__hits", yf), ("DeepSets_ens3_far__risk", risk_far)],
            ),
        }
        b_res = paired_component_bootstrap_multi_k(
            rankings,
            fold_prim,
            comp_ids,
            sched_global,
            k_per_fold_list=kpf_eval,
            n_boot=n_boot,
            boot_seed=boot_seed,
            round_start=0,
            round_end=1000,
            budget_tie_seed=budget_tie_seed,
        )

        # 1. Supervised advantage endpoints (K=20, K=50) & direct cross-budget shift (50 - 20)
        sup_pairs = [
            ("LR_all5_minus_Sf", "LR_all5_far", "D_Sf_far"),
            ("DeepSets_minus_Sf", "DeepSets_ens3_far", "D_Sf_far"),
            ("LR_all5_minus_S5", "LR_all5_far", "A_S5_r5"),
            ("DeepSets_minus_S5", "DeepSets_ens3_far", "A_S5_r5"),
        ]
        for cname, hi_id, lo_id in sup_pairs:
            pt20 = float(wf_idx[(mode, hi_id, 20)]["expected_hits"]) - float(wf_idx[(mode, lo_id, 20)]["expected_hits"])
            pt50 = float(wf_idx[(mode, hi_id, 50)]["expected_hits"]) - float(wf_idx[(mode, lo_id, 50)]["expected_hits"])
            d20 = b_res[f"{hi_id}__hits"][0] - b_res[f"{lo_id}__hits"][0]
            d50 = b_res[f"{hi_id}__hits"][1] - b_res[f"{lo_id}__hits"][1]
            for kv_str, draws_v, pt_v, tag in [
                ("20", d20, pt20, cname),
                ("50", d50, pt50, cname),
                ("50_minus_20", d50 - d20, pt50 - pt20, f"{cname}_Delta50_minus_20"),
            ]:
                out_rows.append(
                    {
                        "mode": mode,
                        "family": "supervised_advantage_cross_budget",
                        "metric": "expected_hits",
                        "K": kv_str,
                        "contrast": tag,
                        "n_boot": n_boot,
                        "n_rounds_total": 10000,
                        "n_rounds_per_boot": 1000,
                        "boot_round_slice": "[0,1000)",
                        **summarize_paired_boot_diff(draws_v, pt_v),
                        "conditioning_note": cond_note,
                    }
                )

        # 2. Joint Hits & Low-Confidence Unhit Risk (G=0 & pTM<0.5) paired contrasts at K=20, 50, 80
        hr_pairs = [
            ("Sf_minus_LR_all5", "D_Sf_far", "LR_all5_far"),
            ("Sf_minus_DeepSets", "D_Sf_far", "DeepSets_ens3_far"),
            ("DeepSets_minus_LR_all5", "DeepSets_ens3_far", "LR_all5_far"),
        ]
        for ki, K_v in enumerate(ks_eval):
            for cname, hi_id, lo_id in hr_pairs:
                for metric_name, wf_col, suf in [
                    ("expected_hits", "expected_hits", "hits"),
                    ("expected_G0_and_low_pTM_slots", "expected_G0_and_low_pTM_slots", "risk"),
                ]:
                    pt_v = float(wf_idx[(mode, hi_id, K_v)][wf_col]) - float(wf_idx[(mode, lo_id, K_v)][wf_col])
                    draws_v = b_res[f"{hi_id}__{suf}"][ki] - b_res[f"{lo_id}__{suf}"][ki]
                    out_rows.append(
                        {
                            "mode": mode,
                            "family": "hit_vs_low_confidence_risk_paired",
                            "metric": metric_name,
                            "K": str(K_v),
                            "contrast": cname,
                            "n_boot": n_boot,
                            "n_rounds_total": 10000,
                            "n_rounds_per_boot": 1000,
                            "boot_round_slice": "[0,1000)",
                            **summarize_paired_boot_diff(draws_v, pt_v),
                            "conditioning_note": cond_note,
                        }
                    )

    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 2 multi-budget crossing & robustness analysis.")
    parser.add_argument(
        "--build-derived-only",
        action="store_true",
        help="Fast path: build hit-risk trade-off table & update global OOF sign-flip from existing verified curve CSVs.",
    )
    args = parser.parse_args()

    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    if args.build_derived_only:
        cfg = json.loads((CS_ROOT / "configs" / "budget_screening_config.json").read_text(encoding="utf-8"))
        n_boot = int(cfg["budget_crossing_protocol"]["bootstrap_primary_B"])
        boot_seed = int(cfg["budget_crossing_protocol"]["bootstrap_seed"])
        budget_tie_seed = int(cfg["budget_crossing_protocol"]["budget_tie_seed"])
        with (TBL_DIR / "budget_within_fold_curves.csv").open("r", encoding="utf-8") as f:
            within_rows = list(csv.DictReader(f))
        with (TBL_DIR / "budget_global_oof_curves.csv").open("r", encoding="utf-8") as f:
            global_rows = list(csv.DictReader(f))
        sf_path = TBL_DIR / "budget_sign_flip_descriptive.json"
        sf_summary = json.loads(sf_path.read_text(encoding="utf-8")) if sf_path.exists() else {}
        tradeoff_rows, sf_summary = build_hit_risk_tradeoff_and_global_flip_from_curves(
            within_rows, global_rows, sf_summary
        )
        sup_risk_boot_rows = compute_supervised_decay_and_risk_bootstrap(
            within_rows, n_boot=n_boot, boot_seed=boot_seed, budget_tie_seed=budget_tie_seed
        )
        write_csv(TBL_DIR / "budget_hits_vs_low_confidence_risk_tradeoff.csv", tradeoff_rows)
        write_csv(TBL_DIR / "budget_supervised_decay_and_risk_bootstrap_B10000.csv", sup_risk_boot_rows)
        sf_path.write_text(json.dumps(sf_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elapsed = time.time() - t0
        peak_mb = current_peak_rss_mb()
        append_bs_log(
            "run_budget_crossing_analysis.py",
            f"{sys.executable} scripts/run_budget_crossing_analysis.py --build-derived-only",
            elapsed,
            peak_mb,
            note=(
                f"Derived hit-risk trade-off ({len(tradeoff_rows)} rows), global OOF sign-flips, and "
                f"direct supervised cross-budget decay & K=20/50/80 hit-risk paired B={n_boot} CIs ({len(sup_risk_boot_rows)} rows, R_boot=1000 [0,1000))."
            ),
        )
        print(
            f"Derived hit-risk tradeoff ({len(tradeoff_rows)} rows), global sign-flips, and "
            f"supervised decay/risk paired CIs ({len(sup_risk_boot_rows)} rows) updated in {elapsed:.2f}s"
        )
        return

    cfg = json.loads((CS_ROOT / "configs" / "budget_screening_config.json").read_text(encoding="utf-8"))
    cache_dir = CS_ROOT / "results" / "cache"
    pidx_to_pdbs = load_pidx_to_pdbs()

    focus_ks = [int(k) for k in cfg["budget_crossing_protocol"]["focus_K_bootstrap"]]  # [10,20,35,50,70]
    focus_kpf = [k // 5 for k in focus_ks]  # [2,4,7,10,14]
    n_boot = int(cfg["budget_crossing_protocol"]["bootstrap_primary_B"])  # 10000
    n_boot_ref = int(cfg["budget_crossing_protocol"]["bootstrap_reference_B"])  # 2000
    boot_seed = int(cfg["budget_crossing_protocol"]["bootstrap_seed"])  # 27182
    budget_tie_seed = int(cfg["budget_crossing_protocol"]["budget_tie_seed"])  # 13344
    sel_tie_seeds = [int(s) for s in cfg["budget_crossing_protocol"]["selection_tie_seeds"]]
    c_grid = tuple(float(c) for c in cfg["nested_geometry_lr_protocol"]["c_grid"])

    within_grid_rows: list[dict] = []
    global_grid_rows: list[dict] = []
    cross_boot_rows: list[dict] = []
    boot_audit_rows: list[dict] = []
    div_audit_rows: list[dict] = []
    robust_rows: list[dict] = []
    clustering_hi_rows: list[dict] = []
    sign_flip_summary: dict[str, dict] = {}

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
        seeds = d["group_seed"]
        w = d["group_weight"]
        plddt64 = d["plddt64"]
        ptm64 = d["ptm64"]
        d_clip64 = d["d_clip64"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        r5 = rank_order[:, 4]
        far = d["far_idx_clip"]
        rows_i = np.arange(len(p_idx))

        ptm_r5 = ptm64[rows_i, r5]
        ptm_far = ptm64[rows_i, far]
        r5_ne_far = (r5 != far).astype(np.int8)

        g0 = d["G_d000"]
        y5 = d["Y_r5_d000"]
        yf = d["Y_far_clip_d000"]
        state0 = d["state_d000"]

        comp_ids = d["component_id_per_prot"]
        fold_prim = d["fold_primary_per_prot"]
        fold_alt = d["fold_alt_per_prot"]
        sched_global = sc["schedule_global"]

        # Exact float64 rule signals
        gap64 = (plddt64[rows_i, r1] - plddt64[rows_i, r5]).astype(np.float64)
        q5_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, r5]).astype(np.float64)
        d5_64 = d_clip64[rows_i, r1, r5]
        df_64 = d_clip64[rows_i, r1, far]
        qf_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, far])

        s5_64 = d5_64 * q5_64
        sf_64 = df_64 * qf_64
        gap_q5_64 = gap64 * q5_64
        df_q5_64 = df_64 * q5_64
        d5_qf_64 = d5_64 * qf_64

        # Define full strategy catalog: (strategy_id, family, ranking_name, review_target, train_label, score_vec, y_vec, ptm_c2)
        strategies = [
            # Primary S5 vs Sf 2x2
            ("A_S5_r5", "cross_S5_Sf", "S5 (D5*Q5)", "r5", "rule_none", s5_64, y5, ptm_r5),
            ("B_Sf_r5", "cross_S5_Sf", "Sf (Df*Qf)", "r5", "rule_none", sf_64, y5, ptm_r5),
            ("C_S5_far", "cross_S5_Sf", "S5 (D5*Q5)", "far", "rule_none", s5_64, yf, ptm_far),
            ("D_Sf_far", "cross_S5_Sf", "Sf (Df*Qf)", "far", "rule_none", sf_64, yf, ptm_far),
            # Separated distance vs quality: D5*q vs Df*q (q=1, q=Q5, q=Qf)
            ("D5_q1_r5", "cross_D5_Df_q1", "D5", "r5", "rule_none", d5_64, y5, ptm_r5),
            ("Df_q1_r5", "cross_D5_Df_q1", "Df", "r5", "rule_none", df_64, y5, ptm_r5),
            ("D5_q1_far", "cross_D5_Df_q1", "D5", "far", "rule_none", d5_64, yf, ptm_far),
            ("Df_q1_far", "cross_D5_Df_q1", "Df", "far", "rule_none", df_64, yf, ptm_far),
            ("Df_Q5_r5", "cross_D5_Df_Q5", "Df*Q5", "r5", "rule_none", df_q5_64, y5, ptm_r5),
            ("Df_Q5_far", "cross_D5_Df_Q5", "Df*Q5", "far", "rule_none", df_q5_64, yf, ptm_far),
            ("D5_Qf_r5", "cross_D5_Df_Qf", "D5*Qf", "r5", "rule_none", d5_qf_64, y5, ptm_r5),
            ("D5_Qf_far", "cross_D5_Df_Qf", "D5*Qf", "far", "rule_none", d5_qf_64, yf, ptm_far),
            # Original Task 10 gap vs Df under q=1 and q=Q5
            ("gap_q1_r5", "cross_gap_Df_q1", "gap", "r5", "rule_none", gap64, y5, ptm_r5),
            ("gap_q1_far", "cross_gap_Df_q1", "gap", "far", "rule_none", gap64, yf, ptm_far),
            ("gap_Q5_r5", "cross_gap_Df_Q5", "gap*Q5", "r5", "rule_none", gap_q5_64, y5, ptm_r5),
            ("gap_Q5_far", "cross_gap_Df_Q5", "gap*Q5", "far", "rule_none", gap_q5_64, yf, ptm_far),
            # Nested 4-level LR (Y5 -> r5; Yf -> far)
            ("LR_L0_Y5_r5", "nested_LR_Y5", "LR_L0(conf0)", "r5", "Y5", oof_nest["L0_conf_0dist_Y5_raw"], y5, ptm_r5),
            ("LR_L1_Y5_r5", "nested_LR_Y5", "LR_L1(+D5)", "r5", "Y5", oof_nest["L1_conf_D5_Y5_raw"], y5, ptm_r5),
            ("LR_L2_Y5_r5", "nested_LR_Y5", "LR_L2(+4anchor)", "r5", "Y5", oof_nest["L2_conf_4anchor_Y5_raw"], y5, ptm_r5),
            ("LR_L3_Y5_r5", "nested_LR_Y5", "LR_L3(+10all)", "r5", "Y5", oof_nest["L3_conf_10all_Y5_raw"], y5, ptm_r5),
            ("LR_L0_Yf_far", "nested_LR_Yf", "LR_L0(conf0)", "far", "Yf", oof_nest["L0_conf_0dist_Yf_raw"], yf, ptm_far),
            ("LR_L1_Yf_far", "nested_LR_Yf", "LR_L1(+D5)", "far", "Yf", oof_nest["L1_conf_D5_Yf_raw"], yf, ptm_far),
            ("LR_L2_Yf_far", "nested_LR_Yf", "LR_L2(+4anchor)", "far", "Yf", oof_nest["L2_conf_4anchor_Yf_raw"], yf, ptm_far),
            ("LR_L3_Yf_far", "nested_LR_Yf", "LR_L3(+10all)", "far", "Yf", oof_nest["L3_conf_10all_Yf_raw"], yf, ptm_far),
            # Full supervised baselines on Yf -> far
            ("LR_pair_far", "supervised_far", "LR_pair", "far", "Yf", oof_prev["LR_pair"], yf, ptm_far),
            ("LR_all5_far", "supervised_far", "LR_all5", "far", "Yf", oof_prev["LR_all5"], yf, ptm_far),
            ("HGBDT_all5_far", "supervised_far", "HGBDT_all5", "far", "Yf", oof_prev["HGBDT_all5"], yf, ptm_far),
            ("DeepSets_ens3_far", "supervised_far", "DeepSets_ens3", "far", "Yf", oof_prev["DeepSets_ens3"], yf, ptm_far),
        ]

        # 1. Full within-fold equal-quota budget curves K=0,5,...,105,107 + exact analytical random
        wf_pts: dict[str, dict[int, dict]] = {}
        full_hits_by_target: dict[str, list[float]] = {"r5": [], "far": []}

        for sid, fam, r_nm, r_tgt, tr_lbl, s_vec, y_vec, p_c2 in strategies:
            grid = evaluate_within_folds_budget_grid(
                s_vec, y_vec, g0, p_c2, offs, fold_prim, sched_global, chunk_rounds=500, budget_tie_seed=budget_tie_seed
            )
            pts_map = {pt["K"]: pt for pt in grid["points"]}
            wf_pts[sid] = pts_map
            full_hits_by_target[r_tgt].append(pts_map[107]["expected_hits"])

            for pt in grid["points"]:
                within_grid_rows.append(
                    {
                        "mode": mode,
                        "strategy_id": sid,
                        "family": fam,
                        "ranking_signal": r_nm,
                        "review_target": r_tgt,
                        "train_label": tr_lbl,
                        "budget_type": pt["budget_type"],
                        "k_per_fold": pt["k_per_fold"],
                        "K": pt["K"],
                        "expected_hits": round(pt["expected_hits"], 4),
                        "precision": round(pt["precision"], 4) if np.isfinite(pt["precision"]) else "NA",
                        "retention_of_target_full": round(pt["retention_of_target_full"], 4)
                        if np.isfinite(pt["retention_of_target_full"])
                        else "NA",
                        "retention_of_pool_G": round(pt["retention_of_pool_G"], 4)
                        if np.isfinite(pt["retention_of_pool_G"])
                        else "NA",
                        "expected_G0_slots": round(pt["expected_G0_slots"], 4),
                        "expected_low_pTM_slots": round(pt["expected_low_pTM_slots"], 4),
                        "expected_G0_and_low_pTM_slots": round(pt["expected_G0_and_low_pTM_slots"], 4),
                        "n_rounds": 10000,
                    }
                )

        # Verify full-budget convergence across all strategies sharing the same review_target
        for r_tgt in ("r5", "far"):
            vals = full_hits_by_target[r_tgt]
            assert max(vals) - min(vals) < 1e-9, f"Full budget non-convergence in {mode} {r_tgt}: {min(vals)} vs {max(vals)}"

        # Add exact analytical random baselines for r5 and far to within_grid_rows
        pool_g_exact = float(exact_random_budget_curve_ragged(g0, offs)[-1])
        for sid_r, r_tgt, y_vec, p_c2 in (
            ("random_exact_r5", "r5", y5, ptm_r5),
            ("random_exact_far", "far", yf, ptm_far),
        ):
            # Within-fold equal-quota analytical expectation: sum_f (k / nf) * sum_{p in f} mean(Y_p)
            g0_ind = (g0 == 0).astype(np.float64)
            lp_ind = (p_c2 < 0.5).astype(np.float64)
            g0lp_ind = g0_ind * lp_ind
            y_full = float(exact_random_budget_curve_ragged(y_vec, offs)[-1])
            for k in list(range(22)) + [-1]:
                h_sum = g0_sum = lp_sum = g0lp_sum = 0.0
                for fi in range(5):
                    p_sub = np.where(fold_prim == fi)[0]
                    kk = len(p_sub) if k == -1 else k
                    h_sum += float(exact_random_budget_curve_ragged(y_vec, offs, p_sub)[kk])
                    g0_sum += float(exact_random_budget_curve_ragged(g0_ind, offs, p_sub)[kk])
                    lp_sum += float(exact_random_budget_curve_ragged(lp_ind, offs, p_sub)[kk])
                    g0lp_sum += float(exact_random_budget_curve_ragged(g0lp_ind, offs, p_sub)[kk])
                K_v = 107 if k == -1 else 5 * k
                within_grid_rows.append(
                    {
                        "mode": mode,
                        "strategy_id": sid_r,
                        "family": "random_exact",
                        "ranking_signal": "random (analytical)",
                        "review_target": r_tgt,
                        "train_label": "none",
                        "budget_type": "full_review_endpoint" if k == -1 else "equal_quota_within_fold",
                        "k_per_fold": k,
                        "K": K_v,
                        "expected_hits": round(h_sum, 4),
                        "precision": round(h_sum / float(K_v), 4) if K_v > 0 else "NA",
                        "retention_of_target_full": round(h_sum / y_full, 4) if y_full > 0 else "NA",
                        "retention_of_pool_G": round(h_sum / pool_g_exact, 4) if pool_g_exact > 0 else "NA",
                        "expected_G0_slots": round(g0_sum, 4),
                        "expected_low_pTM_slots": round(lp_sum, 4),
                        "expected_G0_and_low_pTM_slots": round(g0lp_sum, 4),
                        "n_rounds": 0,
                    }
                )

        # Descriptive first sign-flip of Delta(K) = D(K) - A(K) along K = 5..105
        k_eq = [5 * k for k in range(1, 22)]
        d_s5_sf = [wf_pts["D_Sf_far"][k]["expected_hits"] - wf_pts["A_S5_r5"][k]["expected_hits"] for k in k_eq]
        d_d5_df_q5 = [wf_pts["Df_Q5_far"][k]["expected_hits"] - wf_pts["A_S5_r5"][k]["expected_hits"] for k in k_eq]
        d_gap_df_q5 = [wf_pts["Df_Q5_far"][k]["expected_hits"] - wf_pts["gap_Q5_r5"][k]["expected_hits"] for k in k_eq]
        sign_flip_summary[mode] = {
            "S5_vs_Sf_first_sign_flip": first_sign_flip_k(k_eq, d_s5_sf),
            "S5_vs_Sf_Delta20": round(wf_pts["D_Sf_far"][20]["expected_hits"] - wf_pts["A_S5_r5"][20]["expected_hits"], 4),
            "S5_vs_Sf_Delta50": round(wf_pts["D_Sf_far"][50]["expected_hits"] - wf_pts["A_S5_r5"][50]["expected_hits"], 4),
            "S5_vs_Sf_Delta50_minus_20": round(
                (wf_pts["D_Sf_far"][50]["expected_hits"] - wf_pts["A_S5_r5"][50]["expected_hits"])
                - (wf_pts["D_Sf_far"][20]["expected_hits"] - wf_pts["A_S5_r5"][20]["expected_hits"]),
                4,
            ),
            "D5Q5_vs_DfQ5_first_sign_flip": first_sign_flip_k(k_eq, d_d5_df_q5),
            "gapQ5_vs_DfQ5_first_sign_flip": first_sign_flip_k(k_eq, d_gap_df_q5),
        }

        # 2. Global merged OOF curves K=0..107 for key strategies (strictly separate table)
        glob_strats = [
            ("A_S5_r5", "S5", "r5", "rule_none", s5_64, y5, ptm_r5),
            ("C_S5_far", "S5", "far", "rule_none", s5_64, yf, ptm_far),
            ("D_Sf_far", "Sf", "far", "rule_none", sf_64, yf, ptm_far),
            ("gap_Q5_r5", "gap*Q5", "r5", "rule_none", gap_q5_64, y5, ptm_r5),
            ("LR_L0_Y5_r5", "LR_L0", "r5", "Y5", oof_nest["L0_conf_0dist_Y5_raw"], y5, ptm_r5),
            ("LR_L1_Y5_r5", "LR_L1", "r5", "Y5", oof_nest["L1_conf_D5_Y5_raw"], y5, ptm_r5),
            ("LR_L2_Y5_r5", "LR_L2", "r5", "Y5", oof_nest["L2_conf_4anchor_Y5_raw"], y5, ptm_r5),
            ("LR_L3_Y5_r5", "LR_L3", "r5", "Y5", oof_nest["L3_conf_10all_Y5_raw"], y5, ptm_r5),
            ("LR_all5_far", "LR_all5", "far", "Yf", oof_prev["LR_all5"], yf, ptm_far),
            ("DeepSets_ens3_far", "DeepSets_ens3", "far", "Yf", oof_prev["DeepSets_ens3"], yf, ptm_far),
        ]
        glob_cache: dict[str, np.ndarray] = {}
        for sid, r_nm, r_tgt, tr_lbl, s_vec, y_vec, p_c2 in glob_strats:
            gr = evaluate_global_oof_budget_grid(
                s_vec, y_vec, g0, p_c2, offs, sched_global, chunk_rounds=500, budget_tie_seed=budget_tie_seed
            )
            glob_cache[sid] = gr["expected_hits"]
            for K_v in range(108):
                global_grid_rows.append(
                    {
                        "mode": mode,
                        "strategy_id": sid,
                        "ranking_signal": r_nm,
                        "review_target": r_tgt,
                        "train_label": tr_lbl,
                        "K": K_v,
                        "expected_hits": round(float(gr["expected_hits"][K_v]), 4),
                        "precision": round(float(gr["precision"][K_v]), 4) if np.isfinite(gr["precision"][K_v]) else "NA",
                        "retention_of_target_full": round(float(gr["retention_of_target_full"][K_v]), 4),
                        "retention_of_pool_G": round(float(gr["retention_of_pool_G"][K_v]), 4),
                        "expected_G0_slots": round(float(gr["expected_G0_slots"][K_v]), 4),
                        "expected_low_pTM_slots": round(float(gr["expected_low_pTM_slots"][K_v]), 4),
                        "expected_G0_and_low_pTM_slots": round(float(gr["expected_G0_and_low_pTM_slots"][K_v]), 4),
                        "scale_risk_note": "全局合并折外分数存在跨折尺度差异，不与折内等额口径互减",
                    }
                )

        # 3. Divergence audit (Sec 2 分歧核查)
        div_rankings = [
            ("S5 (D5*Q5)", s5_64),
            ("Sf (Df*Qf)", sf_64),
            ("gap*Q5", gap_q5_64),
            ("D5", d5_64),
            ("Df", df_64),
            ("Df*Q5", df_q5_64),
            ("LR_L0_Y5", oof_nest["L0_conf_0dist_Y5_raw"]),
            ("LR_L1_Y5", oof_nest["L1_conf_D5_Y5_raw"]),
            ("LR_L2_Y5", oof_nest["L2_conf_4anchor_Y5_raw"]),
            ("LR_L3_Y5", oof_nest["L3_conf_10all_Y5_raw"]),
            ("LR_all5", oof_prev["LR_all5"]),
            ("DeepSets_ens3", oof_prev["DeepSets_ens3"]),
        ]
        for r_nm, s_vec in div_rankings:
            d_rows = audit_divergence_within_folds(
                s_vec, y5, yf, r5_ne_far, fold_prim, sched_global,
                k_per_fold_list=[2, 4, 7, 10, 14, 21],
                chunk_rounds=500,
                budget_tie_seed=budget_tie_seed,
            )
            for rr in d_rows:
                div_audit_rows.append({"mode": mode, "ranking_signal": r_nm, **rr})

        # 4. Exact B=10,000 paired bootstrap on ALL 10,000 rounds at K=10, 20, 35, 50, 70
        boot_rankings = {
            "S5": (s5_64, [("A_S5_r5", y5), ("C_S5_far", yf)]),
            "Sf": (sf_64, [("B_Sf_r5", y5), ("D_Sf_far", yf)]),
            "D5_q1": (d5_64, [("D5_q1_r5", y5), ("D5_q1_far", yf)]),
            "Df_q1": (df_64, [("Df_q1_r5", y5), ("Df_q1_far", yf)]),
            "Df_Q5": (df_q5_64, [("Df_Q5_r5", y5), ("Df_Q5_far", yf)]),
            "D5_Qf": (d5_qf_64, [("D5_Qf_r5", y5), ("D5_Qf_far", yf)]),
            "gap_q1": (gap64, [("gap_q1_r5", y5), ("gap_q1_far", yf)]),
            "gap_Q5": (gap_q5_64, [("gap_Q5_r5", y5), ("gap_Q5_far", yf)]),
            "LR_L0_Y5": (oof_nest["L0_conf_0dist_Y5_raw"], [("LR_L0_Y5_r5", y5)]),
            "LR_L1_Y5": (oof_nest["L1_conf_D5_Y5_raw"], [("LR_L1_Y5_r5", y5)]),
            "LR_L3_Y5": (oof_nest["L3_conf_10all_Y5_raw"], [("LR_L3_Y5_r5", y5)]),
            "LR_pair": (oof_prev["LR_pair"], [("LR_pair_far", yf)]),
            "LR_all5": (oof_prev["LR_all5"], [("LR_all5_far", yf)]),
            "HGBDT_all5": (oof_prev["HGBDT_all5"], [("HGBDT_all5_far", yf)]),
            "DeepSets_ens3": (oof_prev["DeepSets_ens3"], [("DeepSets_ens3_far", yf)]),
        }

        b10k_all = paired_component_bootstrap_multi_k(
            boot_rankings, fold_prim, comp_ids, sched_global,
            k_per_fold_list=focus_kpf,
            n_boot=n_boot,
            boot_seed=boot_seed,
            round_start=0,
            round_end=1000,
            budget_tie_seed=budget_tie_seed,
        )

        # Helper to record a 2x2 family's full contrasts + exact two-path identity check
        def record_2x2_family(fam_tag: str, a_id: str, b_id: str, c_id: str, d_id: str, full_interaction_ks: set[int]) -> None:
            for ki, K_v in enumerate(focus_ks):
                pt_a = wf_pts[a_id][K_v]["expected_hits"]
                pt_b = wf_pts[b_id][K_v]["expected_hits"]
                pt_c = wf_pts[c_id][K_v]["expected_hits"]
                pt_d = wf_pts[d_id][K_v]["expected_hits"]

                ba, bb, bc, bd = b10k_all[a_id][ki], b10k_all[b_id][ki], b10k_all[c_id][ki], b10k_all[d_id][ki]
                # Always record primary Delta(K) = D - A
                cross_boot_rows.append(
                    {
                        "mode": mode,
                        "family": fam_tag,
                        "K": str(K_v),
                        "contrast": "Delta_D_minus_A",
                        "n_boot": n_boot,
                        "n_rounds_total": 10000,
                        "n_rounds_per_boot": 1000,
                        "boot_round_slice": "[0,1000)",
                        **summarize_paired_boot_diff(bd - ba, pt_d - pt_a),
                    }
                )
                if K_v in full_interaction_ks:
                    sel_ca_pt = pt_c - pt_a
                    sel_db_pt = pt_d - pt_b
                    rnk_ba_pt = pt_b - pt_a
                    rnk_dc_pt = pt_d - pt_c
                    inter_1_pt = sel_db_pt - sel_ca_pt
                    inter_2_pt = rnk_dc_pt - rnk_ba_pt
                    assert abs(inter_1_pt - inter_2_pt) < 1e-12
                    avg_sel_pt = 0.5 * (sel_ca_pt + sel_db_pt)
                    avg_rnk_pt = 0.5 * (rnk_ba_pt + rnk_dc_pt)
                    assert abs((avg_sel_pt + avg_rnk_pt) - (pt_d - pt_a)) < 1e-12

                    sel_ca_d = bc - ba
                    sel_db_d = bd - bb
                    rnk_ba_d = bb - ba
                    rnk_dc_d = bd - bc
                    inter_d = sel_db_d - sel_ca_d
                    avg_sel_d = 0.5 * (sel_ca_d + sel_db_d)
                    avg_rnk_d = 0.5 * (rnk_ba_d + rnk_dc_d)
                    assert np.max(np.abs((avg_sel_d + avg_rnk_d) - (bd - ba))) < 1e-11

                    for cname, draws_v, pt_v in [
                        ("Selection_C_minus_A", sel_ca_d, sel_ca_pt),
                        ("Selection_D_minus_B", sel_db_d, sel_db_pt),
                        ("Ranking_B_minus_A", rnk_ba_d, rnk_ba_pt),
                        ("Ranking_D_minus_C", rnk_dc_d, rnk_dc_pt),
                        ("Interaction_I_(D-B)-(C-A)", inter_d, inter_1_pt),
                        ("TwoPathAvg_Selection", avg_sel_d, avg_sel_pt),
                        ("TwoPathAvg_Ranking", avg_rnk_d, avg_rnk_pt),
                    ]:
                        cross_boot_rows.append(
                            {
                                "mode": mode,
                                "family": fam_tag,
                                "K": str(K_v),
                                "contrast": cname,
                                "n_boot": n_boot,
                                "n_rounds_total": 10000,
                                "n_rounds_per_boot": 1000,
                                "boot_round_slice": "[0,1000)",
                                **summarize_paired_boot_diff(draws_v, pt_v),
                            }
                        )

            # Cross-budget Delta(50) - Delta(20) directly inside each bootstrap draw
            idx20 = focus_ks.index(20)
            idx50 = focus_ks.index(50)
            pt_cb = (wf_pts[d_id][50]["expected_hits"] - wf_pts[a_id][50]["expected_hits"]) - (
                wf_pts[d_id][20]["expected_hits"] - wf_pts[a_id][20]["expected_hits"]
            )
            draws_cb = (b10k_all[d_id][idx50] - b10k_all[a_id][idx50]) - (
                b10k_all[d_id][idx20] - b10k_all[a_id][idx20]
            )
            cross_boot_rows.append(
                {
                    "mode": mode,
                    "family": fam_tag,
                    "K": "50_minus_20",
                    "contrast": "CrossBudget_Delta50_minus_Delta20",
                    "n_boot": n_boot,
                    "n_rounds_total": 10000,
                    "n_rounds_per_boot": 1000,
                    "boot_round_slice": "[0,1000)",
                    **summarize_paired_boot_diff(draws_cb, pt_cb),
                }
            )

        record_2x2_family("S5_vs_Sf", "A_S5_r5", "B_Sf_r5", "C_S5_far", "D_Sf_far", {20, 50})
        record_2x2_family("D5_vs_Df_q_Q5", "A_S5_r5", "Df_Q5_r5", "C_S5_far", "Df_Q5_far", {20, 50})
        record_2x2_family("D5_vs_Df_q_Qf", "D5_Qf_r5", "B_Sf_r5", "D5_Qf_far", "D_Sf_far", {20, 50})
        record_2x2_family("D5_vs_Df_q1", "D5_q1_r5", "Df_q1_r5", "D5_q1_far", "Df_q1_far", {20, 50})
        record_2x2_family("gap_vs_Df_q_Q5", "gap_Q5_r5", "Df_Q5_r5", "gap_Q5_far", "Df_Q5_far", {20, 50})
        record_2x2_family("gap_vs_Df_q1", "gap_q1_r5", "Df_q1_r5", "gap_q1_far", "Df_q1_far", {20, 50})

        # Additional direct comparisons: fixed r5 (D5 vs gap; S5 vs gap*Q5) & supervised vs rules at K=20, 50
        extra_pairs = [
            ("fixed_r5_D5_vs_gap", "D5_q1_r5", "gap_q1_r5", "D5_minus_gap_on_r5", focus_ks),
            ("fixed_r5_S5_vs_gapQ5", "A_S5_r5", "gap_Q5_r5", "S5_minus_gapQ5_on_r5", focus_ks),
            ("supervised_vs_rules", "LR_all5_far", "D_Sf_far", "LR_all5_minus_Sf", [20, 50, 70]),
            ("supervised_vs_rules", "LR_all5_far", "A_S5_r5", "LR_all5_minus_S5", [20, 50, 70]),
            ("supervised_vs_rules", "DeepSets_ens3_far", "D_Sf_far", "DeepSets_minus_Sf", [20, 50, 70]),
            ("supervised_vs_rules", "DeepSets_ens3_far", "LR_all5_far", "DeepSets_minus_LR_all5", [20, 50, 70]),
            ("supervised_vs_rules", "HGBDT_all5_far", "LR_all5_far", "HGBDT_minus_LR_all5", [20, 50, 70]),
            ("supervised_vs_rules", "LR_all5_far", "LR_pair_far", "rest3_LR_all5_minus_LR_pair", [20, 50]),
        ]
        for fam_t, hi_id, lo_id, cname, ks_use in extra_pairs:
            for K_v in ks_use:
                ki = focus_ks.index(K_v)
                pt_v = wf_pts[hi_id][K_v]["expected_hits"] - wf_pts[lo_id][K_v]["expected_hits"]
                draws_v = b10k_all[hi_id][ki] - b10k_all[lo_id][ki]
                cross_boot_rows.append(
                    {
                        "mode": mode,
                        "family": fam_t,
                        "K": str(K_v),
                        "contrast": cname,
                        "n_boot": n_boot,
                        "n_rounds_total": 10000,
                        "n_rounds_per_boot": 1000,
                        "boot_round_slice": "[0,1000)",
                        **summarize_paired_boot_diff(draws_v, pt_v),
                    }
                )

        # 5. Bootstrap round-subset & B=2,000 vs B=10,000 audit (Sec 2 line 42)
        audit_rankings = {
            "S5": boot_rankings["S5"],
            "Sf": boot_rankings["Sf"],
            "LR_all5": boot_rankings["LR_all5"],
        }
        audit_cfgs = [
            ("B10000_R1000_batch1_0_1000", 10000, 0, 1000),
            ("B10000_R1000_batch2_5000_6000", 10000, 5000, 6000),
            ("B2000_R1000_legacy_ref", n_boot_ref, 0, 1000),
            ("B10000_R10000_full_verify", 10000, 0, 10000),
        ]
        for cfg_nm, nb_v, rs_v, re_v in audit_cfgs:
            if cfg_nm == "B10000_R1000_batch1_0_1000":
                res_a = b10k_all
            else:
                res_a = paired_component_bootstrap_multi_k(
                    audit_rankings, fold_prim, comp_ids, sched_global,
                    k_per_fold_list=[4, 10],
                    n_boot=nb_v,
                    boot_seed=boot_seed,
                    round_start=rs_v,
                    round_end=re_v,
                    budget_tie_seed=budget_tie_seed,
                )
            i20 = focus_ks.index(20) if cfg_nm == "B10000_R1000_batch1_0_1000" else 0
            i50 = focus_ks.index(50) if cfg_nm == "B10000_R1000_batch1_0_1000" else 1
            for cname, d_arr, pt_v in [
                (
                    "Delta(20) = Sf_far - S5_r5",
                    res_a["D_Sf_far"][i20] - res_a["A_S5_r5"][i20],
                    wf_pts["D_Sf_far"][20]["expected_hits"] - wf_pts["A_S5_r5"][20]["expected_hits"],
                ),
                (
                    "Delta(50) = Sf_far - S5_r5",
                    res_a["D_Sf_far"][i50] - res_a["A_S5_r5"][i50],
                    wf_pts["D_Sf_far"][50]["expected_hits"] - wf_pts["A_S5_r5"][50]["expected_hits"],
                ),
                (
                    "Delta(50) - Delta(20)",
                    (res_a["D_Sf_far"][i50] - res_a["A_S5_r5"][i50]) - (res_a["D_Sf_far"][i20] - res_a["A_S5_r5"][i20]),
                    (wf_pts["D_Sf_far"][50]["expected_hits"] - wf_pts["A_S5_r5"][50]["expected_hits"])
                    - (wf_pts["D_Sf_far"][20]["expected_hits"] - wf_pts["A_S5_r5"][20]["expected_hits"]),
                ),
                (
                    "LR_all5 - Sf_far @ K=20",
                    res_a["LR_all5_far"][i20] - res_a["D_Sf_far"][i20],
                    wf_pts["LR_all5_far"][20]["expected_hits"] - wf_pts["D_Sf_far"][20]["expected_hits"],
                ),
            ]:
                boot_audit_rows.append(
                    {
                        "mode": mode,
                        "config": cfg_nm,
                        "n_boot": nb_v,
                        "n_rounds_total": 10000,
                        "round_slice": f"[{rs_v},{re_v})",
                        "n_rounds_per_boot": re_v - rs_v,
                        "contrast": cname,
                        **summarize_paired_boot_diff(d_arr, pt_v),
                    }
                )

        # 6. Robustness checks (explicitly flagging re-score vs re-trained LR!)
        def eval_k20_k50(s_v: np.ndarray, y_v: np.ndarray, g_v: np.ndarray, p_v: np.ndarray, f_v: np.ndarray) -> tuple[float, float]:
            gr = evaluate_within_folds_budget_grid(s_v, y_v, g_v, p_v, offs, f_v, sched_global, chunk_rounds=500, budget_tie_seed=budget_tie_seed)
            pm = {pt["K"]: pt["expected_hits"] for pt in gr["points"]}
            return pm[20], pm[50]

        # 6a. Primary fold (2026) vs Alt fold (2027) WITH core LR retrained on alt fold 2027!
        x_conf = ft["X_conf"]
        x_all5 = ft["X_all5"]
        x_l1 = build_nested_level_matrix(x_conf, d_clip64, rank_order, "L1_conf_D5")
        x_l3 = build_nested_level_matrix(x_conf, d_clip64, rank_order, "L3_conf_10all")

        for f_lbl, f_vec, f_seed, is_retrain in (
            ("primary_fold_2026", fold_prim, 2026, "primary_trained"),
            ("alt_fold_2027", fold_alt, 2027, "retrained_LR"),
        ):
            a20, a50 = eval_k20_k50(s5_64, y5, g0, ptm_r5, f_vec)
            d20, d50 = eval_k20_k50(sf_64, yf, g0, ptm_far, f_vec)
            if f_lbl == "primary_fold_2026":
                l0_sc = oof_nest["L0_conf_0dist_Y5_raw"]
                l1_sc = oof_nest["L1_conf_D5_Y5_raw"]
                l3_sc = oof_nest["L3_conf_10all_Y5_raw"]
                la_sc = oof_prev["LR_all5"]
            else:
                l0_sc = fit_nested_lr_5fold(x_conf, y5, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, c_grid=c_grid, seed=f_seed)["oof_raw"]
                l1_sc = fit_nested_lr_5fold(x_l1, y5, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, c_grid=c_grid, seed=f_seed)["oof_raw"]
                l3_sc = fit_nested_lr_5fold(x_l3, y5, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, c_grid=c_grid, seed=f_seed)["oof_raw"]
                la_sc = fit_nested_lr_5fold(x_all5, yf, w, p_idx, f_vec, comp_ids, pidx_to_pdbs, c_grid=c_grid, seed=f_seed)["oof_raw"]
            l0_20, l0_50 = eval_k20_k50(l0_sc, y5, g0, ptm_r5, f_vec)
            l1_20, l1_50 = eval_k20_k50(l1_sc, y5, g0, ptm_r5, f_vec)
            l3_20, l3_50 = eval_k20_k50(l3_sc, y5, g0, ptm_r5, f_vec)
            la_20, la_50 = eval_k20_k50(la_sc, yf, g0, ptm_far, f_vec)
            robust_rows.append(
                {
                    "mode": mode,
                    "check_axis": "fold_split",
                    "setting": f_lbl,
                    "retrain_status": is_retrain,
                    "S5_r5_K20": round(a20, 4),
                    "Sf_far_K20": round(d20, 4),
                    "Delta_K20": round(d20 - a20, 4),
                    "S5_r5_K50": round(a50, 4),
                    "Sf_far_K50": round(d50, 4),
                    "Delta_K50": round(d50 - a50, 4),
                    "Delta50_minus_Delta20": round((d50 - a50) - (d20 - a20), 4),
                    "LR_L0_Y5_K20": round(l0_20, 4),
                    "LR_L1_Y5_K20": round(l1_20, 4),
                    "LR_L3_Y5_K20": round(l3_20, 4),
                    "LR_all5_Yf_K20": round(la_20, 4),
                    "LR_all5_Yf_K50": round(la_50, 4),
                }
            )

        # 6b. Margin threshold delta in {0.0, 0.02, 0.05} WITH core LR retrained on each delta!
        for dv, dtag in ((0.02, "d002"), (0.05, "d005")):
            gd = d[f"G_{dtag}"]
            y5d = d[f"Y_r5_{dtag}"]
            yfd = d[f"Y_far_clip_{dtag}"]
            a20, a50 = eval_k20_k50(s5_64, y5d, gd, ptm_r5, fold_prim)
            d20, d50 = eval_k20_k50(sf_64, yfd, gd, ptm_far, fold_prim)
            l0_sc = fit_nested_lr_5fold(x_conf, y5d, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, c_grid=c_grid, seed=2026)["oof_raw"]
            l1_sc = fit_nested_lr_5fold(x_l1, y5d, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, c_grid=c_grid, seed=2026)["oof_raw"]
            l3_sc = fit_nested_lr_5fold(x_l3, y5d, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, c_grid=c_grid, seed=2026)["oof_raw"]
            la_sc = fit_nested_lr_5fold(x_all5, yfd, w, p_idx, fold_prim, comp_ids, pidx_to_pdbs, c_grid=c_grid, seed=2026)["oof_raw"]
            l0_20, _ = eval_k20_k50(l0_sc, y5d, gd, ptm_r5, fold_prim)
            l1_20, _ = eval_k20_k50(l1_sc, y5d, gd, ptm_r5, fold_prim)
            l3_20, _ = eval_k20_k50(l3_sc, y5d, gd, ptm_r5, fold_prim)
            la_20, la_50 = eval_k20_k50(la_sc, yfd, gd, ptm_far, fold_prim)
            robust_rows.append(
                {
                    "mode": mode,
                    "check_axis": "delta_threshold",
                    "setting": f"delta={dv:.2f}",
                    "retrain_status": "retrained_LR",
                    "S5_r5_K20": round(a20, 4),
                    "Sf_far_K20": round(d20, 4),
                    "Delta_K20": round(d20 - a20, 4),
                    "S5_r5_K50": round(a50, 4),
                    "Sf_far_K50": round(d50, 4),
                    "Delta_K50": round(d50 - a50, 4),
                    "Delta50_minus_Delta20": round((d50 - a50) - (d20 - a20), 4),
                    "LR_L0_Y5_K20": round(l0_20, 4),
                    "LR_L1_Y5_K20": round(l1_20, 4),
                    "LR_L3_Y5_K20": round(l3_20, 4),
                    "LR_all5_Yf_K20": round(la_20, 4),
                    "LR_all5_Yf_K50": round(la_50, 4),
                }
            )

        # 6c. Distance tie-break seeds (rescore rules)
        for sd_sel in sel_tie_seeds:
            if sd_sel == 20261213:
                sf_s, yf_s, ptm_f_s = sf_64, yf, ptm_far
            else:
                tp_alt = np.empty((len(yf), 5), dtype=np.uint64)
                for gi in range(len(yf)):
                    u_s = str(uids[p_idx[gi]])
                    c_s = str(conds[gi])
                    sd_i = int(seeds[gi])
                    for sp in range(5):
                        tp_alt[gi, sp] = canonical_tie_priority(sd_sel, canonical_candidate_id(u_s, mode, c_s, sd_i, sp))
                rc_s = compute_rank_orders_and_far(plddt64, d_clip64, tp_alt)
                far_s = rc_s["far_idx"]
                yf_s = evaluate_pair_y(state0, rc_s["rank_order"][:, 0], far_s)
                ptm_f_s = ptm64[rows_i, far_s]
                sf_s = d_clip64[rows_i, r1, far_s] * np.minimum(ptm64[rows_i, r1], ptm_f_s)
            a20, a50 = wf_pts["A_S5_r5"][20]["expected_hits"], wf_pts["A_S5_r5"][50]["expected_hits"]
            d20, d50 = eval_k20_k50(sf_s, yf_s, g0, ptm_f_s, fold_prim)
            robust_rows.append(
                {
                    "mode": mode,
                    "check_axis": "selection_tie_seed",
                    "setting": f"tie_seed={sd_sel}",
                    "retrain_status": "rescore_only_rules",
                    "S5_r5_K20": round(a20, 4),
                    "Sf_far_K20": round(d20, 4),
                    "Delta_K20": round(d20 - a20, 4),
                    "S5_r5_K50": round(a50, 4),
                    "Sf_far_K50": round(d50, 4),
                    "Delta_K50": round(d50 - a50, 4),
                    "Delta50_minus_Delta20": round((d50 - a50) - (d20 - a20), 4),
                    "LR_L0_Y5_K20": "NA",
                    "LR_L1_Y5_K20": "NA",
                    "LR_L3_Y5_K20": "NA",
                    "LR_all5_Yf_K20": "NA",
                    "LR_all5_Yf_K50": "NA",
                }
            )

        # 6d. Drop highest-contribution component (largest |Delta_W(far - r5)|) & top positive far contributor
        comp_dw: dict[int, float] = {}
        for pi in range(107):
            cid = int(comp_ids[pi])
            sl = slice(int(offs[pi]), int(offs[pi + 1]))
            comp_dw[cid] = comp_dw.get(cid, 0.0) + float(np.sum(w[sl] * (yf[sl].astype(np.float64) - y5[sl].astype(np.float64))))
        top_pos_cid = max(comp_dw.keys(), key=lambda c: comp_dw[c])
        top_neg_cid = min(comp_dw.keys(), key=lambda c: comp_dw[c])
        for drop_lbl, drop_cid in (("drop_top_pos_far_comp", top_pos_cid), ("drop_top_neg_far_comp", top_neg_cid)):
            mems = ";".join(str(uids[i]) for i in range(107) if int(comp_ids[i]) == drop_cid)
            f_drop = np.where(comp_ids == drop_cid, -1, fold_prim)
            a20, a50 = eval_k20_k50(s5_64, y5, g0, ptm_r5, f_drop)
            d20, d50 = eval_k20_k50(sf_64, yf, g0, ptm_far, f_drop)
            la20, la50 = eval_k20_k50(oof_prev["LR_all5"], yf, g0, ptm_far, f_drop)
            robust_rows.append(
                {
                    "mode": mode,
                    "check_axis": "leave_high_contrib_component",
                    "setting": f"{drop_lbl}:{mems}(dW={comp_dw[drop_cid]:+.3f})",
                    "retrain_status": "rescore_only_fold_size_changed",
                    "S5_r5_K20": round(a20, 4),
                    "Sf_far_K20": round(d20, 4),
                    "Delta_K20": round(d20 - a20, 4),
                    "S5_r5_K50": round(a50, 4),
                    "Sf_far_K50": round(d50, 4),
                    "Delta_K50": round(d50 - a50, 4),
                    "Delta50_minus_Delta20": round((d50 - a50) - (d20 - a20), 4),
                    "LR_L0_Y5_K20": "NA",
                    "LR_L1_Y5_K20": "NA",
                    "LR_L3_Y5_K20": "NA",
                    "LR_all5_Yf_K20": round(la20, 4),
                    "LR_all5_Yf_K50": round(la50, 4),
                }
            )

        # 6e. Global merged OOF allocation check (strictly separate from within-fold!)
        ga20, ga50 = float(glob_cache["A_S5_r5"][20]), float(glob_cache["A_S5_r5"][50])
        gd20, gd50 = float(glob_cache["D_Sf_far"][20]), float(glob_cache["D_Sf_far"][50])
        gla20, gla50 = float(glob_cache["LR_all5_far"][20]), float(glob_cache["LR_all5_far"][50])
        robust_rows.append(
            {
                "mode": mode,
                "check_axis": "global_merged_oof_allocation",
                "setting": "global_K20_K50_separate_scale",
                "retrain_status": "rescore_global_oof",
                "S5_r5_K20": round(ga20, 4),
                "Sf_far_K20": round(gd20, 4),
                "Delta_K20": round(gd20 - ga20, 4),
                "S5_r5_K50": round(ga50, 4),
                "Sf_far_K50": round(gd50, 4),
                "Delta_K50": round(gd50 - ga50, 4),
                "Delta50_minus_Delta20": round((gd50 - ga50) - (gd20 - ga20), 4),
                "LR_L0_Y5_K20": round(float(glob_cache["LR_L0_Y5_r5"][20]), 4),
                "LR_L1_Y5_K20": round(float(glob_cache["LR_L1_Y5_r5"][20]), 4),
                "LR_L3_Y5_K20": round(float(glob_cache["LR_L3_Y5_r5"][20]), 4),
                "LR_all5_Yf_K20": round(gla20, 4),
                "LR_all5_Yf_K50": round(gla50, 4),
            }
        )

        # 7. Dedicated clustering high-budget rules vs supervised table (Sec 2 line 43)
        if mode == "clustering":
            for K_v in (20, 35, 50, 60, 70, 80, 90, 100, 105, 107):
                row_hi = {"mode": mode, "K": K_v}
                for sid_c in (
                    "gap_Q5_r5", "A_S5_r5", "C_S5_far", "D_Sf_far",
                    "LR_L0_Y5_r5", "LR_L1_Y5_r5", "LR_L2_Y5_r5", "LR_L3_Y5_r5",
                    "LR_L3_Yf_far", "LR_pair_far", "LR_all5_far", "HGBDT_all5_far", "DeepSets_ens3_far",
                ):
                    row_hi[sid_c] = round(wf_pts[sid_c][K_v]["expected_hits"], 4)
                row_hi["best_rule_K"] = round(max(row_hi["gap_Q5_r5"], row_hi["A_S5_r5"], row_hi["C_S5_far"], row_hi["D_Sf_far"]), 4)
                row_hi["LR_all5_minus_Sf"] = round(row_hi["LR_all5_far"] - row_hi["D_Sf_far"], 4)
                row_hi["DeepSets_minus_Sf"] = round(row_hi["DeepSets_ens3_far"] - row_hi["D_Sf_far"], 4)
                clustering_hi_rows.append(row_hi)

        print(
            f"  [{mode}] Sec 2 done in {time.time() - t_m:.2f}s | "
            f"Delta(20)={sign_flip_summary[mode]['S5_vs_Sf_Delta20']:+.4f}, "
            f"Delta(50)={sign_flip_summary[mode]['S5_vs_Sf_Delta50']:+.4f}, "
            f"Delta(50-20)={sign_flip_summary[mode]['S5_vs_Sf_Delta50_minus_20']:+.4f}, "
            f"flip={sign_flip_summary[mode]['S5_vs_Sf_first_sign_flip']}"
        )

    tradeoff_rows, sign_flip_summary = build_hit_risk_tradeoff_and_global_flip_from_curves(
        within_grid_rows, global_grid_rows, sign_flip_summary
    )
    sup_risk_boot_rows = compute_supervised_decay_and_risk_bootstrap(
        within_grid_rows, n_boot=n_boot, boot_seed=boot_seed, budget_tie_seed=budget_tie_seed
    )
    write_csv(TBL_DIR / "budget_within_fold_curves.csv", within_grid_rows)
    write_csv(TBL_DIR / "budget_global_oof_curves.csv", global_grid_rows)
    write_csv(TBL_DIR / "budget_hits_vs_low_confidence_risk_tradeoff.csv", tradeoff_rows)
    write_csv(TBL_DIR / "budget_supervised_decay_and_risk_bootstrap_B10000.csv", sup_risk_boot_rows)
    write_csv(TBL_DIR / "budget_crossing_bootstrap_B10000.csv", cross_boot_rows)
    write_csv(TBL_DIR / "budget_bootstrap_round_and_B_audit.csv", boot_audit_rows)
    write_csv(TBL_DIR / "budget_divergence_audit.csv", div_audit_rows)
    write_csv(TBL_DIR / "budget_crossing_robustness.csv", robust_rows)
    write_csv(TBL_DIR / "clustering_high_budget_rules_vs_supervised.csv", clustering_hi_rows)
    (TBL_DIR / "budget_sign_flip_descriptive.json").write_text(
        json.dumps(sign_flip_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_bs_log(
        "run_budget_crossing_analysis.py",
        f"{sys.executable} scripts/run_budget_crossing_analysis.py",
        elapsed,
        peak_mb,
        note=(
            f"Full K=0..105,107 crossing, global OOF, divergence, hit-risk trade-off, "
            f"B={n_boot} (primary R_boot=1000 [0,1000) + R_boot=10000 full verify + batch2 + B=2000), and robustness completed."
        ),
    )
    print(f"Section 2 budget crossing analysis completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
