#!/usr/bin/env python3
"""Task 09 (Fixed-group & Tail Risk part):
- On identical G=0 groups (and G=1 control, plus selection-divergence subsets), compare r2, r5, far
  as the 2nd candidate on unclassified rate, best ref TM, single-candidate pTM<0.5, pair Q<0.5,
  pLDDT<70, MolProbity (median/P90/P95/P99, MP>3, missing), and paired within-group differences.
- Global weighted top 10% and per-protein top 10% of D_far and gap (freezing threshold & tie-break
  BEFORE inspecting G), reporting G=0 share and within-tail G=0 quality differences.
(Post-budget actual-selection risk under Task 10 OOF rankings is appended in run_10_budget_models_and_audits.py.)
"""
from __future__ import annotations

import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import append_run_log, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    """Compute exact weighted quantiles on finite values."""
    fin = np.isfinite(values) & (weights > 0)
    if not np.any(fin):
        return [float("nan")] * len(qs)
    v = values[fin]
    w = weights[fin]
    order = np.argsort(v, kind="mergesort")
    v = v[order]
    w = w[order]
    cw = np.cumsum(w)
    cw = cw / cw[-1]
    return [float(np.interp(q, cw, v)) for q in qs]


def compute_cand_quality_stats(
    mask: np.ndarray,
    cand_idx: np.ndarray,
    r1_idx: np.ndarray,
    state: np.ndarray,
    tm1: np.ndarray,
    tm2: np.ndarray,
    ptm: np.ndarray,
    plddt: np.ndarray,
    mp: np.ndarray,
    w: np.ndarray,
) -> dict:
    """Compute weighted & raw quality statistics for selected 2nd candidate on mask."""
    idx_g = np.where(mask)[0]
    n_g = len(idx_g)
    w_m = w[idx_g]
    w_sum = float(np.sum(w_m))
    if n_g == 0 or w_sum <= 0.0:
        return {"n_groups": 0, "W_sum": 0.0}

    c2 = cand_idx[idx_g]
    c1 = r1_idx[idx_g]
    st2 = state[idx_g, c2]
    btm2 = np.maximum(tm1[idx_g, c2], tm2[idx_g, c2])
    ptm2 = ptm[idx_g, c2]
    q_pair = np.minimum(ptm[idx_g, c1], ptm2)
    pld2 = plddt[idx_g, c2]
    mp2 = mp[idx_g, c2]

    unc = (st2 == 0).astype(np.float64)
    low_ptm = (ptm2 < 0.5).astype(np.float64)
    low_q = (q_pair < 0.5).astype(np.float64)
    low_pld = (pld2 < 70.0).astype(np.float64)
    mp_fin = np.isfinite(mp2)
    mp_miss = int(np.sum(~mp_fin))
    mp_gt3_mask = mp_fin & (mp2 > 3.0)
    w_mp_fin = float(np.sum(w_m[mp_fin]))

    btm_med = weighted_quantiles(btm2, w_m, (0.5,))[0]
    mp_q50, mp_q90, mp_q95, mp_q99 = weighted_quantiles(mp2, w_m, (0.50, 0.90, 0.95, 0.99))

    return {
        "n_groups": n_g,
        "W_sum": round(w_sum, 6),
        "unclassified_raw_cnt": int(np.sum(unc)),
        "unclassified_weighted_rate": round(float(np.sum(w_m * unc) / w_sum), 6),
        "best_ref_TM_weighted_mean": round(float(np.sum(w_m * btm2) / w_sum), 6),
        "best_ref_TM_weighted_median": round(btm_med, 6),
        "single_ptm_lt0p5_raw_cnt": int(np.sum(low_ptm)),
        "single_ptm_lt0p5_weighted_rate": round(float(np.sum(w_m * low_ptm) / w_sum), 6),
        "pair_Q_lt0p5_raw_cnt": int(np.sum(low_q)),
        "pair_Q_lt0p5_weighted_rate": round(float(np.sum(w_m * low_q) / w_sum), 6),
        "single_plddt_lt70_raw_cnt": int(np.sum(low_pld)),
        "single_plddt_lt70_weighted_rate": round(float(np.sum(w_m * low_pld) / w_sum), 6),
        "MP_median": round(mp_q50, 4) if np.isfinite(mp_q50) else "NA",
        "MP_P90": round(mp_q90, 4) if np.isfinite(mp_q90) else "NA",
        "MP_P95": round(mp_q95, 4) if np.isfinite(mp_q95) else "NA",
        "MP_P99": round(mp_q99, 4) if np.isfinite(mp_q99) else "NA",
        "MP_gt3_raw_cnt": int(np.sum(mp_gt3_mask)),
        "MP_gt3_weighted_rate": round(float(np.sum(w_m[mp_gt3_mask]) / w_mp_fin), 6) if w_mp_fin > 0 else "NA",
        "MP_missing_cnt": mp_miss,
    }


def compute_paired_diff_stats(
    mask: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    r1_idx: np.ndarray,
    state: np.ndarray,
    tm1: np.ndarray,
    tm2: np.ndarray,
    ptm: np.ndarray,
    plddt: np.ndarray,
    mp: np.ndarray,
    w: np.ndarray,
) -> dict:
    """Within-group paired difference (a - b) on mask."""
    idx_g = np.where(mask)[0]
    w_m = w[idx_g]
    w_sum = float(np.sum(w_m))
    if len(idx_g) == 0 or w_sum <= 0:
        return {"n_groups": 0, "W_sum": 0.0}
    a = idx_a[idx_g]
    b = idx_b[idx_g]
    c1 = r1_idx[idx_g]

    d_unc = ((state[idx_g, a] == 0).astype(float) - (state[idx_g, b] == 0).astype(float))
    d_btm = np.maximum(tm1[idx_g, a], tm2[idx_g, a]) - np.maximum(tm1[idx_g, b], tm2[idx_g, b])
    d_ptm = ptm[idx_g, a] - ptm[idx_g, b]
    d_low_ptm = (ptm[idx_g, a] < 0.5).astype(float) - (ptm[idx_g, b] < 0.5).astype(float)
    d_low_q = (np.minimum(ptm[idx_g, c1], ptm[idx_g, a]) < 0.5).astype(float) - (
        np.minimum(ptm[idx_g, c1], ptm[idx_g, b]) < 0.5
    ).astype(float)
    d_pld = plddt[idx_g, a] - plddt[idx_g, b]
    d_low_pld = (plddt[idx_g, a] < 70.0).astype(float) - (plddt[idx_g, b] < 70.0).astype(float)
    mp_a = mp[idx_g, a]
    mp_b = mp[idx_g, b]
    fin = np.isfinite(mp_a) & np.isfinite(mp_b)
    w_fin = float(np.sum(w_m[fin]))
    d_mp = float(np.sum(w_m[fin] * (mp_a[fin] - mp_b[fin])) / w_fin) if w_fin > 0 else float("nan")
    d_mp3 = (
        float(np.sum(w_m[fin] * ((mp_a[fin] > 3.0).astype(float) - (mp_b[fin] > 3.0).astype(float))) / w_fin)
        if w_fin > 0
        else float("nan")
    )

    return {
        "n_groups": len(idx_g),
        "W_sum": round(w_sum, 6),
        "frac_different_candidate": round(float(np.sum(w_m * (a != b)) / w_sum), 6),
        "diff_unclassified_rate": round(float(np.sum(w_m * d_unc) / w_sum), 6),
        "diff_best_ref_TM_mean": round(float(np.sum(w_m * d_btm) / w_sum), 6),
        "diff_single_pTM_mean": round(float(np.sum(w_m * d_ptm) / w_sum), 6),
        "diff_single_pTM_lt0p5_rate": round(float(np.sum(w_m * d_low_ptm) / w_sum), 6),
        "diff_pair_Q_lt0p5_rate": round(float(np.sum(w_m * d_low_q) / w_sum), 6),
        "diff_single_pLDDT_mean": round(float(np.sum(w_m * d_pld) / w_sum), 4),
        "diff_single_pLDDT_lt70_rate": round(float(np.sum(w_m * d_low_pld) / w_sum), 6),
        "diff_MP_mean": round(d_mp, 4) if np.isfinite(d_mp) else "NA",
        "diff_MP_gt3_rate": round(d_mp3, 6) if np.isfinite(d_mp3) else "NA",
    }


def make_group_tie_order(uniprot_ids: np.ndarray, p_idx: np.ndarray, conds: np.ndarray, seeds: np.ndarray, mode: str, tie_seed: int = 20261213) -> np.ndarray:
    """Deterministic label-free uint64 tie-breaker per group for freezing tail boundaries."""
    n = len(p_idx)
    out = np.empty(n, dtype=np.uint64)
    for g in range(n):
        s = f"{tie_seed}|{mode}|{uniprot_ids[p_idx[g]]}|{conds[g]}|{int(seeds[g])}"
        out[g] = int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big", signed=False)
    return out


def select_global_weighted_top10pct(score: np.ndarray, w: np.ndarray, grp_tie: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Select top 10% by original protein-equal weights (target weight = 0.10 * sum(w)) with frozen
    deterministic group tie-breaking BEFORE inspecting G.
    """
    target_w = 0.10 * float(np.sum(w))
    order = np.lexsort((grp_tie, score))[::-1]
    cw = np.cumsum(w[order])
    cutoff_pos = int(np.searchsorted(cw, target_w, side="left"))
    # Include through cutoff_pos so weight is >= target_w (for uniform w=1/200, cw[2139] == 10.7 exact!)
    if cutoff_pos > 0 and abs(cw[cutoff_pos - 1] - target_w) < 1e-12:
        cutoff_pos -= 1
    chosen = order[: cutoff_pos + 1]
    thr = float(score[order[cutoff_pos]])
    n_at_thr = int(np.sum(score == thr))
    mask = np.zeros(len(score), dtype=bool)
    mask[chosen] = True
    return mask, thr, n_at_thr


def select_per_protein_top10pct(score: np.ndarray, offs: np.ndarray, grp_tie: np.ndarray) -> np.ndarray:
    """Select top 10% groups within each protein independently (round(0.10*n_p), exact 20 for n_p=200)."""
    mask = np.zeros(len(score), dtype=bool)
    for p in range(len(offs) - 1):
        s0, s1 = int(offs[p]), int(offs[p + 1])
        np_g = s1 - s0
        k = max(1, int(round(0.10 * np_g)))
        ord_p = np.lexsort((grp_tie[s0:s1], score[s0:s1]))[::-1]
        mask[s0 + ord_p[:k]] = True
    return mask


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    cache_dir = CS_ROOT / "results" / "cache"
    tbl_dir = CS_ROOT / "results" / "tables"

    fixed_quality_rows = []
    paired_diff_rows = []
    tail_summary_rows = []
    tail_g0_quality_rows = []
    tail_g0_diff_rows = []

    for mode in MODES_ALL:
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        uniprot_ids = d["uniprot_ids"]
        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        conds = d["group_condition"]
        seeds = d["group_seed"]
        w = d["group_weight"]
        plddt = d["plddt64"]
        ptm = d["ptm64"]
        mp = d["molprobity64"]
        tm1 = d["tm_ref1_64"]
        tm2 = d["tm_ref2_64"]
        d_clip = d["d_clip64"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        r2 = rank_order[:, 1]
        r5 = rank_order[:, 4]
        far = d["far_idx_clip"]
        state = d["state_d000"]
        g_lbl = d["G_d000"]

        rows = np.arange(len(g_lbl))
        d_far = d_clip[rows, r1, far]
        gap = plddt[rows, r1] - plddt[rows, r5]

        # 1. Fixed-group G=0, G=1, and selection-diff subsets
        subsets = [
            ("G0_all", g_lbl == 0),
            ("G1_all", g_lbl == 1),
            ("G0_r5_ne_far", (g_lbl == 0) & (r5 != far)),
            ("G1_r5_ne_far", (g_lbl == 1) & (r5 != far)),
            ("G0_r2_ne_far", (g_lbl == 0) & (r2 != far)),
            ("G0_r2_ne_r5", (g_lbl == 0) & (r2 != r5)),
        ]
        cand_map = {"r2": r2, "r5": r5, "far": far}

        for sname, smask in subsets:
            for cname, cidx in cand_map.items():
                st = compute_cand_quality_stats(smask, cidx, r1, state, tm1, tm2, ptm, plddt, mp, w)
                fixed_quality_rows.append({"mode": mode, "subset": sname, "candidate2": cname, **st})
            for p_lbl, ca, cb in [("far_minus_r2", far, r2), ("r5_minus_r2", r5, r2), ("far_minus_r5", far, r5)]:
                pd = compute_paired_diff_stats(smask, ca, cb, r1, state, tm1, tm2, ptm, plddt, mp, w)
                paired_diff_rows.append({"mode": mode, "subset": sname, "contrast": p_lbl, **pd})

        # 2. High-divergence tails (frozen BEFORE inspecting G!)
        grp_tie = make_group_tie_order(uniprot_ids, p_idx, conds, seeds, mode)
        g_top_d, thr_d, ntie_d = select_global_weighted_top10pct(d_far, w, grp_tie)
        g_top_gap, thr_gap, ntie_gap = select_global_weighted_top10pct(gap, w, grp_tie)
        pp_top_d = select_per_protein_top10pct(d_far, offs, grp_tie)
        pp_top_gap = select_per_protein_top10pct(gap, offs, grp_tie)

        tails = [
            ("global_top10pct_D_far", g_top_d, thr_d, ntie_d, d_far),
            ("global_top10pct_gap", g_top_gap, thr_gap, ntie_gap, gap),
            ("per_protein_top10pct_D_far", pp_top_d, float("nan"), -1, d_far),
            ("per_protein_top10pct_gap", pp_top_gap, float("nan"), -1, gap),
        ]
        for tname, tmask, thr, ntie, sig in tails:
            w_t = float(np.sum(w[tmask]))
            g0_t = tmask & (g_lbl == 0)
            g1_t = tmask & (g_lbl == 1)
            w_g0_t = float(np.sum(w[g0_t]))
            q_far_t = np.minimum(ptm[rows, r1], ptm[rows, far])
            q_r5_t = np.minimum(ptm[rows, r1], ptm[rows, r5])
            tail_summary_rows.append(
                {
                    "mode": mode,
                    "tail_definition": tname,
                    "n_groups_in_tail": int(np.sum(tmask)),
                    "W_tail": round(w_t, 6),
                    "frozen_threshold": round(thr, 6) if np.isfinite(thr) else "per_protein",
                    "groups_tied_at_threshold": ntie if ntie >= 0 else "per_protein",
                    "tail_signal_weighted_mean": round(float(np.sum(w[tmask] * sig[tmask]) / w_t), 5),
                    "G0_raw_cnt": int(np.sum(g0_t)),
                    "G0_weighted_frac": round(w_g0_t / w_t, 6),
                    "G1_weighted_frac": round(float(np.sum(w[g1_t]) / w_t), 6),
                    "Q_far_lt0p5_weighted_frac_in_tail": round(float(np.sum(w[tmask] * (q_far_t[tmask] < 0.5)) / w_t), 6),
                    "Q_r5_lt0p5_weighted_frac_in_tail": round(float(np.sum(w[tmask] * (q_r5_t[tmask] < 0.5)) / w_t), 6),
                }
            )
            for cname, cidx in cand_map.items():
                st = compute_cand_quality_stats(g0_t, cidx, r1, state, tm1, tm2, ptm, plddt, mp, w)
                tail_g0_quality_rows.append({"mode": mode, "tail_definition": tname, "candidate2": cname, **st})
            for p_lbl, ca, cb in [("far_minus_r2", far, r2), ("r5_minus_r2", r5, r2), ("far_minus_r5", far, r5)]:
                pd = compute_paired_diff_stats(g0_t, ca, cb, r1, state, tm1, tm2, ptm, plddt, mp, w)
                tail_g0_diff_rows.append({"mode": mode, "tail_definition": tname, "contrast": p_lbl, **pd})

    def write_csv(path: Path, rows_list: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            w_csv = csv.DictWriter(f, fieldnames=list(rows_list[0].keys()))
            w_csv.writeheader()
            w_csv.writerows(rows_list)

    write_csv(tbl_dir / "09_fixed_group_quality_comparison.csv", fixed_quality_rows)
    write_csv(tbl_dir / "09_fixed_group_paired_quality_diffs.csv", paired_diff_rows)
    write_csv(tbl_dir / "09_high_tail_risk_summary.csv", tail_summary_rows)
    write_csv(tbl_dir / "09_high_tail_G0_quality_comparison.csv", tail_g0_quality_rows)
    write_csv(tbl_dir / "09_high_tail_G0_paired_diffs.csv", tail_g0_diff_rows)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_run_log(
        "run_09_quality_and_tails.py",
        f"{sys.executable} scripts/run_09_quality_and_tails.py",
        elapsed,
        peak_mb,
    )
    print(f"Task 09 (fixed G=0 & high tails) completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")
    print("\n--- G=0 Fixed-Group Quality (r2 vs r5 vs far) ---")
    for r in fixed_quality_rows:
        if r["subset"] == "G0_all":
            print(
                f"  {r['mode']:15s} | {r['candidate2']:3s} | unclass={100*r['unclassified_weighted_rate']:5.2f}% | "
                f"bestTM={r['best_ref_TM_weighted_mean']:.4f} | pTM<0.5={100*r['single_ptm_lt0p5_weighted_rate']:5.2f}% | "
                f"pLDDT<70={100*r['single_plddt_lt70_weighted_rate']:5.2f}% | MP_med={r['MP_median']:.2f} (MP>3={100*r['MP_gt3_weighted_rate']:5.2f}%)"
            )
    print("\n--- High-Divergence Tails (G=0 & Q<0.50) ---")
    for r in tail_summary_rows:
        print(
            f"  {r['mode']:15s} | {r['tail_definition']:26s} | G=0={100*r['G0_weighted_frac']:5.2f}% | "
            f"Q_far<0.5={100*r['Q_far_lt0p5_weighted_frac_in_tail']:5.2f}% | Q_r5<0.5={100*r['Q_r5_lt0p5_weighted_frac_in_tail']:5.2f}%"
        )


if __name__ == "__main__":
    main()
