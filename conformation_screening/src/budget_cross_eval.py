"""Multi-budget evaluation, divergence auditing, and exact fast component-stratified paired bootstrap.

Supports:
- Equal-quota within-fold budget grid K = 0, 5, 10, ..., 5*min_fold_size plus full endpoint K = N_total.
- Global merged OOF budget curve K = 0..N_total (strictly separate table; never subtracted from within-fold).
- Per-K quality risk counts: G=0, second-candidate pTM < 0.5, and intersection (G=0 & pTM(c2) < 0.5).
- Divergence audit on selected K slots (r5 != far, both_hit, both_miss, only_r5, only_far) with exact
  algebraic verification: only_far - only_r5 == H(rank, far, K) - H(rank, r5, K).
- Exact lexicographic pre-sorted multiplicity-walk Numba bootstrap (B=10,000 on up to all 10,000 rounds)
  computing Hits@K for multiple K simultaneously inside each bootstrap draw, enabling exact paired
  cross-budget contrasts Delta(50) - Delta(20) and 2x2 interaction I = (D-B)-(C-A) inside each draw.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from src.sampling_and_eval import (
    _round_boundary_jitter,
    exact_random_budget_curve_ragged,
    generate_component_stratified_boot_draws,
)


def evaluate_within_folds_budget_grid(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    g_flat: np.ndarray,
    ptm_c2_flat: np.ndarray,
    protein_offsets: np.ndarray,
    fold_ids_per_prot: np.ndarray,
    schedule_global: np.ndarray,
    chunk_rounds: int = 500,
    budget_tie_seed: int = 13344,
) -> dict[str, Any]:
    """Evaluate a (ranking_score, review_target_c2, label_Y) strategy over ALL equal-quota within-fold
    budgets k_per_fold = 0..min_fold_size (K = 0, 5, ..., 5*min_fold_size) plus full review K = N_total.

    Returns exact expected hits, precision, target-full retention, pool-G retention, and risk counts
    (G=0, pTM(c2)<0.5, and G=0 & pTM(c2)<0.5) at every budget point.
    """
    scores = np.asarray(scores_flat, dtype=np.float64)
    y = np.asarray(y_flat, dtype=np.float64)
    g0_ind = (np.asarray(g_flat, dtype=np.int8) == 0).astype(np.float64)
    low_ptm_ind = (np.asarray(ptm_c2_flat, dtype=np.float64) < 0.5).astype(np.float64)
    g0_low_ind = g0_ind * low_ptm_ind

    folds = np.asarray(fold_ids_per_prot, dtype=np.int64)
    unique_folds = sorted(int(x) for x in np.unique(folds) if int(x) >= 0)
    n_folds = len(unique_folds)
    n_rounds = int(schedule_global.shape[0])

    fold_prots = [np.where(folds == f_id)[0] for f_id in unique_folds]
    fold_sizes = [len(p_sub) for p_sub in fold_prots]
    min_fold_size = min(fold_sizes)
    n_total = sum(fold_sizes)

    # Accumulate sums across folds for k = 0..min_fold_size (equal quota) + full endpoint
    eq_hits = np.zeros(min_fold_size + 1, dtype=np.float64)
    eq_g0 = np.zeros(min_fold_size + 1, dtype=np.float64)
    eq_low_ptm = np.zeros(min_fold_size + 1, dtype=np.float64)
    eq_g0_low = np.zeros(min_fold_size + 1, dtype=np.float64)

    full_hits = 0.0
    full_g0 = 0.0
    full_low_ptm = 0.0
    full_g0_low = 0.0

    fold_hits_by_k: dict[int, list[float]] = {k: [] for k in range(min_fold_size + 1)}

    for f_id, p_sub in zip(unique_folds, fold_prots):
        nf = len(p_sub)
        sched = schedule_global[:, p_sub]

        f_hits_sum = np.zeros(nf + 1, dtype=np.float64)
        f_g0_sum = np.zeros(nf + 1, dtype=np.float64)
        f_lp_sum = np.zeros(nf + 1, dtype=np.float64)
        f_g0lp_sum = np.zeros(nf + 1, dtype=np.float64)

        for start in range(0, n_rounds, chunk_rounds):
            end = min(start + chunk_rounds, n_rounds)
            m = end - start
            g_chunk = sched[start:end].T  # [nf, m]
            s_chunk = scores[g_chunk]
            jitter = _round_boundary_jitter(nf, start, m, budget_tie_seed, 100 + f_id, p_sub)
            orders = np.lexsort((jitter, s_chunk), axis=0)[::-1, :]  # [nf, m]
            g_ord = np.take_along_axis(g_chunk, orders, axis=0)

            f_hits_sum[1:] += np.sum(np.cumsum(y[g_ord], axis=0), axis=1)
            f_g0_sum[1:] += np.sum(np.cumsum(g0_ind[g_ord], axis=0), axis=1)
            f_lp_sum[1:] += np.sum(np.cumsum(low_ptm_ind[g_ord], axis=0), axis=1)
            f_g0lp_sum[1:] += np.sum(np.cumsum(g0_low_ind[g_ord], axis=0), axis=1)

        f_hits_mean = f_hits_sum / float(n_rounds)
        f_g0_mean = f_g0_sum / float(n_rounds)
        f_lp_mean = f_lp_sum / float(n_rounds)
        f_g0lp_mean = f_g0lp_sum / float(n_rounds)

        eq_hits += f_hits_mean[: min_fold_size + 1]
        eq_g0 += f_g0_mean[: min_fold_size + 1]
        eq_low_ptm += f_lp_mean[: min_fold_size + 1]
        eq_g0_low += f_g0lp_mean[: min_fold_size + 1]

        for k in range(min_fold_size + 1):
            fold_hits_by_k[k].append(float(f_hits_mean[k]))

        full_hits += float(f_hits_mean[nf])
        full_g0 += float(f_g0_mean[nf])
        full_low_ptm += float(f_lp_mean[nf])
        full_g0_low += float(f_g0lp_mean[nf])

    # Pool G full expectation on the exact same proteins & rounds (also exact analytical)
    all_p = np.concatenate(fold_prots)
    pool_g_full_exact = float(exact_random_budget_curve_ragged(g_flat, protein_offsets, protein_indices=all_p)[-1])
    target_y_full_exact = float(exact_random_budget_curve_ragged(y_flat, protein_offsets, protein_indices=all_p)[-1])

    # Check exact non-decreasing and K=0 invariance
    if float(eq_hits[0]) != 0.0:
        raise AssertionError(f"Non-zero hits at K=0: {eq_hits[0]}")
    if np.any(np.diff(eq_hits) < -1e-12):
        raise AssertionError("Non-monotonic equal-quota within-fold hits curve")
    if full_hits < float(eq_hits[-1]) - 1e-12:
        raise AssertionError(f"Full hits {full_hits} < equal-quota max {eq_hits[-1]}")

    points: list[dict[str, Any]] = []
    for k in range(min_fold_size + 1):
        K = n_folds * k
        h = float(eq_hits[k])
        points.append(
            {
                "budget_type": "equal_quota_within_fold",
                "k_per_fold": k,
                "K": K,
                "expected_hits": h,
                "precision": (h / float(K)) if K > 0 else float("nan"),
                "retention_of_target_full": (h / full_hits) if full_hits > 0.0 else float("nan"),
                "retention_of_pool_G": (h / pool_g_full_exact) if pool_g_full_exact > 0.0 else float("nan"),
                "expected_G0_slots": float(eq_g0[k]),
                "expected_low_pTM_slots": float(eq_low_ptm[k]),
                "expected_G0_and_low_pTM_slots": float(eq_g0_low[k]),
                "fold_hits": fold_hits_by_k[k],
            }
        )
    # Append full review endpoint K = n_total
    points.append(
        {
            "budget_type": "full_review_endpoint",
            "k_per_fold": -1,
            "K": n_total,
            "expected_hits": full_hits,
            "precision": (full_hits / float(n_total)) if n_total > 0 else float("nan"),
            "retention_of_target_full": 1.0 if full_hits > 0.0 else float("nan"),
            "retention_of_pool_G": (full_hits / pool_g_full_exact) if pool_g_full_exact > 0.0 else float("nan"),
            "expected_G0_slots": full_g0,
            "expected_low_pTM_slots": full_low_ptm,
            "expected_G0_and_low_pTM_slots": full_g0_low,
            "fold_hits": None,
        }
    )

    return {
        "n_folds": n_folds,
        "fold_sizes": fold_sizes,
        "min_fold_size": min_fold_size,
        "n_total_proteins": n_total,
        "n_rounds": n_rounds,
        "full_hits_sim": full_hits,
        "target_y_full_exact": target_y_full_exact,
        "pool_g_full_exact": pool_g_full_exact,
        "points": points,
    }


def evaluate_global_oof_budget_grid(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    g_flat: np.ndarray,
    ptm_c2_flat: np.ndarray,
    protein_offsets: np.ndarray,
    schedule_global: np.ndarray,
    protein_indices: np.ndarray | None = None,
    chunk_rounds: int = 500,
    budget_tie_seed: int = 13344,
) -> dict[str, Any]:
    """Global merged OOF budget curve K=0..N_sub (separate table; never subtracted from within-fold)."""
    scores = np.asarray(scores_flat, dtype=np.float64)
    y = np.asarray(y_flat, dtype=np.float64)
    g0_ind = (np.asarray(g_flat, dtype=np.int8) == 0).astype(np.float64)
    low_ptm_ind = (np.asarray(ptm_c2_flat, dtype=np.float64) < 0.5).astype(np.float64)
    g0_low_ind = g0_ind * low_ptm_ind

    n_rounds, n_all = schedule_global.shape
    p_sub = np.arange(n_all, dtype=np.int64) if protein_indices is None else np.asarray(protein_indices, dtype=np.int64)
    n_sub = len(p_sub)
    sched = schedule_global[:, p_sub]

    hits_sum = np.zeros(n_sub + 1, dtype=np.float64)
    g0_sum = np.zeros(n_sub + 1, dtype=np.float64)
    lp_sum = np.zeros(n_sub + 1, dtype=np.float64)
    g0lp_sum = np.zeros(n_sub + 1, dtype=np.float64)

    for start in range(0, n_rounds, chunk_rounds):
        end = min(start + chunk_rounds, n_rounds)
        m = end - start
        g_chunk = sched[start:end].T
        s_chunk = scores[g_chunk]
        jitter = _round_boundary_jitter(n_sub, start, m, budget_tie_seed, 0, p_sub)
        orders = np.lexsort((jitter, s_chunk), axis=0)[::-1, :]
        g_ord = np.take_along_axis(g_chunk, orders, axis=0)

        hits_sum[1:] += np.sum(np.cumsum(y[g_ord], axis=0), axis=1)
        g0_sum[1:] += np.sum(np.cumsum(g0_ind[g_ord], axis=0), axis=1)
        lp_sum[1:] += np.sum(np.cumsum(low_ptm_ind[g_ord], axis=0), axis=1)
        g0lp_sum[1:] += np.sum(np.cumsum(g0_low_ind[g_ord], axis=0), axis=1)

    hits_m = hits_sum / float(n_rounds)
    g0_m = g0_sum / float(n_rounds)
    lp_m = lp_sum / float(n_rounds)
    g0lp_m = g0lp_sum / float(n_rounds)
    full_h = float(hits_m[-1])
    pool_g_exact = float(exact_random_budget_curve_ragged(g_flat, protein_offsets, protein_indices=p_sub)[-1])

    assert float(hits_m[0]) == 0.0
    assert not np.any(np.diff(hits_m) < -1e-12)

    return {
        "n_proteins": n_sub,
        "n_rounds": n_rounds,
        "expected_hits": hits_m,
        "precision": np.concatenate([[np.nan], hits_m[1:] / np.arange(1, n_sub + 1, dtype=np.float64)]),
        "retention_of_target_full": (hits_m / full_h) if full_h > 0.0 else np.full(n_sub + 1, np.nan),
        "retention_of_pool_G": (hits_m / pool_g_exact) if pool_g_exact > 0.0 else np.full(n_sub + 1, np.nan),
        "expected_G0_slots": g0_m,
        "expected_low_pTM_slots": lp_m,
        "expected_G0_and_low_pTM_slots": g0lp_m,
        "pool_g_full_exact": pool_g_exact,
    }


def audit_divergence_within_folds(
    scores_flat: np.ndarray,
    y_r5_flat: np.ndarray,
    y_far_flat: np.ndarray,
    r5_ne_far_flat: np.ndarray,
    fold_ids_per_prot: np.ndarray,
    schedule_global: np.ndarray,
    k_per_fold_list: list[int],
    chunk_rounds: int = 500,
    budget_tie_seed: int = 13344,
) -> list[dict[str, Any]]:
    """Audit r5 vs far divergence inside selected slots at each k_per_fold (+ full endpoint).

    Verifies exact identity:
      expected_only_far - expected_only_r5 == E[Y_far | selected] - E[Y_r5 | selected]
    """
    scores = np.asarray(scores_flat, dtype=np.float64)
    y5 = np.asarray(y_r5_flat, dtype=np.int8)
    yf = np.asarray(y_far_flat, dtype=np.int8)
    diff_id = np.asarray(r5_ne_far_flat, dtype=np.int8)

    both_hit = ((y5 == 1) & (yf == 1)).astype(np.float64)
    both_miss = ((y5 == 0) & (yf == 0)).astype(np.float64)
    only_r5 = ((y5 == 1) & (yf == 0)).astype(np.float64)
    only_far = ((y5 == 0) & (yf == 1)).astype(np.float64)
    diff_f = diff_id.astype(np.float64)
    diff_both_hit = ((diff_id == 1) & (y5 == 1) & (yf == 1)).astype(np.float64)
    diff_both_miss = ((diff_id == 1) & (y5 == 0) & (yf == 0)).astype(np.float64)

    folds = np.asarray(fold_ids_per_prot, dtype=np.int64)
    unique_folds = sorted(int(x) for x in np.unique(folds) if int(x) >= 0)
    n_folds = len(unique_folds)
    n_rounds = int(schedule_global.shape[0])
    fold_prots = [np.where(folds == f_id)[0] for f_id in unique_folds]
    min_fold_size = min(len(p) for p in fold_prots)
    n_total = sum(len(p) for p in fold_prots)

    valid_ks = [k for k in k_per_fold_list if 0 <= k <= min_fold_size]
    # Track cumulative stats per k in valid_ks plus full (-1)
    acc: dict[int, dict[str, float]] = {
        k: {
            "K": (n_folds * k) if k >= 0 else n_total,
            "r5_ne_far": 0.0,
            "both_hit": 0.0,
            "both_miss": 0.0,
            "only_r5": 0.0,
            "only_far": 0.0,
            "diff_both_hit": 0.0,
            "diff_both_miss": 0.0,
            "hits_r5": 0.0,
            "hits_far": 0.0,
        }
        for k in valid_ks + [-1]
    }

    for f_id, p_sub in zip(unique_folds, fold_prots):
        nf = len(p_sub)
        sched = schedule_global[:, p_sub]

        c_diff = np.zeros(nf + 1, dtype=np.float64)
        c_bh = np.zeros(nf + 1, dtype=np.float64)
        c_bm = np.zeros(nf + 1, dtype=np.float64)
        c_or5 = np.zeros(nf + 1, dtype=np.float64)
        c_ofar = np.zeros(nf + 1, dtype=np.float64)
        c_dbh = np.zeros(nf + 1, dtype=np.float64)
        c_dbm = np.zeros(nf + 1, dtype=np.float64)
        c_h5 = np.zeros(nf + 1, dtype=np.float64)
        c_hf = np.zeros(nf + 1, dtype=np.float64)

        for start in range(0, n_rounds, chunk_rounds):
            end = min(start + chunk_rounds, n_rounds)
            m = end - start
            g_chunk = sched[start:end].T
            s_chunk = scores[g_chunk]
            jitter = _round_boundary_jitter(nf, start, m, budget_tie_seed, 100 + f_id, p_sub)
            orders = np.lexsort((jitter, s_chunk), axis=0)[::-1, :]
            g_ord = np.take_along_axis(g_chunk, orders, axis=0)

            c_diff[1:] += np.sum(np.cumsum(diff_f[g_ord], axis=0), axis=1)
            c_bh[1:] += np.sum(np.cumsum(both_hit[g_ord], axis=0), axis=1)
            c_bm[1:] += np.sum(np.cumsum(both_miss[g_ord], axis=0), axis=1)
            c_or5[1:] += np.sum(np.cumsum(only_r5[g_ord], axis=0), axis=1)
            c_ofar[1:] += np.sum(np.cumsum(only_far[g_ord], axis=0), axis=1)
            c_dbh[1:] += np.sum(np.cumsum(diff_both_hit[g_ord], axis=0), axis=1)
            c_dbm[1:] += np.sum(np.cumsum(diff_both_miss[g_ord], axis=0), axis=1)
            c_h5[1:] += np.sum(np.cumsum(y5[g_ord].astype(np.float64), axis=0), axis=1)
            c_hf[1:] += np.sum(np.cumsum(yf[g_ord].astype(np.float64), axis=0), axis=1)

        inv_r = 1.0 / float(n_rounds)
        for k in valid_ks + [-1]:
            idx = nf if k == -1 else k
            d = acc[k]
            d["r5_ne_far"] += float(c_diff[idx]) * inv_r
            d["both_hit"] += float(c_bh[idx]) * inv_r
            d["both_miss"] += float(c_bm[idx]) * inv_r
            d["only_r5"] += float(c_or5[idx]) * inv_r
            d["only_far"] += float(c_ofar[idx]) * inv_r
            d["diff_both_hit"] += float(c_dbh[idx]) * inv_r
            d["diff_both_miss"] += float(c_dbm[idx]) * inv_r
            d["hits_r5"] += float(c_h5[idx]) * inv_r
            d["hits_far"] += float(c_hf[idx]) * inv_r

    out_rows = []
    for k in valid_ks + [-1]:
        d = acc[k]
        net_diff = d["only_far"] - d["only_r5"]
        hits_diff = d["hits_far"] - d["hits_r5"]
        if abs(net_diff - hits_diff) > 1e-9:
            raise AssertionError(f"Divergence identity failed at k={k}: {net_diff} vs {hits_diff}")
        outcome_changed = d["only_far"] + d["only_r5"]
        # Verify partition inside K slots
        slot_sum = d["both_hit"] + d["both_miss"] + d["only_r5"] + d["only_far"]
        if abs(slot_sum - float(d["K"])) > 1e-7:
            raise AssertionError(f"Slot partition mismatch at k={k}: {slot_sum} vs {d['K']}")
        out_rows.append(
            {
                "k_per_fold": k,
                "K": int(d["K"]),
                "expected_r5_ne_far": round(d["r5_ne_far"], 4),
                "expected_both_hit": round(d["both_hit"], 4),
                "expected_both_miss": round(d["both_miss"], 4),
                "expected_only_r5_hit": round(d["only_r5"], 4),
                "expected_only_far_hit": round(d["only_far"], 4),
                "expected_diff_both_hit": round(d["diff_both_hit"], 4),
                "expected_diff_both_miss": round(d["diff_both_miss"], 4),
                "expected_outcome_changed": round(outcome_changed, 4),
                "frac_outcome_changed_given_r5_ne_far": round(outcome_changed / d["r5_ne_far"], 4)
                if d["r5_ne_far"] > 0
                else float("nan"),
                "net_only_far_minus_only_r5": round(net_diff, 4),
                "hits_far_minus_hits_r5": round(hits_diff, 4),
                "identity_abs_err": f"{abs(net_diff - hits_diff):.2e}",
            }
        )
    return out_rows


@njit(cache=True)
def _boot_fold_multi_k_kernel(
    order_local: np.ndarray,   # [R, nf] int16: local protein index (0..nf-1) sorted descending per round
    y_ordered: np.ndarray,     # [R, n_targets, nf] int8: binary target values aligned with order_local
    counts_boot: np.ndarray,   # [B, nf] int16: multiplicity of each local protein in draw b
    k_vals: np.ndarray,        # [n_K] int32: strictly increasing k_per_fold targets (e.g., [2,4,7,10,14])
) -> np.ndarray:
    """Cache-optimal exact multiplicity-walk bootstrap kernel for one fold and one ranking score.

    Returns array of shape [n_targets, n_K, B] containing mean Hits@k over R rounds for each draw b.
    Exact equivalence to lexicographic sort with (score, base_jitter, copy_id) because all copies of
    the same protein share identical (score, base_jitter) and identical y[p, r].
    """
    n_rounds, nf = order_local.shape
    n_targets = y_ordered.shape[1]
    n_boot = counts_boot.shape[0]
    n_k = k_vals.shape[0]
    max_k = k_vals[n_k - 1]
    inv_r = 1.0 / float(n_rounds)

    # Integer accumulators (exact, no floating drift!) -> [n_targets, n_k, n_boot]
    acc = np.zeros((n_targets, n_k, n_boot), dtype=np.int64)
    # Reordered counts scratch per round is unnecessary; loop r outer so ord_r and y_r stay in registers
    for r in range(n_rounds):
        for b in range(n_boot):
            taken = 0
            ki = 0
            cur_k = k_vals[0]
            h0 = 0
            h1 = 0
            for j in range(nf):
                p_loc = order_local[r, j]
                cnt = counts_boot[b, p_loc]
                if cnt == 0:
                    continue
                next_taken = taken + cnt
                y0 = y_ordered[r, 0, j]
                y1 = y_ordered[r, 1, j] if n_targets == 2 else 0
                while ki < n_k and next_taken >= cur_k:
                    need = cur_k - taken
                    acc[0, ki, b] += h0 + need * y0
                    if n_targets == 2:
                        acc[1, ki, b] += h1 + need * y1
                    ki += 1
                    if ki < n_k:
                        cur_k = k_vals[ki]
                if next_taken >= max_k:
                    break
                h0 += cnt * y0
                if n_targets == 2:
                    h1 += cnt * y1
                taken = next_taken

    out = np.empty((n_targets, n_k, n_boot), dtype=np.float64)
    for t in range(n_targets):
        for ki in range(n_k):
            for b in range(n_boot):
                out[t, ki, b] = float(acc[t, ki, b]) * inv_r
    return out


def paired_component_bootstrap_multi_k(
    rankings: dict[str, tuple[np.ndarray, list[tuple[str, np.ndarray]]]],
    fold_ids_per_prot: np.ndarray,
    comp_id_per_prot: np.ndarray,
    schedule_global: np.ndarray,
    k_per_fold_list: list[int],
    n_boot: int = 10000,
    boot_seed: int = 27182,
    round_start: int = 0,
    round_end: int | None = None,
    budget_tie_seed: int = 13344,
) -> dict[str, np.ndarray]:
    """Run exact fixed-size component-size-stratified paired bootstrap across multiple K simultaneously.

    Parameters
    ----------
    rankings : dict mapping ranking_key -> (scores_flat, [(strategy_name, y_flat), ...])
        Supports 1 or 2 target labels per ranking (e.g., Y_r5 and Y_far sharing the exact same ranking).
    k_per_fold_list : strictly increasing list of k_per_fold values (e.g., [2, 4, 7, 10, 14]).
    round_start, round_end : slice of schedule_global rounds used per bootstrap draw.

    Returns
    -------
    dict mapping strategy_name -> ndarray of shape [len(k_per_fold_list), n_boot]
    """
    folds = np.asarray(fold_ids_per_prot, dtype=np.int64)
    cids = np.asarray(comp_id_per_prot, dtype=np.int64)
    r_end = schedule_global.shape[0] if round_end is None else min(int(round_end), schedule_global.shape[0])
    sched_sub = schedule_global[int(round_start) : r_end]  # [R, n_prot]
    n_r = sched_sub.shape[0]

    valid_p = np.where(folds >= 0)[0]
    if len(valid_p) == len(folds):
        boot_by_fold = generate_component_stratified_boot_draws(
            folds, cids, n_boot=n_boot, boot_seed=boot_seed
        )
    else:
        # Filter to valid proteins only (f_id >= 0) and remap global protein indices cleanly
        sub_draws = generate_component_stratified_boot_draws(
            folds[valid_p], cids[valid_p], n_boot=n_boot, boot_seed=boot_seed
        )
        boot_by_fold = {fid: valid_p[arr].astype(np.int32) for fid, arr in sub_draws.items()}

    k_vals = np.array(sorted(int(k) for k in k_per_fold_list), dtype=np.int32)
    n_k = len(k_vals)

    # Pre-allocate totals: strategy_name -> [n_k, n_boot]
    totals: dict[str, np.ndarray] = {}
    for _, (_, target_list) in rankings.items():
        if not (1 <= len(target_list) <= 2):
            raise ValueError("Each ranking entry must specify 1 or 2 targets")
        for s_name, _ in target_list:
            totals[s_name] = np.zeros((n_k, n_boot), dtype=np.float64)

    for f_id, draws in boot_by_fold.items():
        p_in_f = np.where(folds == f_id)[0]
        nf = len(p_in_f)
        if int(k_vals[-1]) > nf:
            raise ValueError(f"Requested k_per_fold={k_vals[-1]} exceeds fold {f_id} size {nf}")

        # Map global protein index -> local 0..nf-1 within fold f_id
        glob_to_loc = {int(p): i for i, p in enumerate(p_in_f)}
        counts_boot = np.zeros((n_boot, nf), dtype=np.int16)
        for b in range(n_boot):
            for p_glob in draws[b]:
                counts_boot[b, glob_to_loc[int(p_glob)]] += 1

        # Shared deterministic round tie-break jitter matching evaluate_within_folds_budget_grid
        base_jitter = np.empty((nf, n_r), dtype=np.float64)
        for blk_s in range(0, schedule_global.shape[0], 500):
            blk_e = min(blk_s + 500, schedule_global.shape[0])
            ov_s = max(blk_s, int(round_start))
            ov_e = min(blk_e, r_end)
            if ov_s < ov_e:
                blk_j = _round_boundary_jitter(nf, blk_s, blk_e - blk_s, budget_tie_seed, 100 + int(f_id), p_in_f)
                base_jitter[:, (ov_s - int(round_start)) : (ov_e - int(round_start))] = blk_j[
                    :, (ov_s - blk_s) : (ov_e - blk_s)
                ]

        g_fold = sched_sub[:, p_in_f].T  # [nf, R]

        for _, (scores_flat, target_list) in rankings.items():
            s_fold = np.asarray(scores_flat, dtype=np.float64)[g_fold]  # [nf, R]
            # Exact descending lexicographic order by (score, base_jitter)
            order_loc = np.lexsort((base_jitter, s_fold), axis=0)[::-1, :]  # [nf, R]
            g_ord = np.take_along_axis(g_fold, order_loc, axis=0)  # [nf, R]

            order_r = np.ascontiguousarray(order_loc.T, dtype=np.int16)  # [R, nf]
            y_ord = np.empty((n_r, len(target_list), nf), dtype=np.int8)
            for ti, (_, y_flat) in enumerate(target_list):
                y_ord[:, ti, :] = np.asarray(y_flat, dtype=np.int8)[g_ord].T

            res_fold = _boot_fold_multi_k_kernel(order_r, y_ord, counts_boot, k_vals)
            for ti, (s_name, _) in enumerate(target_list):
                totals[s_name] += res_fold[ti]

    return totals


def summarize_paired_boot_diff(diff_draws: np.ndarray, point_est: float) -> dict[str, Any]:
    """Summarize paired bootstrap distribution for a scalar difference."""
    d = np.asarray(diff_draws, dtype=np.float64)
    return {
        "point_est": round(float(point_est), 4),
        "boot_mean": round(float(np.mean(d)), 4),
        "boot_sd": round(float(np.std(d)), 4),
        "ci95_lo": round(float(np.quantile(d, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(d, 0.975)), 4),
        "prob_gt_zero": round(float(np.mean(d > 0.0)), 4),
        "prob_lt_zero": round(float(np.mean(d < 0.0)), 4),
    }
