"""Task 15 & 10 core evaluation engine:
- Variable-length int32 10,000-round balanced sampler (independent per mode & protein, supports n_p > 255).
- Exact analytical random baseline & verification against simulated rounds.
- Chunked budget curve simulation (within-fold K=4 -> Hits@20, global K=0..107) with shared boundary tie-breaking.
- Component-size-stratified paired bootstrap (B=2,000, seed=27182) keeping exact fold sizes (107 total slots),
  plus leave-one-doubleton-component-out sensitivity.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def _stream_rng(base_seed: int, *tokens: Any) -> np.random.Generator:
    key = "|".join([str(int(base_seed))] + [str(t) for t in tokens])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return np.random.default_rng(np.random.SeedSequence(seed_int))


def build_variable_length_schedule(
    protein_offsets: np.ndarray,
    uniprot_ids: np.ndarray,
    mode_name: str,
    n_rounds: int = 10000,
    base_seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray]:
    """Build variable-length int32 balanced schedule of shape [n_rounds, n_proteins].

    Each protein p with n_p groups gets floor(n_rounds / n_p) independent full permutations
    of 0..n_p-1 plus the prefix of one additional random permutation for the remainder.
    Returns (schedule_local_int32, schedule_global_int32).
    """
    offs = np.asarray(protein_offsets, dtype=np.int32)
    n_prot = len(offs) - 1
    if len(uniprot_ids) != n_prot:
        raise ValueError("uniprot_ids length must match protein_offsets - 1")

    sched_local = np.empty((n_rounds, n_prot), dtype=np.int32)
    sched_global = np.empty((n_rounds, n_prot), dtype=np.int32)

    for p in range(n_prot):
        n_p = int(offs[p + 1] - offs[p])
        if n_p <= 0:
            raise ValueError(f"Protein {uniprot_ids[p]} has n_p={n_p} <= 0 in mode {mode_name}")
        rng = _stream_rng(base_seed, mode_name, str(uniprot_ids[p]))
        n_full = n_rounds // n_p
        rem = n_rounds % n_p

        parts = [rng.permutation(n_p).astype(np.int32) for _ in range(n_full)]
        if rem > 0:
            parts.append(rng.permutation(n_p)[:rem].astype(np.int32))
        col = np.concatenate(parts, axis=0)
        if col.shape != (n_rounds,):
            raise AssertionError(f"Schedule column length mismatch: {col.shape}")
        # Verify bounds & balance (counts differ by at most 1)
        counts = np.bincount(col, minlength=n_p)
        if int(counts.max() - counts.min()) > 1:
            raise AssertionError(f"Imbalanced schedule for {uniprot_ids[p]} [{mode_name}]: min={counts.min()}, max={counts.max()}")
        sched_local[:, p] = col
        sched_global[:, p] = col + offs[p]

    return sched_local, sched_global


def exact_random_budget_curve_ragged(
    y_flat: np.ndarray,
    protein_offsets: np.ndarray,
    protein_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Exact analytical random expectation E[Hits(K)] = (K/N_sub) * sum_p mean(Y_p)."""
    offs = np.asarray(protein_offsets, dtype=np.int32)
    n_prot = len(offs) - 1
    y = np.asarray(y_flat, dtype=np.float64)
    p_means = np.array([float(np.mean(y[offs[p] : offs[p + 1]])) for p in range(n_prot)], dtype=np.float64)
    if protein_indices is not None:
        p_means = p_means[np.asarray(protein_indices, dtype=np.int64)]
    n_sub = len(p_means)
    if n_sub == 0:
        return np.zeros(1, dtype=np.float64)
    full_exp = float(np.sum(p_means))
    ks = np.arange(n_sub + 1, dtype=np.float64)
    return (ks / float(n_sub)) * full_exp


def _round_boundary_jitter(
    n_sub: int,
    start: int,
    m: int,
    budget_tie_seed: int,
    tag: int,
    protein_indices: np.ndarray,
) -> np.ndarray:
    """Deterministic [n_sub, m] float64 tie-break jitter shared across all strategies for identical columns."""
    # Derive per-block jitter keyed only by (budget_tie_seed, tag, block_id) and indexed cleanly
    rng = np.random.default_rng([int(budget_tie_seed), int(tag), int(start)])
    return rng.random((n_sub, m), dtype=np.float64)


def simulate_budget_curve_ragged(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    schedule_global: np.ndarray,
    protein_indices: np.ndarray | None = None,
    chunk_rounds: int = 500,
    budget_tie_seed: int = 13344,
    tie_tag: int = 0,
    return_per_round_k: int | None = None,
) -> dict[str, Any]:
    """Simulate full budget curve K=0..N_sub in memory-bounded chunks using ragged global indices."""
    scores = np.asarray(scores_flat, dtype=np.float64)
    y = np.asarray(y_flat, dtype=np.float64)
    n_rounds, n_all_prot = schedule_global.shape

    if protein_indices is not None:
        p_idx = np.asarray(protein_indices, dtype=np.int64)
        sched = schedule_global[:, p_idx]
    else:
        p_idx = np.arange(n_all_prot, dtype=np.int64)
        sched = schedule_global

    n_sub = len(p_idx)
    if n_sub == 0:
        return {"n_proteins": 0, "mean_hits": np.zeros(1, dtype=np.float64)}

    per_round_hits = np.zeros((n_rounds, n_sub + 1), dtype=np.float64)
    sel_counts_kref = np.zeros(n_sub, dtype=np.int64)
    hit_contrib_kref = np.zeros(n_sub, dtype=np.float64)
    k_ref = min(21, n_sub)

    for start in range(0, n_rounds, chunk_rounds):
        end = min(start + chunk_rounds, n_rounds)
        m = end - start
        g_chunk = sched[start:end].T  # [n_sub, m]
        s_chunk = scores[g_chunk]  # [n_sub, m]
        y_chunk = y[g_chunk]  # [n_sub, m]

        jitter = _round_boundary_jitter(n_sub, start, m, budget_tie_seed, tie_tag, p_idx)
        orders = np.lexsort((jitter, s_chunk), axis=0)[::-1, :]  # [n_sub, m]
        y_ord = np.take_along_axis(y_chunk, orders, axis=0)
        per_round_hits[start:end, 1:] = np.cumsum(y_ord, axis=0).T
        np.add.at(sel_counts_kref, orders[:k_ref, :], 1)
        np.add.at(hit_contrib_kref, orders[:k_ref, :], y_ord[:k_ref, :])

    mean_curve = np.mean(per_round_hits, axis=0, dtype=np.float64)
    std_curve = np.std(per_round_hits, axis=0, dtype=np.float64)
    total_full = float(mean_curve[-1])

    out: dict[str, Any] = {
        "n_proteins": n_sub,
        "n_rounds": n_rounds,
        "mean_hits": mean_curve,
        "std_hits": std_curve,
        "q05_hits": np.quantile(per_round_hits, 0.05, axis=0),
        "q95_hits": np.quantile(per_round_hits, 0.95, axis=0),
        "retention_ratio_of_totals": (mean_curve / total_full) if total_full > 0.0 else np.full(n_sub + 1, np.nan),
        "selection_freq_at_kref": sel_counts_kref / float(n_rounds),
        "expected_hit_contrib_at_kref": hit_contrib_kref / float(n_rounds),
    }
    if return_per_round_k is not None:
        kk = min(int(return_per_round_k), n_sub)
        out["per_round_hits_at_k"] = per_round_hits[:, kk].copy()
    return out


def evaluate_within_folds_ragged(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    protein_offsets: np.ndarray,
    fold_ids_per_prot: np.ndarray,
    schedule_global: np.ndarray,
    k_per_fold: int = 4,
    chunk_rounds: int = 500,
    budget_tie_seed: int = 13344,
) -> dict[str, Any]:
    """Primary budget evaluation: within each of 5 outer folds pick top K=4 (total Hits@20)."""
    folds = np.asarray(fold_ids_per_prot, dtype=np.int64)
    unique_folds = sorted(int(x) for x in np.unique(folds))
    n_folds = len(unique_folds)
    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    fold_hits_k4 = np.zeros(n_folds, dtype=np.float64)
    fold_hits_k5 = np.zeros(n_folds, dtype=np.float64)
    fold_hits_full = np.zeros(n_folds, dtype=np.float64)
    fold_rand_k4 = np.zeros(n_folds, dtype=np.float64)
    per_round_sum_k4 = np.zeros(schedule_global.shape[0], dtype=np.float64)

    for idx, f_id in enumerate(unique_folds):
        p_sub = np.where(folds == f_id)[0]
        fold_sizes[idx] = len(p_sub)
        k4 = min(k_per_fold, len(p_sub))
        k5 = min(k_per_fold + 1, len(p_sub))
        sim = simulate_budget_curve_ragged(
            scores_flat,
            y_flat,
            schedule_global,
            protein_indices=p_sub,
            chunk_rounds=chunk_rounds,
            budget_tie_seed=budget_tie_seed,
            tie_tag=100 + f_id,
            return_per_round_k=k4,
        )
        rand_c = exact_random_budget_curve_ragged(y_flat, protein_offsets, protein_indices=p_sub)
        fold_hits_k4[idx] = float(sim["mean_hits"][k4])
        fold_hits_k5[idx] = float(sim["mean_hits"][k5])
        fold_hits_full[idx] = float(sim["mean_hits"][-1])
        fold_rand_k4[idx] = float(rand_c[k4])
        per_round_sum_k4 += sim["per_round_hits_at_k"]

    total_k20 = float(np.sum(fold_hits_k4))
    total_full = float(np.sum(fold_hits_full))
    total_budget = int(np.sum(np.minimum(k_per_fold, fold_sizes)))
    rotated_k21 = [float(total_k20 - fold_hits_k4[j] + fold_hits_k5[j]) for j in range(n_folds)]

    return {
        "fold_ids": unique_folds,
        "fold_sizes": fold_sizes.tolist(),
        "fold_hits_k4": fold_hits_k4.tolist(),
        "fold_hits_full": fold_hits_full.tolist(),
        "fold_random_k4": fold_rand_k4.tolist(),
        "total_hits_k20": total_k20,
        "precision_k20": total_k20 / float(total_budget) if total_budget > 0 else float("nan"),
        "retention_k20": (total_k20 / total_full) if total_full > 0.0 else float("nan"),
        "quota_aligned_k21_hits": float(np.mean(rotated_k21)),
        "total_full_hits": total_full,
        "total_random_k20": float(np.sum(fold_rand_k4)),
        "round_std_k20": float(np.std(per_round_sum_k4)),
    }


def evaluate_selected_budget_quality_ragged(
    scores_flat: np.ndarray,
    g_flat: np.ndarray,
    y_flat: np.ndarray,
    ptm_c2_flat: np.ndarray,
    plddt_c2_flat: np.ndarray,
    mp_c2_flat: np.ndarray,
    unclass_c2_flat: np.ndarray,
    best_tm_c2_flat: np.ndarray,
    fold_ids_per_prot: np.ndarray,
    schedule_global: np.ndarray,
    k_per_fold: int = 4,
    chunk_rounds: int = 500,
    budget_tie_seed: int = 13344,
) -> dict[str, Any]:
    """Task 09 post-budget actual risk: under within-fold K=4 (20 slots), measure per-20-slot G=0 count,
    low pTM (<0.5) count, intersection (G=0 & pTM<0.5), and quality inside actually selected G=0 slots.
    """
    folds = np.asarray(fold_ids_per_prot, dtype=np.int64)
    unique_folds = sorted(int(x) for x in np.unique(folds))
    n_rounds = schedule_global.shape[0]

    total_slots = 0.0
    exp_y1 = 0.0
    exp_g0 = 0.0
    exp_low_ptm = 0.0
    exp_g0_and_low_ptm = 0.0
    exp_g0_low_plddt = 0.0
    exp_g0_unclass = 0.0
    exp_g0_mp_gt3 = 0.0
    exp_g0_mp_valid = 0.0
    exp_g0_best_tm_sum = 0.0
    g0_mp_samples: list[np.ndarray] = []
    selected_g0_proteins: set[int] = set()

    for f_id in unique_folds:
        p_sub = np.where(folds == f_id)[0]
        nf = len(p_sub)
        kf = min(k_per_fold, nf)
        sched = schedule_global[:, p_sub]
        total_slots += kf

        for start in range(0, n_rounds, chunk_rounds):
            end = min(start + chunk_rounds, n_rounds)
            m = end - start
            g_chunk = sched[start:end].T  # [nf, m]
            s_chunk = scores_flat[g_chunk]
            jitter = _round_boundary_jitter(nf, start, m, budget_tie_seed, 100 + f_id, p_sub)
            orders = np.lexsort((jitter, s_chunk), axis=0)[::-1, :]
            top_loc = orders[:kf, :]  # [kf, m]
            top_glob = np.take_along_axis(g_chunk, top_loc, axis=0)  # [kf, m]

            g_sel = g_flat[top_glob]
            y_sel = y_flat[top_glob]
            ptm_sel = ptm_c2_flat[top_glob]
            pld_sel = plddt_c2_flat[top_glob]
            mp_sel = mp_c2_flat[top_glob]
            unc_sel = unclass_c2_flat[top_glob]
            btm_sel = best_tm_c2_flat[top_glob]

            is_g0 = g_sel == 0
            is_low_ptm = ptm_sel < 0.5
            exp_y1 += float(np.sum(y_sel)) / float(n_rounds)
            exp_g0 += float(np.sum(is_g0)) / float(n_rounds)
            exp_low_ptm += float(np.sum(is_low_ptm)) / float(n_rounds)
            exp_g0_and_low_ptm += float(np.sum(is_g0 & is_low_ptm)) / float(n_rounds)
            exp_g0_low_plddt += float(np.sum(is_g0 & (pld_sel < 70.0))) / float(n_rounds)
            exp_g0_unclass += float(np.sum(is_g0 & (unc_sel == 1))) / float(n_rounds)
            mp_fin = np.isfinite(mp_sel)
            exp_g0_mp_valid += float(np.sum(is_g0 & mp_fin)) / float(n_rounds)
            exp_g0_mp_gt3 += float(np.sum(is_g0 & mp_fin & (mp_sel > 3.0))) / float(n_rounds)
            exp_g0_best_tm_sum += float(np.sum(btm_sel[is_g0])) / float(n_rounds)

            if np.any(is_g0):
                # Record unique proteins ever selected as G=0
                p_sel_g0 = p_sub[top_loc[is_g0]]
                selected_g0_proteins.update(int(x) for x in np.unique(p_sel_g0))
                # Subsample MP values on first 1000 rounds for median/P90/P95
                if start < 1000:
                    mp_v = mp_sel[is_g0 & mp_fin]
                    if len(mp_v) > 0:
                        g0_mp_samples.append(mp_v)

    mp_all = np.concatenate(g0_mp_samples) if g0_mp_samples else np.array([], dtype=np.float64)
    return {
        "total_slots": int(total_slots),
        "expected_hits_Y1_per_20": round(exp_y1, 4),
        "expected_G0_per_20": round(exp_g0, 4),
        "expected_c2_low_pTM_per_20": round(exp_low_ptm, 4),
        "expected_G0_and_low_pTM_per_20": round(exp_g0_and_low_ptm, 4),
        "frac_low_pTM_given_selected_G0": round(exp_g0_and_low_ptm / exp_g0, 4) if exp_g0 > 0 else float("nan"),
        "frac_low_pLDDT70_given_selected_G0": round(exp_g0_low_plddt / exp_g0, 4) if exp_g0 > 0 else float("nan"),
        "frac_unclassified_given_selected_G0": round(exp_g0_unclass / exp_g0, 4) if exp_g0 > 0 else float("nan"),
        "mean_best_ref_TM_given_selected_G0": round(exp_g0_best_tm_sum / exp_g0, 4) if exp_g0 > 0 else float("nan"),
        "frac_MP_gt3_given_selected_G0": round(exp_g0_mp_gt3 / exp_g0_mp_valid, 4) if exp_g0_mp_valid > 0 else float("nan"),
        "MP_median_selected_G0": round(float(np.median(mp_all)), 4) if len(mp_all) > 0 else float("nan"),
        "MP_p90_selected_G0": round(float(np.quantile(mp_all, 0.90)), 4) if len(mp_all) > 0 else float("nan"),
        "MP_missing_frac_selected_G0": round(1.0 - (exp_g0_mp_valid / exp_g0), 6) if exp_g0 > 0 else float("nan"),
        "n_effective_proteins_in_selected_G0": len(selected_g0_proteins),
    }


def generate_component_stratified_boot_draws(
    fold_ids_per_prot: np.ndarray,
    comp_id_per_prot: np.ndarray,
    n_boot: int = 2000,
    boot_seed: int = 27182,
) -> dict[int, np.ndarray]:
    """Generate component-size-stratified paired bootstrap protein slot arrays [n_boot, n_f] per fold.

    Within each fold, components are stratified by size (1 vs 2) and resampled with replacement
    to exact original stratum counts, guaranteeing every draw preserves exact fold protein size
    and total 107 slots across 5 folds.
    """
    folds = np.asarray(fold_ids_per_prot, dtype=np.int64)
    cids = np.asarray(comp_id_per_prot, dtype=np.int64)
    rng = np.random.default_rng(int(boot_seed))

    boot_by_fold: dict[int, np.ndarray] = {}
    total_slots = 0

    for f_id in sorted(int(x) for x in np.unique(folds)):
        p_in_f = np.where(folds == f_id)[0]
        nf = len(p_in_f)
        total_slots += nf
        # Group proteins by component within fold
        comp_members: dict[int, list[int]] = {}
        for p in p_in_f:
            comp_members.setdefault(int(cids[p]), []).append(int(p))
        by_size: dict[int, list[list[int]]] = {}
        for cid in sorted(comp_members.keys()):
            mem = sorted(comp_members[cid])
            by_size.setdefault(len(mem), []).append(mem)

        draws = np.empty((n_boot, nf), dtype=np.int32)
        for b in range(n_boot):
            slots: list[int] = []
            for sz in sorted(by_size.keys()):
                comps = by_size[sz]
                m = len(comps)
                picks = rng.integers(0, m, size=m)
                for pk in picks:
                    slots.extend(comps[int(pk)])
            if len(slots) != nf:
                raise AssertionError(f"Bootstrap fold {f_id} slot count {len(slots)} != {nf}")
            draws[b] = np.array(slots, dtype=np.int32)
        boot_by_fold[f_id] = draws

    if total_slots != len(folds):
        raise AssertionError(f"Total bootstrap slots {total_slots} != {len(folds)}")
    return boot_by_fold


def paired_component_bootstrap_k20(
    scores_by_method: dict[str, np.ndarray],
    y_by_method: dict[str, np.ndarray],
    fold_ids_per_prot: np.ndarray,
    comp_id_per_prot: np.ndarray,
    schedule_global: np.ndarray,
    n_boot: int = 2000,
    boot_seed: int = 27182,
    k_per_fold: int = 4,
    n_rounds_boot: int = 1000,
) -> dict[str, np.ndarray]:
    """Run fixed-size component-size-stratified paired bootstrap shared across all methods.

    Each duplicate component copy keeps its slot index for deterministic tie-breaking.
    Conditional on fold split, component-size stratum structure, and pre-fitted OOF scores.
    """
    sched_sub = schedule_global[:n_rounds_boot].T  # [n_prot, R]
    r_cnt = sched_sub.shape[1]
    boot_by_fold = generate_component_stratified_boot_draws(
        fold_ids_per_prot, comp_id_per_prot, n_boot=n_boot, boot_seed=boot_seed
    )

    s_rounds = {m: scores_by_method[m][sched_sub] for m in scores_by_method}
    y_rounds = {m: y_by_method[m][sched_sub].astype(np.float64) for m in scores_by_method}

    rng_j = np.random.default_rng(int(boot_seed) + 999)
    base_jitter = rng_j.random((len(fold_ids_per_prot), r_cnt), dtype=np.float64) * 1e-11

    boot_totals = {m: np.zeros(n_boot, dtype=np.float64) for m in scores_by_method}

    for f_id, draws in boot_by_fold.items():
        nf = draws.shape[1]
        kf = min(k_per_fold, nf)
        # Copy-ID / slot position jitter breaks ties cleanly when a component is drawn >=2 times
        copy_jitter = (np.arange(nf, dtype=np.float64)[:, None]) * 1e-14
        for b in range(n_boot):
            p_b = draws[b]
            j_b = base_jitter[p_b, :] + copy_jitter
            for m in scores_by_method:
                sb = s_rounds[m][p_b, :] + j_b
                yb = y_rounds[m][p_b, :]
                top_idx = np.argpartition(-sb, kth=kf - 1, axis=0)[:kf, :]
                boot_totals[m][b] += float(np.sum(np.take_along_axis(yb, top_idx, axis=0))) / float(r_cnt)

    return boot_totals
