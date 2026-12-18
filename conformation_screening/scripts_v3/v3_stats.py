"""Shared statistical engine for v3 refactored analyses (P0-4 fixes & utilities).

Key statistical upgrades over v1/v2:
1. Unstratified component-level paired bootstrap (zero m=1 stratum freezing).
2. Constant-fraction normalized Top-K component bootstrap:
   - Resamples M independent components freely with replacement -> variable N_boot.
   - Evaluates exact fractional budget q = f * N_boot (f = K_ref / N_orig), interpolating
     smoothly between floor(q) and ceil(q) so there is zero integer-rounding distortion.
   - Normalizes hits to BOTH exact precision (Hits / q) and 107-protein scale
     (K_ref * Hits / q = (N_orig / N_boot) * Hits), plus exact low-confidence risk rates.
3. Exact paired component-level Wilcoxon signed-rank & sign-flip permutation p-values.
4. Nonparametric effect sizes (Cliff's delta, Mann-Whitney U, Spearman rho with component CI).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from scipy import stats


CS_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = CS_ROOT / "results" / "cache"
OUT_V3_ROOT = CS_ROOT / "results" / "refactored_v3"
TBL_V3_DIR = OUT_V3_ROOT / "tables"
CACHE_V3_DIR = OUT_V3_ROOT / "cache"
LOG_V3_DIR = OUT_V3_ROOT / "logs"

MODES_ALL = ("vanilla", "afsample2", "msa_subsampling", "clustering")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def component_groups_from_ids(comp_ids: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return sorted unique component IDs and list of member protein index arrays."""
    cids = np.asarray(comp_ids, dtype=np.int64)
    uniq = np.unique(cids)
    groups = [np.where(cids == c)[0].astype(np.int32) for c in uniq]
    return uniq, groups


def aggregate_protein_to_component(
    prot_vals: np.ndarray,
    comp_ids: np.ndarray,
    agg: str = "sum",
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate per-protein array [N_prot] to per-component array [M_comp]."""
    uniq, groups = component_groups_from_ids(comp_ids)
    vals = np.asarray(prot_vals, dtype=np.float64)
    out = np.empty(len(groups), dtype=np.float64)
    for i, idx in enumerate(groups):
        if agg == "sum":
            out[i] = float(np.sum(vals[idx]))
        elif agg == "mean":
            out[i] = float(np.mean(vals[idx]))
        else:
            raise ValueError(f"Unsupported agg={agg}")
    return uniq, out


def unstratified_component_bootstrap_ratio(
    comp_num: np.ndarray,
    comp_den: np.ndarray,
    n_boot: int = 10000,
    seed: int = 27182,
) -> dict[str, float]:
    """Unstratified component-level bootstrap for ratio sum(num)/sum(den)."""
    num = np.asarray(comp_num, dtype=np.float64)
    den = np.asarray(comp_den, dtype=np.float64)
    m = len(num)
    den_sum = float(np.sum(den))
    pt = float(np.sum(num) / den_sum) if den_sum > 0 else float("nan")
    if m == 0 or not np.isfinite(pt):
        return {
            "point_est": float("nan"),
            "boot_mean": float("nan"),
            "boot_sd": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "n_components": int(m),
            "boot_valid_n": 0,
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, m, size=(n_boot, m))
    b_num = np.sum(num[idx], axis=1)
    b_den = np.sum(den[idx], axis=1)
    valid = b_den > 0
    if not np.any(valid):
        return {
            "point_est": pt,
            "boot_mean": float("nan"),
            "boot_sd": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "n_components": int(m),
            "boot_valid_n": 0,
        }
    vals = b_num[valid] / b_den[valid]
    return {
        "point_est": pt,
        "boot_mean": float(np.mean(vals)),
        "boot_sd": float(np.std(vals, ddof=1)),
        "ci95_lo": float(np.quantile(vals, 0.025)),
        "ci95_hi": float(np.quantile(vals, 0.975)),
        "n_components": int(m),
        "boot_valid_n": int(np.sum(valid)),
    }


def unstratified_component_bootstrap_paired_ratio_diff(
    comp_num_a: np.ndarray,
    comp_den_a: np.ndarray,
    comp_num_b: np.ndarray,
    comp_den_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 27182,
) -> dict[str, float]:
    """Paired unstratified component bootstrap for ratio(A) - ratio(B), plus Wilcoxon/sign-flip tests."""
    na = np.asarray(comp_num_a, dtype=np.float64)
    da = np.asarray(comp_den_a, dtype=np.float64)
    nb = np.asarray(comp_num_b, dtype=np.float64)
    db = np.asarray(comp_den_b, dtype=np.float64)
    m = len(na)
    pt_a = float(np.sum(na) / np.sum(da)) if np.sum(da) > 0 else float("nan")
    pt_b = float(np.sum(nb) / np.sum(db)) if np.sum(db) > 0 else float("nan")
    pt_diff = pt_a - pt_b if (np.isfinite(pt_a) and np.isfinite(pt_b)) else float("nan")

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, m, size=(n_boot, m))
    b_da = np.sum(da[idx], axis=1)
    b_db = np.sum(db[idx], axis=1)
    valid = (b_da > 0) & (b_db > 0)
    diffs = (np.sum(na[idx[valid]], axis=1) / b_da[valid]) - (np.sum(nb[idx[valid]], axis=1) / b_db[valid])

    # Exact component-level Wilcoxon signed-rank on per-component ratio diff (where both den > 0)
    comp_valid = (da > 0) & (db > 0)
    c_diffs = (na[comp_valid] / da[comp_valid]) - (nb[comp_valid] / db[comp_valid])
    nonzero = c_diffs[np.abs(c_diffs) > 1e-15]
    if len(nonzero) >= 1:
        try:
            wilc_p = float(stats.wilcoxon(nonzero, alternative="two-sided").pvalue)
        except Exception:
            wilc_p = float("nan")
    else:
        wilc_p = 1.0

    # Paired sign-flip permutation p-value on component numerator differences when denominators match
    same_den = bool(np.allclose(da, db, atol=1e-12))
    if same_den and np.sum(da) > 0:
        d_vec = na - nb
        obs_abs = abs(float(np.sum(d_vec)))
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, m))
        perm_abs = np.abs(signs @ d_vec)
        signflip_p = float((1 + np.sum(perm_abs >= obs_abs - 1e-15)) / (n_boot + 1))
    else:
        signflip_p = float("nan")

    return {
        "point_a": pt_a,
        "point_b": pt_b,
        "point_diff": pt_diff,
        "boot_mean": float(np.mean(diffs)) if len(diffs) > 0 else float("nan"),
        "boot_sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan"),
        "ci95_lo": float(np.quantile(diffs, 0.025)) if len(diffs) > 0 else float("nan"),
        "ci95_hi": float(np.quantile(diffs, 0.975)) if len(diffs) > 0 else float("nan"),
        "prob_gt_0": float(np.mean(diffs > 0.0)) if len(diffs) > 0 else float("nan"),
        "wilcoxon_p": wilc_p,
        "signflip_p": signflip_p,
        "n_components": int(m),
        "n_valid_components": int(np.sum(comp_valid)),
        "boot_valid_n": int(len(diffs)),
    }


@njit(cache=True)
def _midranks_numba(v: np.ndarray) -> np.ndarray:
    n = v.shape[0]
    order = np.argsort(v)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        val = v[order[i]]
        while j + 1 < n and v[order[j + 1]] == val:
            j += 1
        avg_r = 0.5 * float(i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


@njit(cache=True)
def _spearman_boot_numba(
    x: np.ndarray,
    y: np.ndarray,
    flat_idx: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, int]:
    n_boot = offsets.shape[0] - 1
    out = np.empty(n_boot, dtype=np.float64)
    valid = 0
    for b in range(n_boot):
        st = offsets[b]
        en = offsets[b + 1]
        nb = en - st
        if nb < 3:
            continue
        xb = np.empty(nb, dtype=np.float64)
        yb = np.empty(nb, dtype=np.float64)
        for i in range(nb):
            pi = flat_idx[st + i]
            xb[i] = x[pi]
            yb[i] = y[pi]
        rx = _midranks_numba(xb)
        ry = _midranks_numba(yb)
        mx = 0.0
        my = 0.0
        for i in range(nb):
            mx += rx[i]
            my += ry[i]
        mx /= float(nb)
        my /= float(nb)
        num = 0.0
        dx2 = 0.0
        dy2 = 0.0
        for i in range(nb):
            dx = rx[i] - mx
            dy = ry[i] - my
            num += dx * dy
            dx2 += dx * dx
            dy2 += dy * dy
        if dx2 > 0.0 and dy2 > 0.0:
            out[valid] = num / math.sqrt(dx2 * dy2)
            valid += 1
    return out, valid


def component_bootstrap_spearman(
    x_prot: np.ndarray,
    y_prot: np.ndarray,
    comp_ids: np.ndarray,
    n_boot: int = 5000,
    seed: int = 27182,
) -> dict[str, float]:
    """Spearman rank correlation on protein vectors with unstratified component-level bootstrap CI."""
    x = np.asarray(x_prot, dtype=np.float64)
    y = np.asarray(y_prot, dtype=np.float64)
    c = np.asarray(comp_ids, dtype=np.int64)
    fin = np.isfinite(x) & np.isfinite(y)
    x, y, c = x[fin], y[fin], c[fin]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return {
            "n_proteins": int(len(x)),
            "n_components": int(len(np.unique(c))),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
        }
    res = stats.spearmanr(x, y)
    rho = float(res.statistic)
    pval = float(res.pvalue)

    flat_idx, offsets, _ = generate_unstratified_component_draws(c, n_boot=n_boot, boot_seed=seed)
    m = int(len(np.unique(c)))
    rhos_raw, valid = _spearman_boot_numba(x, y, flat_idx, offsets)
    rhos = rhos_raw[:valid]
    return {
        "n_proteins": int(len(x)),
        "n_components": int(m),
        "spearman_rho": rho,
        "spearman_p": pval,
        "ci95_lo": float(np.quantile(rhos, 0.025)) if valid > 0 else float("nan"),
        "ci95_hi": float(np.quantile(rhos, 0.975)) if valid > 0 else float("nan"),
    }


def cliffs_delta_and_mwu(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute Mann-Whitney U two-sided p-value and exact Cliff's delta = 2*U/(nx*ny) - 1."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return {"n_a": na, "n_b": nb, "cliffs_delta": float("nan"), "mwu_p": float("nan")}
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    u_stat = float(res.statistic)
    cd = (2.0 * u_stat) / (float(na) * float(nb)) - 1.0
    return {
        "n_a": int(na),
        "n_b": int(nb),
        "cliffs_delta": float(cd),
        "mwu_p": float(res.pvalue),
    }


@njit(cache=True)
def _eval_global_fractional_topk_numba(
    s_mat: np.ndarray,        # [N_sub, R] float64
    y_mat: np.ndarray,        # [N_sub, R] float64
    risk_mat: np.ndarray,     # [N_sub, R] float64 (e.g., G==0 & pTM<0.5)
    jitter_mat: np.ndarray,   # [N_sub, R] float64
    q_targets: np.ndarray,    # [K_len] float64 exact fractional budgets (e.g., f * N_sub)
) -> tuple[np.ndarray, np.ndarray]:
    """Exact mean hits and risk at fractional budgets q_targets across R rounds."""
    n_sub, n_r = s_mat.shape
    n_k = q_targets.shape[0]
    hits_sum = np.zeros(n_k, dtype=np.float64)
    risk_sum = np.zeros(n_k, dtype=np.float64)

    # Precompute integer floor + fractional remainder
    k_lo = np.empty(n_k, dtype=np.int64)
    alpha = np.empty(n_k, dtype=np.float64)
    max_needed = 0
    for ki in range(n_k):
        q = q_targets[ki]
        if q < 0.0:
            q = 0.0
        if q > float(n_sub):
            q = float(n_sub)
        fl = int(math.floor(q))
        rem = q - float(fl)
        k_lo[ki] = fl
        alpha[ki] = rem
        need = fl + (1 if rem > 1e-12 else 0)
        if need > max_needed:
            max_needed = need

    s_buf = np.empty(n_sub, dtype=np.float64)
    j_buf = np.empty(n_sub, dtype=np.float64)
    y_buf = np.empty(n_sub, dtype=np.float64)
    r_buf = np.empty(n_sub, dtype=np.float64)
    cum_y = np.empty(n_sub + 1, dtype=np.float64)
    cum_r = np.empty(n_sub + 1, dtype=np.float64)
    gaps = np.array([57, 23, 10, 4, 1], dtype=np.int64)

    for r in range(n_r):
        for i in range(n_sub):
            s_buf[i] = s_mat[i, r]
            j_buf[i] = jitter_mat[i, r]
            y_buf[i] = y_mat[i, r]
            r_buf[i] = risk_mat[i, r]
        # Exact descending 2-key Shell sort by (s_buf, j_buf) — zero float-scale distortion
        for gi in range(5):
            gap = gaps[gi]
            if gap >= n_sub:
                continue
            for i in range(gap, n_sub):
                sv = s_buf[i]
                jv = j_buf[i]
                yv = y_buf[i]
                rv = r_buf[i]
                pos = i - gap
                while pos >= 0 and (s_buf[pos] < sv or (s_buf[pos] == sv and j_buf[pos] < jv)):
                    s_buf[pos + gap] = s_buf[pos]
                    j_buf[pos + gap] = j_buf[pos]
                    y_buf[pos + gap] = y_buf[pos]
                    r_buf[pos + gap] = r_buf[pos]
                    pos -= gap
                s_buf[pos + gap] = sv
                j_buf[pos + gap] = jv
                y_buf[pos + gap] = yv
                r_buf[pos + gap] = rv
        cum_y[0] = 0.0
        cum_r[0] = 0.0
        for t in range(max_needed):
            cum_y[t + 1] = cum_y[t] + y_buf[t]
            cum_r[t + 1] = cum_r[t] + r_buf[t]
        for ki in range(n_k):
            fl = k_lo[ki]
            al = alpha[ki]
            if al > 1e-12 and fl < n_sub:
                hits_sum[ki] += cum_y[fl] + al * (cum_y[fl + 1] - cum_y[fl])
                risk_sum[ki] += cum_r[fl] + al * (cum_r[fl + 1] - cum_r[fl])
            else:
                hits_sum[ki] += cum_y[fl]
                risk_sum[ki] += cum_r[fl]

    inv_r = 1.0 / float(n_r)
    return hits_sum * inv_r, risk_sum * inv_r


@njit(cache=True)
def _bootstrap_global_const_fraction_numba(
    s_rounds: np.ndarray,     # [N_prot, R] float64
    y_rounds: np.ndarray,     # [N_prot, R] float64
    risk_rounds: np.ndarray,  # [N_prot, R] float64
    base_jitter: np.ndarray,  # [N_prot, R] float64
    prot_mult: np.ndarray,    # [B, N_prot] int32 multiplicity of each protein in draw b
    n_boot_sizes: np.ndarray, # [B] int32 = sum_p prot_mult[b, p]
    fracs_sorted: np.ndarray, # [K_len] float64 sorted ascending = K_ref / N_orig
    k_refs_sorted: np.ndarray,# [K_len] float64 matching fracs_sorted
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact pre-sorted multiplicity-scan constant-fraction component bootstrap.

    Mathematically identical to sorting all N_boot duplicated slots per draw because:
    - Each round r induces a strict total order over original proteins 0..N_prot-1 by (score, jitter).
    - All duplicated copies of protein p share identical (score, y, risk) in round r.
    Pre-sorting once per round reduces sorts by B-fold (2,000x speedup).
    """
    n_prot, n_r = s_rounds.shape
    n_boot = prot_mult.shape[0]
    n_k = fracs_sorted.shape[0]

    hits_acc = np.zeros((n_boot, n_k), dtype=np.float64)
    risk_acc = np.zeros((n_boot, n_k), dtype=np.float64)

    # Precompute exact fractional quotas q_mat[b, ki] = fracs_sorted[ki] * n_boot_sizes[b]
    q_mat = np.empty((n_boot, n_k), dtype=np.float64)
    for b in range(n_boot):
        nb_f = float(n_boot_sizes[b])
        for ki in range(n_k):
            q_mat[b, ki] = fracs_sorted[ki] * nb_f

    s_buf = np.empty(n_prot, dtype=np.float64)
    j_buf = np.empty(n_prot, dtype=np.float64)
    p_buf = np.empty(n_prot, dtype=np.int32)
    ord_y = np.empty(n_prot, dtype=np.float64)
    ord_r = np.empty(n_prot, dtype=np.float64)
    gaps = np.array([57, 23, 10, 4, 1], dtype=np.int64)

    for r in range(n_r):
        for i in range(n_prot):
            s_buf[i] = s_rounds[i, r]
            j_buf[i] = base_jitter[i, r]
            p_buf[i] = i
        # Sort 0..n_prot-1 ONCE descending by (score, jitter)
        for gi in range(5):
            gap = gaps[gi]
            if gap >= n_prot:
                continue
            for i in range(gap, n_prot):
                sv = s_buf[i]
                jv = j_buf[i]
                pv = p_buf[i]
                pos = i - gap
                while pos >= 0 and (s_buf[pos] < sv or (s_buf[pos] == sv and j_buf[pos] < jv)):
                    s_buf[pos + gap] = s_buf[pos]
                    j_buf[pos + gap] = j_buf[pos]
                    p_buf[pos + gap] = p_buf[pos]
                    pos -= gap
                s_buf[pos + gap] = sv
                j_buf[pos + gap] = jv
                p_buf[pos + gap] = pv

        for t in range(n_prot):
            pt = p_buf[t]
            ord_y[t] = y_rounds[pt, r]
            ord_r[t] = risk_rounds[pt, r]

        # Scan pre-sorted order for every bootstrap draw b
        for b in range(n_boot):
            cum_w = 0.0
            cum_h = 0.0
            cum_rk = 0.0
            ki = 0
            while ki < n_k and q_mat[b, ki] <= 0.0:
                ki += 1
            for t in range(n_prot):
                if ki >= n_k:
                    break
                mt = prot_mult[b, p_buf[t]]
                if mt == 0:
                    continue
                mt_f = float(mt)
                yt = ord_y[t]
                rkt = ord_r[t]
                next_w = cum_w + mt_f
                while ki < n_k and next_w >= q_mat[b, ki] - 1e-12:
                    take = q_mat[b, ki] - cum_w
                    if take < 0.0:
                        take = 0.0
                    elif take > mt_f:
                        take = mt_f
                    hits_acc[b, ki] += cum_h + take * yt
                    risk_acc[b, ki] += cum_rk + take * rkt
                    ki += 1
                cum_w = next_w
                cum_h += mt_f * yt
                cum_rk += mt_f * rkt
            while ki < n_k:
                hits_acc[b, ki] += cum_h
                risk_acc[b, ki] += cum_rk
                ki += 1

    inv_r = 1.0 / float(n_r)
    prec_hits = np.empty((n_boot, n_k), dtype=np.float64)
    norm107_hits = np.empty((n_boot, n_k), dtype=np.float64)
    prec_risk = np.empty((n_boot, n_k), dtype=np.float64)
    norm107_risk = np.empty((n_boot, n_k), dtype=np.float64)

    for b in range(n_boot):
        for ki in range(n_k):
            qv = q_mat[b, ki]
            if qv > 0.0:
                ph = (hits_acc[b, ki] * inv_r) / qv
                pr = (risk_acc[b, ki] * inv_r) / qv
            else:
                ph = 0.0
                pr = 0.0
            prec_hits[b, ki] = ph
            norm107_hits[b, ki] = ph * k_refs_sorted[ki]
            prec_risk[b, ki] = pr
            norm107_risk[b, ki] = pr * k_refs_sorted[ki]

    return prec_hits, norm107_hits, prec_risk, norm107_risk


def generate_unstratified_component_draws(
    comp_id_per_prot: np.ndarray,
    n_boot: int = 2000,
    boot_seed: int = 27182,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate unstratified component-level bootstrap protein slot sequences.

    Returns:
      - flat_slots: concatenated int32 protein indices across all B draws
      - draw_offsets: int64 offsets of length B+1
      - comp_draw_counts: [B, M] int32 multiplicity matrix for verification (zero frozen components!)
    """
    _, groups = component_groups_from_ids(comp_id_per_prot)
    m = len(groups)
    rng = np.random.default_rng(int(boot_seed))

    picks_all = rng.integers(0, m, size=(n_boot, m))
    comp_counts = np.zeros((n_boot, m), dtype=np.int32)
    slot_lists: list[np.ndarray] = []
    offsets = np.zeros(n_boot + 1, dtype=np.int64)

    for b in range(n_boot):
        pk = picks_all[b]
        comp_counts[b] = np.bincount(pk, minlength=m)
        arr = np.concatenate([groups[int(c)] for c in pk])
        slot_lists.append(arr)
        offsets[b + 1] = offsets[b] + len(arr)

    flat_slots = np.concatenate(slot_lists).astype(np.int32)
    return flat_slots, offsets, comp_counts


def evaluate_methods_const_fraction_bootstrap(
    scores_by_method: dict[str, np.ndarray],
    y_by_method: dict[str, np.ndarray],
    risk_by_method: dict[str, np.ndarray],
    comp_id_per_prot: np.ndarray,
    schedule_global: np.ndarray,
    k_refs: tuple[int, ...] = (20, 50, 80),
    n_boot: int = 2000,
    boot_seed: int = 27182,
    n_rounds_point: int = 10000,
    n_rounds_boot: int = 1000,
) -> dict[str, Any]:
    """Evaluate exact 10,000-round global Top-K point estimates AND unstratified constant-fraction
    component bootstrap distributions across all methods simultaneously (shared draws & jitter).
    """
    n_prot = len(comp_id_per_prot)
    k_ref_arr = np.array(k_refs, dtype=np.float64)
    fracs = k_ref_arr / float(n_prot)

    # Full 10,000-round point estimates
    sched_pt = schedule_global[:n_rounds_point].T  # [N_prot, R_pt]
    rng_pt = np.random.default_rng(int(boot_seed) + 111)
    jitter_pt = rng_pt.random((n_prot, sched_pt.shape[1]), dtype=np.float64)

    # Bootstrap subset of rounds (exact multiples of 200 when n_rounds_boot=1000)
    sched_bt = schedule_global[:n_rounds_boot].T  # [N_prot, R_bt]
    rng_bt = np.random.default_rng(int(boot_seed) + 999)
    jitter_bt = rng_bt.random((n_prot, sched_bt.shape[1]), dtype=np.float64)

    flat_slots, draw_offsets, comp_counts = generate_unstratified_component_draws(
        comp_id_per_prot, n_boot=n_boot, boot_seed=boot_seed
    )
    n_boot_sizes = np.diff(draw_offsets).astype(np.int32)
    uniq_c = np.unique(np.asarray(comp_id_per_prot, dtype=np.int64))
    cid_to_col = {int(c): idx for idx, c in enumerate(uniq_c)}
    prot_to_col = np.array([cid_to_col[int(c)] for c in comp_id_per_prot], dtype=np.int64)
    prot_mult = np.ascontiguousarray(comp_counts[:, prot_to_col], dtype=np.int32)

    k_order = np.argsort(k_ref_arr)
    inv_k_order = np.argsort(k_order)
    fracs_sorted = np.ascontiguousarray(fracs[k_order], dtype=np.float64)
    k_refs_sorted = np.ascontiguousarray(k_ref_arr[k_order], dtype=np.float64)

    point_results: dict[str, dict[str, np.ndarray]] = {}
    boot_results: dict[str, dict[str, np.ndarray]] = {}

    for m_name, sc in scores_by_method.items():
        y_arr = np.asarray(y_by_method[m_name], dtype=np.float64)
        rk_arr = np.asarray(risk_by_method[m_name], dtype=np.float64)
        sc_arr = np.asarray(sc, dtype=np.float64)

        mh_pt, mr_pt = _eval_global_fractional_topk_numba(
            sc_arr[sched_pt],
            y_arr[sched_pt],
            rk_arr[sched_pt],
            jitter_pt,
            k_ref_arr,
        )
        point_results[m_name] = {
            "hits": mh_pt,
            "precision": mh_pt / k_ref_arr,
            "risk": mr_pt,
            "risk_rate": mr_pt / k_ref_arr,
        }

        ph, nh, pr, nr = _bootstrap_global_const_fraction_numba(
            sc_arr[sched_bt],
            y_arr[sched_bt],
            rk_arr[sched_bt],
            jitter_bt,
            prot_mult,
            n_boot_sizes,
            fracs_sorted,
            k_refs_sorted,
        )
        boot_results[m_name] = {
            "precision_hits": ph[:, inv_k_order],
            "norm107_hits": nh[:, inv_k_order],
            "precision_risk": pr[:, inv_k_order],
            "norm107_risk": nr[:, inv_k_order],
        }

    return {
        "k_refs": list(k_refs),
        "n_proteins": n_prot,
        "n_components": int(comp_counts.shape[1]),
        "n_boot": int(n_boot),
        "n_rounds_point": int(n_rounds_point),
        "n_rounds_boot": int(n_rounds_boot),
        "n_boot_size_min": int(np.min(n_boot_sizes)),
        "n_boot_size_max": int(np.max(n_boot_sizes)),
        "n_boot_size_mean": float(np.mean(n_boot_sizes)),
        "n_frozen_components": int(np.sum(np.var(comp_counts, axis=0) == 0.0)),
        "point": point_results,
        "boot": boot_results,
    }


def summarize_boot_array(point_est: float, boot_arr: np.ndarray) -> dict[str, float]:
    b = np.asarray(boot_arr, dtype=np.float64)
    return {
        "point_est": float(point_est),
        "boot_mean": float(np.mean(b)),
        "boot_sd": float(np.std(b, ddof=1)),
        "ci95_lo": float(np.quantile(b, 0.025)),
        "ci95_hi": float(np.quantile(b, 0.975)),
        "prob_gt_0": float(np.mean(b > 0.0)),
        "shrinkage_bias": float(np.mean(b) - point_est),
    }
