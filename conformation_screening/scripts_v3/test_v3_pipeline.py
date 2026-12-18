#!/usr/bin/env python3
"""Unit tests for v3 statistical engine & mathematical invariants."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_v3_01_sampling_ranking_external import rank_candidates_by_metric
from run_v3_03_diversity_traps_and_gating import build_gating_scores
from src.homology_isolation import build_balanced_unlabeled_component_folds
from v3_stats import (
    _eval_global_fractional_topk_numba,
    evaluate_methods_const_fraction_bootstrap,
    generate_unstratified_component_draws,
)


def test_zero_frozen_components_in_unstratified_bootstrap() -> None:
    """Even with unique multi-protein component sizes (e.g. one size-5 and four size-2), ZERO components freeze."""
    comp_ids = np.array([0] * 5 + [1, 1, 2, 2, 3, 3, 4, 4] + list(range(5, 99)), dtype=np.int32)
    assert len(comp_ids) == 107
    _, offsets, comp_counts = generate_unstratified_component_draws(comp_ids, n_boot=2000, boot_seed=27182)
    n_frozen = int(np.sum(np.var(comp_counts, axis=0) == 0.0))
    assert n_frozen == 0, f"Expected 0 frozen components, got {n_frozen}"
    # Average resampled protein count should closely match 107
    sizes = np.diff(offsets)
    assert abs(float(np.mean(sizes)) - 107.0) < 0.5


def test_constant_fraction_null_unbiased() -> None:
    """Under constant (uninformative) score, constant-fraction normalized Hits107 has ~0 bias."""
    rng = np.random.default_rng(42)
    n_prot = 107
    # Build synthetic 1-group-per-protein schedule over 200 rounds
    comp_ids = np.array([0] * 5 + [1, 1, 2, 2] + list(range(3, 101)), dtype=np.int32)
    assert len(comp_ids) == n_prot
    y = rng.integers(0, 2, size=n_prot).astype(np.float64)
    sc = np.zeros(n_prot, dtype=np.float64)
    rk = np.zeros(n_prot, dtype=np.float64)
    sched = np.tile(np.arange(n_prot, dtype=np.int32), (400, 1))

    ev = evaluate_methods_const_fraction_bootstrap(
        {"const": sc}, {"const": y}, {"const": rk}, comp_ids, sched,
        k_refs=(20, 50), n_boot=1000, boot_seed=123, n_rounds_point=400, n_rounds_boot=200,
    )
    expected_20 = 20.0 * float(np.mean(y))
    expected_50 = 50.0 * float(np.mean(y))
    b20 = float(np.mean(ev["boot"]["const"]["norm107_hits"][:, 0]))
    b50 = float(np.mean(ev["boot"]["const"]["norm107_hits"][:, 1]))
    assert abs(b20 - expected_20) < 0.15, f"Bias at K=20: {b20} vs {expected_20}"
    assert abs(b50 - expected_50) < 0.30, f"Bias at K=50: {b50} vs {expected_50}"
    # Exact identity norm107_hits == K_ref * precision
    assert np.allclose(ev["boot"]["const"]["norm107_hits"][:, 0], 20.0 * ev["boot"]["const"]["precision_hits"][:, 0], atol=1e-12)


def test_exact_2key_sort_tiny_scores() -> None:
    """Verify exact 2-key Shell sort never corrupts ordering of very tiny positive scores (e.g. 1e-13)."""
    s = np.array([[1e-13], [2e-13], [0.0], [3e-13]], dtype=np.float64)
    y = np.array([[0.0], [0.0], [0.0], [1.0]], dtype=np.float64)
    r = np.zeros_like(y)
    # Give jitter in reverse order of s to prove jitter NEVER overrides distinct tiny scores
    j = np.array([[0.99], [0.98], [1.00], [0.01]], dtype=np.float64)
    mh, _ = _eval_global_fractional_topk_numba(s, y, r, j, np.array([1.0], dtype=np.float64))
    assert mh[0] == 1.0, f"Tiny score ordering corrupted by jitter: mh={mh[0]}"


def test_tier_gate_eliminates_d0_zero_trap() -> None:
    """Any folded group (Q >= q0, even with D=0) strictly outranks any unfolded group (Q < q0, even D=0.9)."""
    d = np.array([0.0, 0.05, 0.90, 0.50], dtype=np.float64)
    q = np.array([0.85, 0.72, 0.40, 0.69], dtype=np.float64)
    rules = build_gating_scores(d, q)
    # Pure multiplicative DQ_p4 puts D=0, Q=0.85 LAST (score 0 < 0.9*0.4^4 = 0.02304)
    assert rules["DQ_p4"][0] < rules["DQ_p4"][2]
    # TierGate_q0.70 puts BOTH Q>=0.70 groups strictly above BOTH Q<0.70 groups
    tg = rules["TierGate_q0.70"]
    assert tg[1] > tg[0] > tg[3] > tg[2]
    # FloorPower_p4_eps0.01 keeps rigid folded D=0,Q=0.85 above very low-Q D=0.9,Q=0.35
    d2 = np.array([0.0, 0.90], dtype=np.float64)
    q2 = np.array([0.90, 0.25], dtype=np.float64)
    r2 = build_gating_scores(d2, q2)
    assert r2["FloorPower_p4_eps0.01"][0] > r2["FloorPower_p4_eps0.01"][1]


def test_state_swap_invariance() -> None:
    """Unsigned state separation (|Δc| and max(AUC, 1-AUC)) is strictly invariant to swapping state 1 <-> 2."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(7)
    s1 = rng.normal(92.0, 2.0, size=100)
    s2 = rng.normal(86.0, 3.0, size=30)
    y_a = np.concatenate([np.ones(len(s1)), np.zeros(len(s2))])
    y_b = np.concatenate([np.zeros(len(s1)), np.ones(len(s2))])
    sc = np.concatenate([s1, s2])
    auc_a = roc_auc_score(y_a, sc)
    auc_b = roc_auc_score(y_b, sc)
    assert abs(max(auc_a, 1.0 - auc_a) - max(auc_b, 1.0 - auc_b)) < 1e-12
    assert abs(abs(np.mean(s1) - np.mean(s2)) - abs(np.mean(s2) - np.mean(s1))) < 1e-12


def test_homology_fold_disjointness() -> None:
    """Balanced component fold assignment never splits any component across folds."""
    comp_ids = np.array([0] * 7 + [1] * 4 + [2, 2, 3, 3] + list(range(4, 96)), dtype=np.int32)
    for sd in (2026, 2027, 2030):
        f_ids = build_balanced_unlabeled_component_folds(comp_ids, n_folds=5, seed=sd)
        for cid in np.unique(comp_ids):
            fs = set(f_ids[comp_ids == cid].tolist())
            assert len(fs) == 1, f"Component {cid} split across folds {fs}"


def test_rank_order_tie_breaking() -> None:
    """Verify deterministic rank ordering with ties broken strictly by tie_priority descending."""
    m = np.array([[90.0, 90.0, 85.0, 95.0, 85.0]], dtype=np.float64)
    tp = np.array([[10, 50, 100, 1, 200]], dtype=np.uint64)
    rk = rank_candidates_by_metric(m, tp)
    assert rk[0].tolist() == [3, 1, 0, 4, 2]


def test_mult_scan_matches_brute_force_exact() -> None:
    """Verify pre-sorted multiplicity-scan bootstrap matches brute-force duplicated-slot sort to 1e-12."""
    from v3_stats import _bootstrap_global_const_fraction_numba
    rng = np.random.default_rng(99)
    n_prot, n_r, n_boot = 25, 40, 30
    # Include deliberate exact score ties (0.0 and 0.5)
    s = rng.choice(np.array([0.0, 0.2, 0.5, 0.8, 1.0]), size=(n_prot, n_r))
    y = rng.integers(0, 2, size=(n_prot, n_r)).astype(np.float64)
    rk = rng.integers(0, 2, size=(n_prot, n_r)).astype(np.float64)
    j = rng.random((n_prot, n_r))
    comp_ids = np.array([0, 0, 0, 1, 1] + list(range(2, 22)), dtype=np.int32)
    flat_slots, offsets, comp_counts = generate_unstratified_component_draws(comp_ids, n_boot=n_boot, boot_seed=77)
    n_boot_sizes = np.diff(offsets).astype(np.int32)
    prot_mult = np.ascontiguousarray(comp_counts[:, comp_ids], dtype=np.int32)
    k_refs = np.array([5.0, 12.0, 20.0], dtype=np.float64)
    fracs = k_refs / float(n_prot)

    ph_fast, nh_fast, pr_fast, nr_fast = _bootstrap_global_const_fraction_numba(
        s, y, rk, j, prot_mult, n_boot_sizes, fracs, k_refs
    )
    # Brute-force reference on each draw
    for b in range(n_boot):
        slots = flat_slots[offsets[b] : offsets[b + 1]]
        nb = len(slots)
        q_b = fracs * float(nb)
        # Keep exact tie order identical to base_jitter
        mh, mr = _eval_global_fractional_topk_numba(s[slots], y[slots], rk[slots], j[slots], q_b)
        assert np.allclose(ph_fast[b], mh / q_b, atol=1e-12)
        assert np.allclose(pr_fast[b], mr / q_b, atol=1e-12)
        assert np.allclose(nh_fast[b], (mh / q_b) * k_refs, atol=1e-12)
        assert np.allclose(nr_fast[b], (mr / q_b) * k_refs, atol=1e-12)


def main() -> None:
    tests = [
        test_zero_frozen_components_in_unstratified_bootstrap,
        test_constant_fraction_null_unbiased,
        test_exact_2key_sort_tiny_scores,
        test_mult_scan_matches_brute_force_exact,
        test_tier_gate_eliminates_d0_zero_trap,
        test_state_swap_invariance,
        test_homology_fold_disjointness,
        test_rank_order_tie_breaking,
    ]
    for fn in tests:
        fn()
        print(f"  PASS: {fn.__name__}")
    print(f"All {len(tests)} v3 unit tests passed.")


if __name__ == "__main__":
    main()
