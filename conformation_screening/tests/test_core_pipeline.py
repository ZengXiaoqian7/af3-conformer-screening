"""Comprehensive unit test suite for conformation_screening (Tasks 03, 04, 10, 15).

Covers:
1. Canonical key normalization across all 4 modes + extra_ref prefixes (double prefix, path prefix, .tgz, u100-, x_masking vs afsample2).
2. Canonical tie-breaking independence from input order, candidate permutation, and presence/ordering of other groups.
3. Reference state matching & Y <= G invariant (no dual-state, single-state, dual-state, exact margin delta boundary).
4. Distance clipping (D_raw vs D_clip), M<=0 all-zero tie handling, rest3_closer_to_c2_frac == 0 on M<=0, uniform tie expectation.
5. Component isolation guard catching protein, component, and shared-PDB overlap.
6. Alignment-free TM-blinding guard & forbidden-key rejection.
7. Variable-length int32 balanced sampler on n_p in {200, 853, 915} (>255 indices, exact 10,000 rounds, visit diff <= 1, zero padding).
8. Budget evaluation invariants: K=0 -> 0 hits, monotonic curves, full-budget convergence on fixed pair, exact analytical random expectation.
9. Empty denominator / single-class fallback handling in weighted LR & Deep Sets.
10. Deep Sets strict permutation invariance (< 1e-5) under simultaneous node permutation.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.schema_unpack import canonical_candidate_id, canonical_tie_priority, normalize_candidate_key
from src.components_and_distances import (
    assert_split_isolation,
    compute_rank_orders_and_far,
    evaluate_pair_y,
    evaluate_states_vectorized,
    evaluate_uniform_tie_y,
)
from src.features import (
    assert_no_forbidden_keys,
    build_alignment_free_features,
    build_geometry_and_pair_features,
)
from src.sampling_and_eval import (
    build_variable_length_schedule,
    exact_random_budget_curve_ragged,
    simulate_budget_curve_ragged,
)
from src.models_tabular import fit_predict_lr_component_cv
from src.models_set import DeepSetsVerifier, count_trainable_parameters


class TestConformationScreeningCore(unittest.TestCase):
    def test_01_canonical_key_normalizer_all_modes(self) -> None:
        self.assertEqual(
            normalize_candidate_key("seed-12_sample-3/model.cif", "", "vanilla", "P71447"),
            ("", 12, 3, ""),
        )
        self.assertEqual(
            normalize_candidate_key("seed-9_sample-4/model.cif", "FRACTION_0.2", "afsample2", "P98194"),
            ("fraction_0.2", 9, 4, ""),
        )
        self.assertEqual(
            normalize_candidate_key("seed-9_sample-4/model.cif", "tm_scores_x_masking_fraction_0.9", "afsample2", "Q9NR30", is_extra_ref=True),
            ("fraction_0.9", 9, 4, "x_masking"),
        )
        self.assertEqual(
            normalize_candidate_key("seed-9_sample-4/model.cif", "tm_scores_afsample2_fraction_0.9", "afsample2", "P98194", is_extra_ref=True),
            ("fraction_0.9", 9, 4, "afsample2"),
        )
        self.assertEqual(
            normalize_candidate_key("seed-5_sample-0/model.cif", "DEPTH_256", "msa_subsampling", "P98194"),
            ("depth_256", 5, 0, ""),
        )
        # Clustering: double-prefix subdir, path-prefix file, u100-, and .tgz extra_ref all map identically
        k_sub = normalize_candidate_key("seed-2_sample-1/model.cif", "E1C7U0E1C7U0_U100-002", "clustering", "E1C7U0")
        k_path = normalize_candidate_key("e1c7u0_u100-002/seed-2_sample-1/model.cif", "", "clustering", "E1C7U0")
        k_ext = normalize_candidate_key("seed-2_sample-1/model.cif", "tm_scores_clustering_e1c7u0_u100-002.tgz", "clustering", "E1C7U0", is_extra_ref=True)
        self.assertEqual(k_sub[:3], ("e1c7u0_u100-002", 2, 1))
        self.assertEqual(k_path[:3], k_sub[:3])
        self.assertEqual(k_ext[:3], k_sub[:3])

    def test_02_canonical_tie_break_order_independence(self) -> None:
        # Permuting candidate storage order inside a group MUST yield the exact same physical candidate
        plddt = np.array([[90.0, 80.0, 80.0, 80.0, 80.0]], dtype=np.float64)
        d_zero = np.zeros((1, 5, 5), dtype=np.float64)
        tp = np.array(
            [[canonical_tie_priority(20261213, canonical_candidate_id("P00001", "vanilla", "", 1, s)) for s in range(5)]],
            dtype=np.uint64,
        )
        res1 = compute_rank_orders_and_far(plddt, d_zero, tp)
        far_phys_1 = int(res1["far_idx"][0])

        perm = np.array([3, 1, 4, 0, 2])
        res2 = compute_rank_orders_and_far(plddt[:, perm], d_zero[:, perm][:, :, perm], tp[:, perm])
        far_phys_2 = int(perm[int(res2["far_idx"][0])])
        self.assertEqual(far_phys_1, far_phys_2)

    def test_03_labels_and_y_le_g_and_uniform_tie(self) -> None:
        ref_pair = np.array([[0.75, 0.82]], dtype=np.float64)  # tau = 0.82
        p_idx = np.array([0, 0, 0], dtype=np.int32)
        tm1 = np.array(
            [
                [0.70, 0.72, 0.65, 0.60, 0.55],  # no state
                [0.90, 0.88, 0.86, 0.85, 0.84],  # single state 1
                [0.95, 0.92, 0.83, 0.70, 0.60],  # dual state (0,1,2 -> s1; 3 -> s2 if tm2=0.88)
            ],
            dtype=np.float64,
        )
        tm2 = np.array(
            [
                [0.70, 0.71, 0.68, 0.62, 0.50],
                [0.70, 0.72, 0.71, 0.70, 0.69],
                [0.70, 0.75, 0.82, 0.88, 0.85],  # cand 3 & 4 match state 2 (>0.82 & >tm1)
            ],
            dtype=np.float64,
        )
        state, g = evaluate_states_vectorized(tm1, tm2, ref_pair, p_idx, tm_min=0.8, delta=0.0)
        self.assertEqual(g.tolist(), [0, 0, 1])
        self.assertEqual(state[2].tolist(), [1, 1, 1, 2, 2])

        # Under delta=0.02, cand 2 (0.83 vs 0.82, diff=0.01) becomes unclassified!
        state_d02, g_d02 = evaluate_states_vectorized(tm1, tm2, ref_pair, p_idx, tm_min=0.8, delta=0.02)
        self.assertEqual(state_d02[2].tolist(), [1, 1, 0, 2, 2])
        self.assertEqual(g_d02[2], 1)

        # Uniform tie over all 4 others for group 2 when r1=0 (state 1): 2 of 4 others hit state 2 -> 0.5
        tie_mask = np.array([[False, True, True, True, True]] * 3, dtype=bool)
        unif_y = evaluate_uniform_tie_y(state, np.array([0, 0, 0], dtype=np.int8), tie_mask)
        self.assertAlmostEqual(float(unif_y[2]), 0.5, places=12)

        y_pair = evaluate_pair_y(state, np.array([0, 0, 0]), np.array([1, 1, 3]))
        self.assertTrue(np.all(y_pair <= g))
        self.assertEqual(y_pair.tolist(), [0, 0, 1])

    def test_04_distance_clipping_and_rest3_closer_zero_on_M_le_0(self) -> None:
        # Pairwise TM slightly > 1.0 gives D_raw < 0, clipped to 0 -> rest3_closer_to_c2_frac MUST be 0
        plddt = np.array([[95.0, 94.0, 93.0, 92.0, 91.0]], dtype=np.float64)
        ptm = np.array([[0.9, 0.9, 0.9, 0.9, 0.9]], dtype=np.float64)
        pae = np.array([[3.0, 3.1, 3.2, 3.3, 3.4]], dtype=np.float64)
        d_raw = np.full((1, 5, 5), -0.0005, dtype=np.float64)
        np.fill_diagonal(d_raw[0], 0.0)
        d_clip = np.maximum(0.0, d_raw)
        tp = np.array([[10, 20, 30, 40, 50]], dtype=np.uint64)
        rc = compute_rank_orders_and_far(plddt, d_clip, tp)
        self.assertEqual(int(rc["tie_count"][0]), 4)
        gm = build_geometry_and_pair_features(plddt, ptm, pae, d_clip, rc["rank_order"], rc["far_idx"])
        # col 10 of X_rest3 is rest3_closer_to_c2_frac
        self.assertEqual(float(gm["X_rest3"][0, 10]), 0.0)

    def test_05_component_isolation_and_forbidden_keys_guard(self) -> None:
        comp_ids = np.array([0, 0, 1, 2], dtype=np.int32)
        pdbs = [{"7MJS", "7N98"}, {"7MJS", "7N98"}, {"1AAA", "1BBB"}, {"2CCC", "2DDD"}]
        # Putting 0 in train and 1 in val MUST raise AssertionError (same component & shared PDB)
        with self.assertRaises(AssertionError):
            assert_split_isolation(np.array([0, 2]), np.array([1, 3]), comp_ids, pdbs)
        # Disjoint components MUST pass
        assert_split_isolation(np.array([0, 1, 2]), np.array([3]), comp_ids, pdbs)

        with self.assertRaises(ValueError):
            assert_no_forbidden_keys({"X_conf": np.zeros(1), "G_d000": np.zeros(1)})

    def test_06_tm_blinding_alignment_free_features(self) -> None:
        plddt = np.array([[91.0, 95.0, 88.0, 90.0, 85.0]], dtype=np.float64)
        ptm = np.array([[0.80, 0.85, 0.78, 0.81, 0.70]], dtype=np.float64)
        pae = np.array([[4.0, 3.0, 5.0, 4.5, 6.0]], dtype=np.float64)
        rank_ord = np.array([[1, 0, 3, 2, 4]], dtype=np.int8)
        af = build_alignment_free_features(plddt, ptm, pae, rank_ord)
        self.assertEqual(af["X_conf"].shape, (1, 15))
        self.assertAlmostEqual(float(af["gap64"][0]), 10.0, places=12)
        self.assertAlmostEqual(float(af["Q5_64"][0]), 0.70, places=12)

    def test_07_variable_length_int32_sampler_200_853_915(self) -> None:
        n_ps = np.array([200, 853, 915], dtype=np.int32)
        offs = np.concatenate([[0], np.cumsum(n_ps)]).astype(np.int32)
        uids = np.array(["P_200", "P0AEQ3_853", "P_915"])
        sched_loc, sched_glob = build_variable_length_schedule(offs, uids, mode_name="clustering", n_rounds=10000, base_seed=12345)
        self.assertEqual(sched_loc.dtype, np.int32)
        self.assertEqual(sched_loc.shape, (10000, 3))
        self.assertTrue(int(np.max(sched_loc[:, 1])) == 852 and int(np.max(sched_loc[:, 2])) == 914)
        for col_i, np_i in enumerate(n_ps):
            cnts = np.bincount(sched_loc[:, col_i], minlength=int(np_i))
            self.assertEqual(int(cnts.sum()), 10000)
            self.assertLessEqual(int(cnts.max() - cnts.min()), 1)
            self.assertTrue(np.all(sched_glob[:, col_i] >= offs[col_i]))
            self.assertTrue(np.all(sched_glob[:, col_i] < offs[col_i + 1]))

    def test_08_budget_zero_monotonicity_convergence_and_random_expectation(self) -> None:
        # 5 proteins with unequal group counts [20, 35, 50, 20, 25]
        n_ps = np.array([20, 35, 50, 20, 25], dtype=np.int32)
        offs = np.concatenate([[0], np.cumsum(n_ps)]).astype(np.int32)
        uids = np.array([f"P{i}" for i in range(5)])
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, size=int(offs[-1]), dtype=np.uint8)
        s1 = rng.random(int(offs[-1]))
        s2 = rng.random(int(offs[-1]))
        _, sched_g = build_variable_length_schedule(offs, uids, "test_mode", n_rounds=10000, base_seed=12345)

        sim1 = simulate_budget_curve_ragged(s1, y, sched_g, chunk_rounds=500, budget_tie_seed=13344)
        sim2 = simulate_budget_curve_ragged(s2, y, sched_g, chunk_rounds=500, budget_tie_seed=13344)
        rand_c = exact_random_budget_curve_ragged(y, offs)

        # Budget 0 -> 0 hits
        self.assertEqual(float(sim1["mean_hits"][0]), 0.0)
        self.assertEqual(float(rand_c[0]), 0.0)
        # Monotonicity
        self.assertTrue(np.all(np.diff(sim1["mean_hits"]) >= -1e-12))
        self.assertTrue(np.all(np.diff(sim2["mean_hits"]) >= -1e-12))
        # Full-budget convergence on identical fixed pair
        self.assertAlmostEqual(float(sim1["mean_hits"][-1]), float(sim2["mean_hits"][-1]), places=12)
        self.assertAlmostEqual(float(sim1["mean_hits"][-1]), float(rand_c[-1]), places=2)

    def test_09_single_class_fallback(self) -> None:
        x_tr = np.random.default_rng(0).normal(size=(40, 4)).astype(np.float32)
        y_tr = np.zeros(40, dtype=np.int64)  # single class
        w_tr = np.ones(40, dtype=np.float64)
        comp_tr = np.repeat(np.arange(4), 10)
        pidx_tr = comp_tr.copy()
        x_te = np.random.default_rng(1).normal(size=(10, 4)).astype(np.float32)
        pidx_te = np.full(10, 4, dtype=np.int32)
        comp_ids = np.arange(5, dtype=np.int32)
        res = fit_predict_lr_component_cv(x_tr, y_tr, w_tr, comp_tr, pidx_tr, x_te, pidx_te, comp_ids, None)
        self.assertTrue(res["single_class_fallback"])
        self.assertTrue(np.allclose(res["test_prob_raw"], 0.0))

    def test_10_deepsets_strict_permutation_invariance(self) -> None:
        torch.manual_seed(101)
        model = DeepSetsVerifier(node_dim=7, d_model=24, dropout=0.0)
        model.eval()
        self.assertEqual(count_trainable_parameters(model), 3385)

        rng = np.random.default_rng(99)
        batch = rng.normal(size=(16, 5, 7)).astype(np.float32)
        # Set exact binary role flags on cols 3 and 4
        batch[:, :, 3] = 0.0
        batch[:, :, 4] = 0.0
        batch[:, 0, 3] = 1.0
        batch[:, 3, 4] = 1.0

        with torch.no_grad():
            out_orig = model(torch.from_numpy(batch)).numpy()
            for perm in ([4, 2, 0, 3, 1], [1, 3, 4, 2, 0], [2, 1, 3, 0, 4]):
                out_perm = model(torch.from_numpy(batch[:, perm, :])).numpy()
                max_diff = float(np.max(np.abs(out_orig - out_perm)))
                self.assertLess(max_diff, 1e-5, f"DeepSets permutation diff {max_diff} >= 1e-5")


if __name__ == "__main__":
    unittest.main(verbosity=2)
