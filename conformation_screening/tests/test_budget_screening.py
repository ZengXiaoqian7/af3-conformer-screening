"""Comprehensive unit tests for the second-round budget screening, nested geometry LR,
exact fast bootstrap kernel, divergence identities, and sequence homology isolation modules.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.budget_cross_eval import (
    audit_divergence_within_folds,
    evaluate_within_folds_budget_grid,
    paired_component_bootstrap_multi_k,
)
from src.homology_isolation import (
    BLOSUM62,
    build_balanced_unlabeled_component_folds,
    build_union_connected_components,
    encode_sequence,
    nw_affine_pair,
    sw_affine_pair,
)
from src.nested_geometry_lr import (
    NESTED_LEVEL_SPECS,
    build_nested_level_matrix,
    mask_unauthorized_distances,
    theoretical_unique_pair_counts,
)
from src.sampling_and_eval import build_variable_length_schedule, generate_component_stratified_boot_draws


class TestBudgetScreeningPipeline(unittest.TestCase):
    def test_01_fast_bootstrap_exact_match_to_bruteforce_lexsort(self) -> None:
        """Exact multiplicity-walk bootstrap kernel must match brute-force lexicographic sort to <1e-12."""
        rng = np.random.default_rng(7)
        n_prot = 25
        n_groups_per_p = 10
        offs = np.arange(0, (n_prot + 1) * n_groups_per_p, n_groups_per_p, dtype=np.int32)
        uids = np.array([f"P{i:03d}" for i in range(n_prot)])
        _, sched_glob = build_variable_length_schedule(offs, uids, "test_mode", n_rounds=60, base_seed=12345)

        fold_ids = np.array([i % 5 for i in range(n_prot)], dtype=np.int32)  # 5 proteins/fold
        comp_ids = np.arange(n_prot, dtype=np.int32)
        comp_ids[5] = comp_ids[0]  # make one doubleton in fold 0!

        scores = rng.choice([0.0, 0.2, 0.5, 0.8], size=n_prot * n_groups_per_p)  # heavy ties!
        y5 = rng.integers(0, 2, size=n_prot * n_groups_per_p, dtype=np.int8)
        yf = rng.integers(0, 2, size=n_prot * n_groups_per_p, dtype=np.int8)

        fast_res = paired_component_bootstrap_multi_k(
            {"rk": (scores, [("Y5", y5), ("Yf", yf)])},
            fold_ids, comp_ids, sched_glob,
            k_per_fold_list=[1, 2, 4],
            n_boot=25, boot_seed=27182, round_start=0, round_end=40, budget_tie_seed=13344,
        )

        # Brute-force reference using exact lexicographic sort (score, base_jitter, copy_id)
        boot_by_fold = generate_component_stratified_boot_draws(fold_ids, comp_ids, n_boot=25, boot_seed=27182)
        from src.sampling_and_eval import _round_boundary_jitter

        ref_y5 = np.zeros((3, 25), dtype=np.float64)
        ref_yf = np.zeros((3, 25), dtype=np.float64)
        ks = [1, 2, 4]
        for fi, draws in boot_by_fold.items():
            p_in_f = np.where(fold_ids == fi)[0]
            nf = len(p_in_f)
            glob_to_loc = {int(p): i for i, p in enumerate(p_in_f)}
            base_j = _round_boundary_jitter(nf, 0, sched_glob.shape[0], 13344, 100 + fi, p_in_f)[:, :40]
            for b in range(25):
                p_b = draws[b]
                loc_b = np.array([glob_to_loc[int(p)] for p in p_b])
                for r in range(40):
                    g_r = sched_glob[r, p_b]
                    s_r = scores[g_r]
                    j_r = base_j[loc_b, r]
                    copy_id = np.arange(nf)
                    ord_r = np.lexsort((copy_id, j_r, s_r))[::-1]
                    for ki, kv in enumerate(ks):
                        sel_g = g_r[ord_r[:kv]]
                        ref_y5[ki, b] += float(np.sum(y5[sel_g])) / 40.0
                        ref_yf[ki, b] += float(np.sum(yf[sel_g])) / 40.0

        self.assertLess(float(np.max(np.abs(fast_res["Y5"] - ref_y5))), 1e-12)
        self.assertLess(float(np.max(np.abs(fast_res["Yf"] - ref_yf))), 1e-12)

    def test_02_divergence_and_2x2_two_path_identities(self) -> None:
        """Verify only_far - only_r5 == H(rank,far,K) - H(rank,r5,K) and two-path sum == D - A."""
        rng = np.random.default_rng(42)
        n_prot = 25
        n_g = 10
        offs = np.arange(0, (n_prot + 1) * n_g, n_g, dtype=np.int32)
        uids = np.array([f"P{i:03d}" for i in range(n_prot)])
        _, sched_glob = build_variable_length_schedule(offs, uids, "div_test", n_rounds=100, base_seed=12345)
        fold_ids = np.array([i % 5 for i in range(n_prot)], dtype=np.int32)

        N = n_prot * n_g
        s5 = rng.random(N)
        sf = rng.random(N)
        g = rng.integers(0, 2, size=N, dtype=np.int8)
        y5 = (g & rng.integers(0, 2, size=N, dtype=np.int8)).astype(np.int8)
        yf = (g & rng.integers(0, 2, size=N, dtype=np.int8)).astype(np.int8)
        r5_ne_far = ((y5 != yf) | (rng.random(N) < 0.5)).astype(np.int8)
        ptm = rng.random(N)

        gA = evaluate_within_folds_budget_grid(s5, y5, g, ptm, offs, fold_ids, sched_glob, chunk_rounds=50)
        gB = evaluate_within_folds_budget_grid(sf, y5, g, ptm, offs, fold_ids, sched_glob, chunk_rounds=50)
        gC = evaluate_within_folds_budget_grid(s5, yf, g, ptm, offs, fold_ids, sched_glob, chunk_rounds=50)
        gD = evaluate_within_folds_budget_grid(sf, yf, g, ptm, offs, fold_ids, sched_glob, chunk_rounds=50)

        pA = {p["K"]: p["expected_hits"] for p in gA["points"]}
        pB = {p["K"]: p["expected_hits"] for p in gB["points"]}
        pC = {p["K"]: p["expected_hits"] for p in gC["points"]}
        pD = {p["K"]: p["expected_hits"] for p in gD["points"]}

        # Full-budget convergence on fixed target
        self.assertAlmostEqual(pA[25], pB[25], places=10)
        self.assertAlmostEqual(pC[25], pD[25], places=10)

        # Two-path average identity: 0.5*((C-A)+(D-B)) + 0.5*((B-A)+(D-C)) == D - A
        for K in (5, 10, 15, 20):
            avg_sel = 0.5 * ((pC[K] - pA[K]) + (pD[K] - pB[K]))
            avg_rnk = 0.5 * ((pB[K] - pA[K]) + (pD[K] - pC[K]))
            self.assertAlmostEqual(avg_sel + avg_rnk, pD[K] - pA[K], places=12)
            # Interaction identity: (D-B)-(C-A) == (D-C)-(B-A)
            self.assertAlmostEqual((pD[K] - pB[K]) - (pC[K] - pA[K]), (pD[K] - pC[K]) - (pB[K] - pA[K]), places=12)

        # Divergence audit exact identity
        div_rows = audit_divergence_within_folds(s5, y5, yf, r5_ne_far, fold_ids, sched_glob, [1, 2, 4], chunk_rounds=50)
        for rr in div_rows:
            K = rr["K"]
            self.assertAlmostEqual(rr["net_only_far_minus_only_r5"], pC[K] - pA[K], places=4)
            self.assertLess(float(rr["identity_abs_err"]), 1e-9)

    def test_03_nested_lr_unauthorized_distance_masking_and_pair_accounting(self) -> None:
        """Corrupting unauthorized entries of d_mat64 must leave L0/L1/L2 feature matrices bit-identical."""
        rng = np.random.default_rng(123)
        n_g = 30
        x_conf = rng.random((n_g, 15)).astype(np.float32)
        d_mat = rng.random((n_g, 5, 5))
        d_mat = 0.5 * (d_mat + np.swapaxes(d_mat, 1, 2))
        for k in range(5):
            d_mat[:, k, k] = 0.0
        rank_order = np.array([rng.permutation(5) for _ in range(n_g)], dtype=np.int32)

        for spec in NESTED_LEVEL_SPECS:
            lid = spec["level_id"]
            xm_orig = build_nested_level_matrix(x_conf, None if lid == "L0_conf_0dist" else d_mat, rank_order, lid)
            d_corrupt = mask_unauthorized_distances(d_mat, rank_order, lid, fill_value=999.0)
            xm_mask = build_nested_level_matrix(x_conf, None if lid == "L0_conf_0dist" else d_corrupt, rank_order, lid)
            self.assertTrue(np.array_equal(xm_orig, xm_mask), f"Masking invariance failed for {lid}")

        # Verify theoretical pair counts against instruction Sec 3 example (N=107, K=20)
        self.assertEqual(theoretical_unique_pair_counts(0, "r5", 107, 20)["total_unique_pairs"], 0)
        self.assertEqual(theoretical_unique_pair_counts(0, "far", 107, 20)["total_unique_pairs"], 80)
        self.assertEqual(theoretical_unique_pair_counts(1, "r5", 107, 20)["total_unique_pairs"], 107)
        self.assertEqual(theoretical_unique_pair_counts(1, "far", 107, 20)["total_unique_pairs"], 167)
        self.assertEqual(theoretical_unique_pair_counts(4, "far", 107, 20)["total_unique_pairs"], 428)
        self.assertEqual(theoretical_unique_pair_counts(7, "far", 107, 20)["total_unique_pairs"], 749)
        self.assertEqual(theoretical_unique_pair_counts(10, "far", 107, 20)["total_unique_pairs"], 1070)

    def test_05_deepsets_7n_unused_3pair_masking_invariance(self) -> None:
        """DeepSets uses ONLY 7 unique pairs (4 from r1 + 3 from far to rest3); corrupting the 3
        intra-rest3 distances in d_mat64 must leave node_X and DeepSetsVerifier.forward bit-identical.
        """
        import torch
        from src.features import build_geometry_and_pair_features
        from src.models_set import DeepSetsVerifier

        rng = np.random.default_rng(77)
        n_g = 24
        plddt = rng.uniform(50.0, 98.0, size=(n_g, 5))
        ptm = rng.uniform(0.3, 0.95, size=(n_g, 5))
        pae = rng.uniform(2.0, 25.0, size=(n_g, 5))
        d_mat = rng.uniform(0.0, 0.5, size=(n_g, 5, 5))
        d_mat = 0.5 * (d_mat + np.swapaxes(d_mat, 1, 2))
        for k in range(5):
            d_mat[:, k, k] = 0.0
        rank_order = np.argsort(-plddt, axis=1).astype(np.int32)
        r1 = rank_order[:, 0]
        far = np.array([int(np.argmax(d_mat[g, r1[g]])) for g in range(n_g)], dtype=np.int32)
        for g in range(n_g):
            if far[g] == r1[g]:
                far[g] = rank_order[g, 4]

        d_corrupt = d_mat.copy()
        for g in range(n_g):
            rest = [k for k in range(5) if k != int(r1[g]) and k != int(far[g])]
            for a_i in range(3):
                for b_i in range(a_i + 1, 3):
                    ra, rb = rest[a_i], rest[b_i]
                    d_corrupt[g, ra, rb] = 999.0
                    d_corrupt[g, rb, ra] = 999.0

        f_orig = build_geometry_and_pair_features(plddt, ptm, pae, d_mat, rank_order, far)
        f_mask = build_geometry_and_pair_features(plddt, ptm, pae, d_corrupt, rank_order, far)
        self.assertTrue(np.array_equal(f_orig["node_X"], f_mask["node_X"]))
        # Sanity check: LR_all5 X_all5 DOES change because it uses internal_d on rest3!
        self.assertGreater(float(np.max(np.abs(f_orig["X_all5"] - f_mask["X_all5"]))), 100.0)

        torch.manual_seed(0)
        model = DeepSetsVerifier(node_dim=7, d_model=24, dropout=0.0)
        model.eval()
        with torch.no_grad():
            out_orig = model(torch.from_numpy(f_orig["node_X"])).numpy()
            out_mask = model(torch.from_numpy(f_mask["node_X"])).numpy()
        self.assertTrue(np.array_equal(out_orig, out_mask))

    def test_06_rcsb_auth_label_collision_resolver(self) -> None:
        """Resolver must prefer label_asym_id when auth_asym_id collides with DNA or wrong subunit,
        and legacy helper must faithfully reconstruct the pre-fix auth-first behavior."""
        from scripts.run_homology_isolation import (
            resolve_rcsb_reference_chain,
            resolve_rcsb_reference_chain_legacy_auth_first,
        )

        mock_pdbs = {
            "6WFQ": [
                {
                    "pdb_id": "6WFQ", "entity_id": "2", "polymer_type": "DNA", "is_protein": False,
                    "auth_asym_ids": ["A"], "label_asym_ids": ["C"], "uniprot_ids": [],
                    "description": "15-nt DNA", "length": 15, "sequence": "GGTATAACAGGTATA",
                },
                {
                    "pdb_id": "6WFQ", "entity_id": "1", "polymer_type": "Protein", "is_protein": True,
                    "auth_asym_ids": ["C", "D"], "label_asym_ids": ["A", "B"], "uniprot_ids": ["P0A8W0"],
                    "description": "NanR", "length": 263, "sequence": "M" * 263,
                },
            ],
            "3PUW": [
                {
                    "pdb_id": "3PUW", "entity_id": "4", "polymer_type": "Protein", "is_protein": True,
                    "auth_asym_ids": ["A", "B"], "label_asym_ids": ["D", "E"], "uniprot_ids": ["P68187"],
                    "description": "MalK", "length": 381, "sequence": "A" * 381,
                },
                {
                    "pdb_id": "3PUW", "entity_id": "1", "polymer_type": "Protein", "is_protein": True,
                    "auth_asym_ids": ["E"], "label_asym_ids": ["A"], "uniprot_ids": ["P0AEX9"],
                    "description": "MalE", "length": 378, "sequence": "G" * 378,
                },
            ],
            "5MKK": [
                {
                    "pdb_id": "5MKK", "entity_id": "2", "polymer_type": "Protein", "is_protein": True,
                    "auth_asym_ids": ["B"], "label_asym_ids": ["B"], "uniprot_ids": ["Q72J04"],
                    "description": "TmrB", "length": 577, "sequence": "V" * 577,
                },
                {
                    "pdb_id": "5MKK", "entity_id": "1", "polymer_type": "Protein", "is_protein": True,
                    "auth_asym_ids": ["A"], "label_asym_ids": ["A"], "uniprot_ids": ["Q72J05"],
                    "description": "TmrA", "length": 611, "sequence": "L" * 611,
                },
            ],
        }
        leg1 = resolve_rcsb_reference_chain_legacy_auth_first("P0A8W0", "P0A8W0", "6WFQ_A", mock_pdbs)
        self.assertFalse(leg1["is_protein"])
        self.assertFalse(leg1["matches_target_uniprot"])
        leg2 = resolve_rcsb_reference_chain_legacy_auth_first("P0AEX9", "P0AEX9", "3PUW_A", mock_pdbs)
        self.assertFalse(leg2["matches_target_uniprot"])

        r1 = resolve_rcsb_reference_chain("P0A8W0", "P0A8W0", "6WFQ_A", mock_pdbs)
        self.assertTrue(r1["matches_target_uniprot"])
        self.assertEqual(r1["chain_match_mode"], "label_asym_id_uniprot_match")
        self.assertEqual(r1["length"], 263)

        r2 = resolve_rcsb_reference_chain("P0AEX9", "P0AEX9", "3PUW_A", mock_pdbs)
        self.assertTrue(r2["matches_target_uniprot"])
        self.assertEqual(r2["chain_match_mode"], "label_asym_id_uniprot_match")
        self.assertEqual(r2["length"], 378)

        r3 = resolve_rcsb_reference_chain("Q72J05", "Q72J05", "5MKK_B", mock_pdbs)
        self.assertFalse(r3["matches_target_uniprot"])
        self.assertEqual(r3["uniprot_ids"], ["Q72J04"])

    def test_07_paired_bootstrap_hit_and_risk_cross_budget_consistency(self) -> None:
        """Verify simultaneous (hit, low-conf risk) bootstrap and cross-budget difference identity."""
        rng = np.random.default_rng(109)
        n_prot = 25
        n_g = 8
        offs = np.arange(0, (n_prot + 1) * n_g, n_g, dtype=np.int32)
        uids = np.array([f"Q{i:03d}" for i in range(n_prot)])
        _, sched_glob = build_variable_length_schedule(offs, uids, "risk_boot_test", n_rounds=30, base_seed=12345)
        fold_ids = np.array([i % 5 for i in range(n_prot)], dtype=np.int32)
        comp_ids = np.arange(n_prot, dtype=np.int32)

        N = n_prot * n_g
        s_a = rng.random(N)
        s_b = rng.random(N)
        g = rng.integers(0, 2, size=N, dtype=np.int8)
        y = (g & rng.integers(0, 2, size=N, dtype=np.int8)).astype(np.int8)
        risk = ((g == 0) & (rng.random(N) < 0.4)).astype(np.int8)

        res = paired_component_bootstrap_multi_k(
            {
                "A": (s_a, [("A__hit", y), ("A__risk", risk)]),
                "B": (s_b, [("B__hit", y), ("B__risk", risk)]),
            },
            fold_ids,
            comp_ids,
            sched_glob,
            k_per_fold_list=[1, 3, 4],
            n_boot=20,
            boot_seed=27182,
            round_start=0,
            round_end=30,
            budget_tie_seed=13344,
        )
        for ki, K_tot in enumerate([5, 15, 20]):
            self.assertTrue(np.all(res["A__hit"][ki] + res["A__risk"][ki] <= float(K_tot) + 1e-12))
            self.assertTrue(np.all(res["B__hit"][ki] + res["B__risk"][ki] <= float(K_tot) + 1e-12))
        diff_k1 = res["B__hit"][0] - res["A__hit"][0]
        diff_k3 = res["B__hit"][1] - res["A__hit"][1]
        cb_1 = diff_k3 - diff_k1
        cb_2 = (res["B__hit"][1] - res["B__hit"][0]) - (res["A__hit"][1] - res["A__hit"][0])
        self.assertLess(float(np.max(np.abs(cb_1 - cb_2))), 1e-12)

    def test_04_homology_alignment_coverage_and_union_fold_isolation(self) -> None:
        """Verify BLOSUM62 affine-gap SW/NW accuracy, bidirectional coverage gating, and union-fold isolation."""
        seq1 = "MKTLVVLGAGVIGLSTALCIHERYHSKKLQPLDVYVAER"  # 39 aa
        # Identical sequence
        e1 = encode_sequence(seq1)
        sc, nid, ncol, nra, nrb = sw_affine_pair(e1, e1, BLOSUM62, 11, 1)
        self.assertEqual(nid, len(seq1))
        self.assertEqual(ncol, len(seq1))
        self.assertEqual(nra, len(seq1))
        self.assertEqual(nrb, len(seq1))

        # Global NW on identical sequence
        _, nw_id, nw_col = nw_affine_pair(e1, e1, BLOSUM62, 11, 1)
        self.assertEqual(nw_id, len(seq1))
        self.assertEqual(nw_col, len(seq1))

        # Short-domain match (seq1 embedded inside a 2.5x longer unrelated sequence -> fails min_cov >= 0.80)
        seq_long = "PPPPPPPPPPPPPPPPPPPPPPPPPPPPPP" + seq1 + "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWW"
        e_long = encode_sequence(seq_long)
        _, nid2, ncol2, nra2, nrb2 = sw_affine_pair(e1, e_long, BLOSUM62, 11, 1)
        self.assertGreaterEqual(nid2 / float(ncol2), 0.95)
        self.assertLess(min(nra2 / float(len(seq1)), nrb2 / float(len(seq_long))), 0.50)

        # Union connected components & balanced fold isolation
        base_pdb = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
        hom_edges = [(1, 2), (4, 5), (5, 6)]  # {0,1,2} size 3, {4,5,6} size 3
        c_id, c_sz = build_union_connected_components(10, base_pdb, hom_edges)
        self.assertEqual(int(c_sz[0]), 3)
        self.assertEqual(int(c_sz[4]), 3)
        self.assertEqual(len(np.unique(c_id)), 6)

        folds = build_balanced_unlabeled_component_folds(c_id, n_folds=5, seed=2026)
        # Verify no component crosses folds
        for c in np.unique(c_id):
            f_set = set(int(folds[i]) for i in range(10) if c_id[i] == c)
            self.assertEqual(len(f_set), 1)


if __name__ == "__main__":
    unittest.main()
