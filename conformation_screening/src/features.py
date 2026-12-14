"""Task 10: Zero-leakage intra-group feature sets with explicit TM-blinding guard.

Feature families (all strictly intra-group, zero labels/IDs/reference scores/cross-group stats):
1. X_conf (15 dims): ordered strictly by pLDDT rank r1..r5 -> [pLDDT/100, pTM, PAE/30] x 5.
   NEVER touches the 5x5 pairwise TM matrix, NEVER encodes far-flags or distance-reordered slots!
2. X_geom (10 dims): the 10 unique pairwise clipped distances D(r_i, r_j) for 0 <= i < j < 5.
3. X_r1 (3 dims): [pLDDT(r1)/100, pTM(r1), PAE(r1)/30].
4. X_dq (2 dims): [D(c1, c2), Q(c1, c2)] on fixed pair (r1, far).
5. X_pair (10 dims): complete pair features on (r1, far).
6. X_rest3 (12 dims): permutation-invariant summary of the remaining 3 candidates on (r1, far).
7. X_all5 (22 dims): X_pair + X_rest3.
8. node_X (5 x 7) & edge_E (5 x 5 x 3): for role-aware permutation-invariant Deep Sets.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

FORBIDDEN_KEYS = frozenset(
    {
        "uniprot_id",
        "protein_id",
        "state_1_id",
        "state_2_id",
        "deposition_status1",
        "deposition_status2",
        "group_seed",
        "group_condition",
        "tm_ref1_64",
        "tm_ref2_64",
        "ref_tm_pair64",
        "G_d000",
        "Y_far_clip_d000",
        "Y_r5_d000",
        "state_d000",
    }
)

X_R1_NAMES = ("r1_plddt_norm", "r1_ptm", "r1_pae_norm")

X_CONF_NAMES = tuple(
    f"r{rk}_{met}"
    for rk in range(1, 6)
    for met in ("plddt_norm", "ptm", "pae_norm")
)

X_GEOM_NAMES = tuple(
    f"D_r{i + 1}_r{j + 1}"
    for i in range(5)
    for j in range(i + 1, 5)
)

X_DQ_NAMES = ("D", "Q")

X_PAIR_NAMES = (
    "D",
    "Q",
    "ptm_max_pair",
    "ptm_diff_c1_c2",
    "plddt_c1_norm",
    "plddt_c2_norm",
    "plddt_diff_c1_c2_norm",
    "pae_c1_norm",
    "pae_c2_norm",
    "pae_diff_c2_c1_norm",
)

X_REST3_NAMES = (
    "rest3_ptm_mean",
    "rest3_ptm_std",
    "rest3_plddt_mean_norm",
    "rest3_plddt_std_norm",
    "rest3_pae_mean_norm",
    "rest3_pae_std_norm",
    "rest3_dist_c1_mean",
    "rest3_dist_c1_min",
    "rest3_dist_c2_mean",
    "rest3_dist_c2_min",
    "rest3_closer_to_c2_frac",
    "rest3_internal_dist_mean",
)

X_ALL5_NAMES = X_PAIR_NAMES + X_REST3_NAMES

NODE_FEATURE_NAMES = (
    "plddt_norm",
    "ptm",
    "pae_norm",
    "is_c1",
    "is_c2",
    "dist_to_c1",
    "dist_to_c2",
)

EDGE_FEATURE_NAMES = ("dist_ij", "sim_ij", "is_self")


def assert_no_forbidden_keys(payload: Mapping[str, Any]) -> None:
    leaked = FORBIDDEN_KEYS.intersection(payload.keys())
    if leaked:
        raise ValueError(f"Leakage guard triggered! Forbidden keys: {sorted(leaked)}")


def build_alignment_free_features(
    plddt64: np.ndarray,
    ptm64: np.ndarray,
    pae64: np.ndarray,
    rank_order: np.ndarray,
) -> dict[str, np.ndarray]:
    """Strictly TM-matrix-blind feature builder (takes NO pairwise TM input at all).

    Returns:
      X_r1 [N_G, 3] float32
      X_conf [N_G, 15] float32 (ordered strictly r1..r5 by pLDDT)
      gap64 [N_G] float64 = pLDDT(r1) - pLDDT(r5)
      Q5_64 [N_G] float64 = min(pTM(r1), pTM(r5))
      r5_plddt64 [N_G] float64 = pLDDT(r5)
    """
    n_g = plddt64.shape[0]
    rows = np.arange(n_g)[:, None]
    p_ord = plddt64[rows, rank_order]  # [N_G, 5]
    q_ord = ptm64[rows, rank_order]
    a_ord = pae64[rows, rank_order]

    x_conf = np.empty((n_g, 15), dtype=np.float32)
    for k in range(5):
        x_conf[:, 3 * k + 0] = (p_ord[:, k] / 100.0).astype(np.float32)
        x_conf[:, 3 * k + 1] = q_ord[:, k].astype(np.float32)
        x_conf[:, 3 * k + 2] = (a_ord[:, k] / 30.0).astype(np.float32)

    x_r1 = x_conf[:, :3].copy()
    gap64 = (p_ord[:, 0] - p_ord[:, 4]).astype(np.float64)
    q5_64 = np.minimum(q_ord[:, 0], q_ord[:, 4]).astype(np.float64)
    r5_plddt64 = p_ord[:, 4].astype(np.float64)

    return {
        "X_r1": x_r1,
        "X_conf": x_conf,
        "gap64": gap64,
        "Q5_64": q5_64,
        "r5_plddt64": r5_plddt64,
    }


def build_geometry_and_pair_features(
    plddt64: np.ndarray,
    ptm64: np.ndarray,
    pae64: np.ndarray,
    d_mat64: np.ndarray,
    rank_order: np.ndarray,
    far_idx: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build X_geom (10), X_dq (2), X_pair (10), X_rest3 (12), X_all5 (22), node_X (5x7), edge_E (5x5x3)
    plus float64 rule scores D_far, Q_far, D_5.
    """
    n_g = plddt64.shape[0]
    rows = np.arange(n_g)

    # 1. X_geom: 10 unique pairwise distances in r1..r5 order
    x_geom = np.empty((n_g, 10), dtype=np.float32)
    col = 0
    for i in range(5):
        ri = rank_order[:, i]
        for j in range(i + 1, 5):
            rj = rank_order[:, j]
            x_geom[:, col] = d_mat64[rows, ri, rj].astype(np.float32)
            col += 1

    r1 = rank_order[:, 0]
    r5 = rank_order[:, 4]
    c1 = r1
    c2 = far_idx

    d_5_64 = d_mat64[rows, r1, r5].astype(np.float64)
    d_far_64 = d_mat64[rows, c1, c2].astype(np.float64)
    q_c1 = ptm64[rows, c1]
    q_c2 = ptm64[rows, c2]
    q_far_64 = np.minimum(q_c1, q_c2).astype(np.float64)
    p_c1 = plddt64[rows, c1]
    p_c2 = plddt64[rows, c2]
    a_c1 = pae64[rows, c1]
    a_c2 = pae64[rows, c2]

    x_dq = np.column_stack([d_far_64, q_far_64]).astype(np.float32)
    x_pair = np.column_stack(
        [
            d_far_64,
            q_far_64,
            np.maximum(q_c1, q_c2),
            q_c1 - q_c2,
            p_c1 / 100.0,
            p_c2 / 100.0,
            (p_c1 - p_c2) / 100.0,
            a_c1 / 30.0,
            a_c2 / 30.0,
            (a_c2 - a_c1) / 30.0,
        ]
    ).astype(np.float32)

    # Rest-3 indices vectorized: for each group, the 3 indices in 0..4 excluding c1 and c2
    rest_idx = np.empty((n_g, 3), dtype=np.int8)
    for g in range(n_g):
        ci, cj = int(c1[g]), int(c2[g])
        pos = 0
        for k in range(5):
            if k != ci and k != cj:
                rest_idx[g, pos] = k
                pos += 1

    rows3 = rows[:, None]
    q_r = ptm64[rows3, rest_idx]  # [N_G, 3]
    p_r = plddt64[rows3, rest_idx] / 100.0
    a_r = pae64[rows3, rest_idx] / 30.0
    d_c1_r = d_mat64[rows3, c1[:, None], rest_idx]
    d_c2_r = d_mat64[rows3, c2[:, None], rest_idx]
    closer_c2 = (d_c2_r < d_c1_r).astype(np.float64)  # Strict <, guaranteed 0 when d_c1_r == 0 & d_c2_r >= 0
    r0, r_1, r2 = rest_idx[:, 0], rest_idx[:, 1], rest_idx[:, 2]
    internal_d = (d_mat64[rows, r0, r_1] + d_mat64[rows, r0, r2] + d_mat64[rows, r_1, r2]) / 3.0

    x_rest3 = np.column_stack(
        [
            np.mean(q_r, axis=1),
            np.std(q_r, axis=1),
            np.mean(p_r, axis=1),
            np.std(p_r, axis=1),
            np.mean(a_r, axis=1),
            np.std(a_r, axis=1),
            np.mean(d_c1_r, axis=1),
            np.min(d_c1_r, axis=1),
            np.mean(d_c2_r, axis=1),
            np.min(d_c2_r, axis=1),
            np.mean(closer_c2, axis=1),
            internal_d,
        ]
    ).astype(np.float32)

    x_all5 = np.concatenate([x_pair, x_rest3], axis=1).astype(np.float32)

    # Role-aware 5-node tensor & 5x5 edge tensor (strictly permutation equivariant in node index 0..4)
    node_x = np.zeros((n_g, 5, 7), dtype=np.float32)
    node_x[:, :, 0] = (plddt64 / 100.0).astype(np.float32)
    node_x[:, :, 1] = ptm64.astype(np.float32)
    node_x[:, :, 2] = (pae64 / 30.0).astype(np.float32)
    node_x[rows, c1, 3] = 1.0
    node_x[rows, c2, 4] = 1.0
    node_x[:, :, 5] = d_mat64[rows, :, c1].astype(np.float32)
    node_x[:, :, 6] = d_mat64[rows, :, c2].astype(np.float32)

    edge_e = np.zeros((n_g, 5, 5, 3), dtype=np.float32)
    edge_e[:, :, :, 0] = d_mat64.astype(np.float32)
    edge_e[:, :, :, 1] = (1.0 - d_mat64).astype(np.float32)
    edge_e[:, :, :, 2] = np.eye(5, dtype=np.float32)[None, :, :]

    return {
        "X_geom": x_geom,
        "X_dq": x_dq,
        "X_pair": x_pair,
        "X_rest3": x_rest3,
        "X_all5": x_all5,
        "node_X": node_x,
        "edge_E": edge_e,
        "D_5_64": d_5_64,
        "D_far_64": d_far_64,
        "Q_far_64": q_far_64,
    }
