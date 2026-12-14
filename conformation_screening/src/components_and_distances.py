"""Task 04: Shared-PDB connected components, unlabeled outer 5-fold component splits,
distance clipping (D_raw vs D_clip), canonical tie-breaking, and uniform tie expectations.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def build_shared_pdb_components(proteins: list[Any]) -> dict[str, Any]:
    """Re-assert 207 designated + 12 extra PDBs (disjoint), 7 shared PDBs -> 4 doubletons + 99 singletons."""
    n = len(proteins)
    desig_pdbs: set[str] = set()
    extra_pdbs: set[str] = set()
    pdb_to_pidx: dict[str, set[int]] = defaultdict(set)
    pidx_to_pdbs: list[set[str]] = []

    for i, p in enumerate(proteins):
        c1 = str(p.state_1_id).split("_")[0].upper()
        c2 = str(p.state_2_id).split("_")[0].upper()
        desig_pdbs.update((c1, c2))
        pdb_to_pidx[c1].add(i)
        pdb_to_pidx[c2].add(i)
        pset = {c1, c2}
        if p.other_references_tm_scores_to_designated_refs:
            for r in p.other_references_tm_scores_to_designated_refs:
                cr = str(r).split("_")[0].upper()
                extra_pdbs.add(cr)
                pdb_to_pidx[cr].add(i)
                pset.add(cr)
        pidx_to_pdbs.append(pset)

    if len(desig_pdbs) != 207:
        raise AssertionError(f"Expected 207 unique designated PDBs, got {len(desig_pdbs)}")
    if len(extra_pdbs) != 12:
        raise AssertionError(f"Expected 12 unique extra PDBs, got {len(extra_pdbs)}")
    if desig_pdbs & extra_pdbs:
        raise AssertionError(f"Unexpected intersection between designated and extra PDBs: {desig_pdbs & extra_pdbs}")

    # Union-Find across 107 proteins via shared 4-char PDB codes
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    shared_pdbs: dict[str, list[str]] = {}
    for code, pidxs in sorted(pdb_to_pidx.items()):
        if len(pidxs) > 1:
            plist = sorted(pidxs)
            shared_pdbs[code] = [str(proteins[i].uniprot_id) for i in plist]
            for j in plist[1:]:
                union(plist[0], j)

    comp_groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_groups[find(i)].append(i)

    # Sort components deterministically by smallest protein index
    sorted_comps = sorted(comp_groups.values(), key=lambda lst: lst[0])
    comp_id_per_prot = np.full(n, -1, dtype=np.int32)
    comp_size_per_prot = np.full(n, -1, dtype=np.int32)
    doubletons: list[list[str]] = []

    for cid, members in enumerate(sorted_comps):
        for i in members:
            comp_id_per_prot[i] = cid
            comp_size_per_prot[i] = len(members)
        if len(members) > 1:
            doubletons.append([str(proteins[i].uniprot_id) for i in members])

    expected_doubletons = [
        ["F1NCD6", "Q9DA75"],
        ["G2QNH0", "P18238"],
        ["P69801", "P69805"],
        ["Q9WYC3", "Q9WYC4"],
    ]
    if len(sorted_comps) != 103 or len(shared_pdbs) != 7 or sorted(doubletons) != expected_doubletons:
        raise AssertionError(
            f"Component mismatch: comps={len(sorted_comps)}, shared={len(shared_pdbs)}, doubletons={doubletons}"
        )

    return {
        "n_designated_pdbs": len(desig_pdbs),
        "n_extra_pdbs": len(extra_pdbs),
        "n_total_pdbs": len(desig_pdbs | extra_pdbs),
        "n_shared_pdbs": len(shared_pdbs),
        "shared_pdbs": shared_pdbs,
        "n_components": len(sorted_comps),
        "doubletons": doubletons,
        "component_members": sorted_comps,
        "component_id_per_prot": comp_id_per_prot,
        "component_size_per_prot": comp_size_per_prot,
        "pidx_to_pdbs": pidx_to_pdbs,
    }


def assign_unlabeled_component_5folds(
    comp_info: dict[str, Any],
    seed: int,
) -> np.ndarray:
    """Assign 103 components (4 doubletons + 99 singletons) to 5 unlabeled folds with sizes 21,21,21,22,22.

    Guarantees:
    - All 4 doubleton components land in 4 distinct folds.
    - Exact protein fold sizes are 21, 21, 21, 22, 22.
    - Strictly zero overlap of uniprot_id, component_id, or 4-char PDB across folds.
    """
    comp_members: list[list[int]] = comp_info["component_members"]
    pidx_to_pdbs: list[set[str]] = comp_info["pidx_to_pdbs"]
    n_prot = len(comp_info["component_id_per_prot"])

    doubleton_cids = [cid for cid, m in enumerate(comp_members) if len(m) == 2]
    singleton_cids = [cid for cid, m in enumerate(comp_members) if len(m) == 1]
    if len(doubleton_cids) != 4 or len(singleton_cids) != 99:
        raise AssertionError("Expected 4 doubletons and 99 singletons")

    rng = np.random.default_rng(int(seed))
    # Choose target fold sizes (two 22s, three 21s)
    target_sizes = np.array([21, 21, 21, 22, 22], dtype=np.int32)
    rng.shuffle(target_sizes)

    # Place 4 doubletons into 4 distinct folds
    fold_order = rng.permutation(5)
    d_perm = rng.permutation(doubleton_cids)
    fold_cids: list[list[int]] = [[] for _ in range(5)]
    fold_counts = np.zeros(5, dtype=np.int32)
    for k in range(4):
        f_id = int(fold_order[k])
        fold_cids[f_id].append(int(d_perm[k]))
        fold_counts[f_id] += 2

    # Fill remaining slots with shuffled singletons
    s_perm = rng.permutation(singleton_cids).tolist()
    cursor = 0
    for f_id in range(5):
        need = int(target_sizes[f_id] - fold_counts[f_id])
        fold_cids[f_id].extend(s_perm[cursor : cursor + need])
        fold_counts[f_id] += need
        cursor += need
    if cursor != len(s_perm):
        raise AssertionError("Did not consume all singletons")

    fold_per_prot = np.full(n_prot, -1, dtype=np.int32)
    for f_id in range(5):
        for cid in fold_cids[f_id]:
            for p_i in comp_members[cid]:
                fold_per_prot[p_i] = f_id

    if np.any(fold_per_prot < 0):
        raise AssertionError("Unassigned protein in component 5-fold split")
    if sorted(int(np.sum(fold_per_prot == f)) for f in range(5)) != [21, 21, 21, 22, 22]:
        raise AssertionError("Fold sizes mismatch")

    # Strict cross-fold disjointness assertions (protein, component, PDB)
    comp_id_per_prot = comp_info["component_id_per_prot"]
    for f1 in range(5):
        p1 = set(np.where(fold_per_prot == f1)[0].tolist())
        c1 = set(comp_id_per_prot[list(p1)].tolist())
        b1 = set().union(*(pidx_to_pdbs[i] for i in p1))
        for f2 in range(f1 + 1, 5):
            p2 = set(np.where(fold_per_prot == f2)[0].tolist())
            c2 = set(comp_id_per_prot[list(p2)].tolist())
            b2 = set().union(*(pidx_to_pdbs[i] for i in p2))
            if (p1 & p2) or (c1 & c2) or (b1 & b2):
                raise AssertionError(f"Cross-fold leakage between fold {f1} and {f2}")

    return fold_per_prot


def assert_split_isolation(
    train_pidx: np.ndarray,
    val_pidx: np.ndarray,
    comp_id_per_prot: np.ndarray,
    pidx_to_pdbs: list[set[str]] | None = None,
) -> None:
    """Runtime guard asserting zero overlap of protein, component, and reference PDB between train and val/test."""
    p_tr = set(np.asarray(train_pidx, dtype=np.int64).tolist())
    p_va = set(np.asarray(val_pidx, dtype=np.int64).tolist())
    if p_tr & p_va:
        raise AssertionError(f"Protein overlap detected: {sorted(p_tr & p_va)}")
    c_tr = set(comp_id_per_prot[list(p_tr)].tolist())
    c_va = set(comp_id_per_prot[list(p_va)].tolist())
    if c_tr & c_va:
        raise AssertionError(f"Component overlap detected: {sorted(c_tr & c_va)}")
    if pidx_to_pdbs is not None:
        b_tr = set().union(*(pidx_to_pdbs[i] for i in p_tr)) if p_tr else set()
        b_va = set().union(*(pidx_to_pdbs[i] for i in p_va)) if p_va else set()
        if b_tr & b_va:
            raise AssertionError(f"Shared reference PDB overlap detected: {sorted(b_tr & b_va)}")


def compute_rank_orders_and_far(
    plddt64: np.ndarray,
    d_mat64: np.ndarray,
    tie_priority: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute r1..r5 order (by descending pLDDT then tie_priority) and far candidate (by max D(r1, j)).

    Works identically for d_clip64 and d_raw64.
    Also records exact max distance M, argmax tie-set mask, and tie count.
    """
    n_g = plddt64.shape[0]
    rank_order = np.empty((n_g, 5), dtype=np.int8)
    far_idx = np.empty(n_g, dtype=np.int8)
    max_d = np.empty(n_g, dtype=np.float64)
    tie_count = np.empty(n_g, dtype=np.int8)
    tie_mask = np.zeros((n_g, 5), dtype=bool)
    plddt_r1_tie = np.zeros(n_g, dtype=bool)

    for g in range(n_g):
        p = plddt64[g]
        t = tie_priority[g]
        # lexsort sorts ascending by last key, then first key -> reverse for descending (p, t)
        ord_desc = np.lexsort((t, p))[::-1]
        rank_order[g] = ord_desc
        r1 = int(ord_desc[0])
        if np.sum(p == p[r1]) > 1:
            plddt_r1_tie[g] = True

        others = [j for j in range(5) if j != r1]
        dists = np.array([d_mat64[g, r1, j] for j in others], dtype=np.float64)
        m_val = float(np.max(dists))
        max_d[g] = m_val
        is_tied = dists == m_val
        tie_count[g] = int(np.sum(is_tied))
        for pos, j in enumerate(others):
            if is_tied[pos]:
                tie_mask[g, j] = True

        t_oth = np.array([t[j] for j in others], dtype=np.uint64)
        best_pos = int(np.lexsort((t_oth, dists))[-1])
        far_idx[g] = int(others[best_pos])

    return {
        "rank_order": rank_order,
        "far_idx": far_idx,
        "max_d": max_d,
        "tie_count": tie_count,
        "tie_mask": tie_mask,
        "plddt_r1_tie": plddt_r1_tie,
    }


def evaluate_states_vectorized(
    tm1: np.ndarray,
    tm2: np.ndarray,
    ref_tm_pair64: np.ndarray,
    protein_idx: np.ndarray,
    tm_min: float = 0.8,
    delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-candidate state labels in {0, 1, 2} and group dual-state coverage G in {0, 1}."""
    tau_per_prot = np.maximum(float(tm_min), np.maximum(ref_tm_pair64[:, 0], ref_tm_pair64[:, 1]))
    tau_g = tau_per_prot[protein_idx][:, None]  # [N_G, 1]
    d = float(delta)
    m1 = (tm1 > tau_g) & ((tm1 - tm2) > d)
    m2 = (tm2 > tau_g) & ((tm2 - tm1) > d)
    # Sanity check mutual exclusivity
    if np.any(m1 & m2):
        raise AssertionError("Candidate matched both states simultaneously!")
    state = np.zeros_like(tm1, dtype=np.int8)
    state[m1] = 1
    state[m2] = 2
    g_label = (np.any(m1, axis=1) & np.any(m2, axis=1)).astype(np.uint8)
    return state, g_label


def evaluate_pair_y(state: np.ndarray, idx1: np.ndarray, idx2: np.ndarray) -> np.ndarray:
    """Evaluate Y_s in {0, 1} for pair (idx1[g], idx2[g])."""
    rows = np.arange(state.shape[0])
    s1 = state[rows, idx1]
    s2 = state[rows, idx2]
    y = (((s1 == 1) & (s2 == 2)) | ((s1 == 2) & (s2 == 1))).astype(np.uint8)
    return y


def evaluate_uniform_tie_y(state: np.ndarray, r1_idx: np.ndarray, tie_mask: np.ndarray) -> np.ndarray:
    """Exact uniform expectation of Y over the argmax tie set of candidate 2 given r1."""
    rows = np.arange(state.shape[0])
    s1 = state[rows, r1_idx][:, None]  # [N_G, 1]
    hit_mat = ((s1 == 1) & (state == 2)) | ((s1 == 2) & (state == 1))
    tie_hits = np.sum(hit_mat & tie_mask, axis=1, dtype=np.float64)
    tie_cnt = np.sum(tie_mask, axis=1, dtype=np.float64)
    return tie_hits / tie_cnt
