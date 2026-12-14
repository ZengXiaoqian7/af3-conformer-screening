"""Task 12: Exact affine-gap BLOSUM62 sequence alignment (local Smith-Waterman & global Needleman-Wunsch),
bidirectional coverage clustering, union with shared-PDB components, and balanced component-isolated folds.

Alignment specification (pre-declared, fully deterministic):
- Substitution matrix: standard NCBI BLOSUM62 (20 standard AAs + B/Z/X/U/O/J/* fallback).
- Affine gap penalty: gap of length L >= 1 costs -(gap_open + (L - 1) * gap_extend),
  with default gap_open = 11, gap_extend = 1 (equivalent to open=-11, extend=-1 in BioPython/EMBOSS).
- Primary alignment mode: exact local Smith-Waterman (Gotoh affine gap).
  * n_ident: number of identical aligned residue pairs inside the optimal local alignment.
  * n_aligned_cols: total alignment columns (residue pairs + internal gaps inside the local alignment).
  * identity = n_ident / n_aligned_cols (standard BLAST/MMseqs2 alignment-length denominator).
  * bidirectional coverage: cov_a = n_res_a / len(seq_a), cov_b = n_res_b / len(seq_b);
    edge added iff identity >= id_threshold AND min(cov_a, cov_b) >= min_cov (default 0.80).
- Sensitivity checks:
  * 40% identity threshold (same >= 80% bidirectional coverage).
  * Global Needleman-Wunsch identity (matches / global_aligned_columns) reported alongside local SW.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from numba import njit

# Standard 20 amino acids + X fallback (index 20)
AA_ALPHABET = "ARNDCQEGHILKMFPSTWYVX"
AA_TO_IDX = {ch: i for i, ch in enumerate(AA_ALPHABET)}
# Non-standard AA remapping: U (selenocysteine)->C, O (pyrrolysine)->K, B->D, Z->E, J->L
AA_REMAP = {"U": "C", "O": "K", "B": "D", "Z": "E", "J": "L"}

# Standard NCBI BLOSUM62 matrix for ARNDCQEGHILKMFPSTWYVX (21x21)
_BLOSUM62_LIST = [
    # A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V   X
    [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0,  0],  # A
    [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3, -1],  # R
    [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3, -1],  # N
    [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3, -1],  # D
    [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -2],  # C
    [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2, -1],  # Q
    [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2, -1],  # E
    [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3, -1],  # G
    [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3, -1],  # H
    [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3, -1],  # I
    [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1, -1],  # L
    [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2, -1],  # K
    [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1, -1],  # M
    [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1, -1],  # F
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2, -2],  # P
    [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0],  # S
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0,  0],  # T
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3, -2],  # W
    [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1, -1],  # Y
    [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4, -1],  # V
    [ 0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2,  0,  0, -2, -1, -1, -1],  # X
]
BLOSUM62 = np.array(_BLOSUM62_LIST, dtype=np.int32)


def encode_sequence(seq: str) -> np.ndarray:
    """Encode uppercase amino acid string into int8 indices 0..20."""
    out = np.empty(len(seq), dtype=np.int8)
    for i, ch in enumerate(seq.strip().upper()):
        c = AA_REMAP.get(ch, ch)
        out[i] = AA_TO_IDX.get(c, 20)
    return out


@njit(cache=True)
def sw_affine_pair(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    sub_mat: np.ndarray,
    gap_open: int = 11,
    gap_extend: int = 1,
) -> tuple[int, int, int, int, int]:
    """Exact Gotoh affine-gap local Smith-Waterman alignment with traceback.

    Gap of length L >= 1 costs -(gap_open + (L - 1) * gap_extend).
    Returns: (best_score, n_ident, n_aligned_cols, n_res_a, n_res_b).
    """
    m = seq_a.shape[0]
    n = seq_b.shape[0]
    neg_inf = -1000000000

    # H: best local score ending at (i, j)
    # E: best score ending with gap in seq_a (moving left -> right along seq_b)
    # F: best score ending with gap in seq_b (moving top -> bottom along seq_a)
    H = np.zeros((m + 1, n + 1), dtype=np.int32)
    E = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)
    F = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)

    # Traceback state: 0=stop, 1=diag(from H), 2=left(from E), 3=up(from F)
    tb_H = np.zeros((m + 1, n + 1), dtype=np.int8)
    tb_E = np.zeros((m + 1, n + 1), dtype=np.int8)  # 0=open from H, 1=extend E
    tb_F = np.zeros((m + 1, n + 1), dtype=np.int8)  # 0=open from H, 1=extend F

    best_score = 0
    best_i = 0
    best_j = 0

    for i in range(1, m + 1):
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            bj = seq_b[j - 1]
            # E[i, j]: gap in a (consumes b[j-1])
            e_open = H[i, j - 1] - gap_open
            e_ext = E[i, j - 1] - gap_extend
            if e_ext >= e_open:
                E[i, j] = e_ext
                tb_E[i, j] = 1
            else:
                E[i, j] = e_open
                tb_E[i, j] = 0

            # F[i, j]: gap in b (consumes a[i-1])
            f_open = H[i - 1, j] - gap_open
            f_ext = F[i - 1, j] - gap_extend
            if f_ext >= f_open:
                F[i, j] = f_ext
                tb_F[i, j] = 1
            else:
                F[i, j] = f_open
                tb_F[i, j] = 0

            diag = H[i - 1, j - 1] + sub_mat[ai, bj]
            val = 0
            st = 0
            if diag > val:
                val = diag
                st = 1
            if E[i, j] > val:
                val = E[i, j]
                st = 2
            if F[i, j] > val:
                val = F[i, j]
                st = 3
            H[i, j] = val
            tb_H[i, j] = st

            if val > best_score:
                best_score = val
                best_i = i
                best_j = j

    if best_score <= 0:
        return 0, 0, 0, 0, 0

    # Traceback from (best_i, best_j)
    i = best_i
    j = best_j
    state = tb_H[i, j]
    n_ident = 0
    n_cols = 0
    n_res_a = 0
    n_res_b = 0

    while i > 0 and j > 0 and state != 0:
        if state == 1:
            if seq_a[i - 1] == seq_b[j - 1] and seq_a[i - 1] != 20:
                n_ident += 1
            n_cols += 1
            n_res_a += 1
            n_res_b += 1
            i -= 1
            j -= 1
            state = tb_H[i, j]
        elif state == 2:
            ext = tb_E[i, j]
            n_cols += 1
            n_res_b += 1
            j -= 1
            state = 2 if ext == 1 else tb_H[i, j]
        else:  # state == 3
            ext = tb_F[i, j]
            n_cols += 1
            n_res_a += 1
            i -= 1
            state = 3 if ext == 1 else tb_H[i, j]

    return best_score, n_ident, n_cols, n_res_a, n_res_b


@njit(cache=True)
def nw_affine_pair(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    sub_mat: np.ndarray,
    gap_open: int = 11,
    gap_extend: int = 1,
) -> tuple[int, int, int]:
    """Exact Gotoh affine-gap global Needleman-Wunsch alignment.

    Returns: (score, n_ident, n_aligned_cols).
    """
    m = seq_a.shape[0]
    n = seq_b.shape[0]
    neg_inf = -1000000000

    M = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)
    E = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)
    F = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)
    tb_M = np.zeros((m + 1, n + 1), dtype=np.int8)  # 1=M, 2=E, 3=F
    tb_E = np.zeros((m + 1, n + 1), dtype=np.int8)  # 0=from M, 1=from E
    tb_F = np.zeros((m + 1, n + 1), dtype=np.int8)  # 0=from M, 1=from F

    M[0, 0] = 0
    for j in range(1, n + 1):
        E[0, j] = -(gap_open + (j - 1) * gap_extend)
        tb_E[0, j] = 1 if j > 1 else 0
    for i in range(1, m + 1):
        F[i, 0] = -(gap_open + (i - 1) * gap_extend)
        tb_F[i, 0] = 1 if i > 1 else 0

    for i in range(1, m + 1):
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            bj = seq_b[j - 1]
            # E[i, j]: gap in a
            e_open = M[i, j - 1] - gap_open
            e_ext = E[i, j - 1] - gap_extend
            if e_ext >= e_open:
                E[i, j] = e_ext
                tb_E[i, j] = 1
            else:
                E[i, j] = e_open
                tb_E[i, j] = 0

            # F[i, j]: gap in b
            f_open = M[i - 1, j] - gap_open
            f_ext = F[i - 1, j] - gap_extend
            if f_ext >= f_open:
                F[i, j] = f_ext
                tb_F[i, j] = 1
            else:
                F[i, j] = f_open
                tb_F[i, j] = 0

            # M[i, j]: align a[i-1] with b[j-1]
            best_prev = M[i - 1, j - 1]
            st = 1
            if E[i - 1, j - 1] > best_prev:
                best_prev = E[i - 1, j - 1]
                st = 2
            if F[i - 1, j - 1] > best_prev:
                best_prev = F[i - 1, j - 1]
                st = 3
            M[i, j] = best_prev + sub_mat[ai, bj]
            tb_M[i, j] = st

    # Best terminal state
    best_sc = M[m, n]
    cur_st = 1
    if E[m, n] > best_sc:
        best_sc = E[m, n]
        cur_st = 2
    if F[m, n] > best_sc:
        best_sc = F[m, n]
        cur_st = 3

    i, j = m, n
    n_ident = 0
    n_cols = 0
    while i > 0 or j > 0:
        if cur_st == 1:
            if seq_a[i - 1] == seq_b[j - 1] and seq_a[i - 1] != 20:
                n_ident += 1
            n_cols += 1
            prev_st = tb_M[i, j]
            i -= 1
            j -= 1
            cur_st = prev_st
        elif cur_st == 2:
            ext = tb_E[i, j]
            n_cols += 1
            j -= 1
            cur_st = 2 if ext == 1 else 1
        else:
            ext = tb_F[i, j]
            n_cols += 1
            i -= 1
            cur_st = 3 if ext == 1 else 1

    return best_sc, n_ident, n_cols


def compute_all_pairs_homology(
    uniprot_ids: list[str],
    sequences: dict[str, str],
    gap_open: int = 11,
    gap_extend: int = 1,
    compute_nw_if_sw_id_ge: float = 0.20,
) -> list[dict[str, Any]]:
    """Compute exact affine-gap local SW (+ global NW for pairs with SW identity >= 20%) across all pairs."""
    valid_uids = [u for u in uniprot_ids if u in sequences and len(sequences[u]) > 0]
    enc = {u: encode_sequence(sequences[u]) for u in valid_uids}

    pairs: list[dict[str, Any]] = []
    n = len(valid_uids)
    for i in range(n):
        ua = valid_uids[i]
        sa = enc[ua]
        la = len(sa)
        for j in range(i + 1, n):
            ub = valid_uids[j]
            sb = enc[ub]
            lb = len(sb)
            sc, n_id, n_col, n_ra, n_rb = sw_affine_pair(sa, sb, BLOSUM62, gap_open, gap_extend)
            sw_id = (float(n_id) / float(n_col)) if n_col > 0 else 0.0
            cov_a = float(n_ra) / float(la)
            cov_b = float(n_rb) / float(lb)
            min_cov = min(cov_a, cov_b)

            nw_id = float("nan")
            if sw_id >= compute_nw_if_sw_id_ge and min_cov >= 0.50:
                _, nw_ident, nw_cols = nw_affine_pair(sa, sb, BLOSUM62, gap_open, gap_extend)
                nw_id = (float(nw_ident) / float(nw_cols)) if nw_cols > 0 else 0.0

            pairs.append(
                {
                    "uid_a": ua,
                    "uid_b": ub,
                    "len_a": la,
                    "len_b": lb,
                    "sw_score": int(sc),
                    "sw_n_ident": int(n_id),
                    "sw_n_cols": int(n_col),
                    "sw_identity": sw_id,
                    "cov_a": cov_a,
                    "cov_b": cov_b,
                    "min_cov": min_cov,
                    "nw_identity": nw_id,
                }
            )
    return pairs


def build_union_connected_components(
    n_proteins: int,
    base_pdb_comp_ids: np.ndarray,
    homology_edges: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build single-linkage connected components from union of shared-PDB components and homology edges."""
    parent = list(range(n_proteins))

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

    # Union proteins sharing a base PDB component
    by_pdb: dict[int, list[int]] = defaultdict(list)
    for pi in range(n_proteins):
        by_pdb[int(base_pdb_comp_ids[pi])].append(pi)
    for mems in by_pdb.values():
        for k in range(1, len(mems)):
            union(mems[0], mems[k])

    # Union homology edges
    for a, b in homology_edges:
        union(int(a), int(b))

    # Relabel deterministically 0..C-1 by smallest member index
    root_to_members: dict[int, list[int]] = defaultdict(list)
    for pi in range(n_proteins):
        root_to_members[find(pi)].append(pi)

    sorted_groups = sorted(root_to_members.values(), key=lambda m: m[0])
    comp_id = np.empty(n_proteins, dtype=np.int32)
    comp_size = np.empty(n_proteins, dtype=np.int32)
    for cid, mems in enumerate(sorted_groups):
        for p in mems:
            comp_id[p] = cid
            comp_size[p] = len(mems)
    return comp_id, comp_size


def build_balanced_unlabeled_component_folds(
    comp_id_per_prot: np.ndarray,
    n_folds: int = 5,
    seed: int = 2026,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Assign whole components to n_folds unlabeled outer folds balancing fold protein counts.

    - Strictly unlabeled (zero target information used).
    - Components are grouped by size descending; within each size tier, order is shuffled with `seed`,
      then assigned greedily to the currently smallest fold (ties broken by fold index).
    - Excluded proteins (where valid_mask is False) get fold_id = -1.
    """
    n_prot = len(comp_id_per_prot)
    mask = np.ones(n_prot, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)

    comp_to_prots: dict[int, list[int]] = defaultdict(list)
    for pi in range(n_prot):
        if mask[pi]:
            comp_to_prots[int(comp_id_per_prot[pi])].append(pi)

    by_size: dict[int, list[int]] = defaultdict(list)
    for cid, mems in sorted(comp_to_prots.items()):
        by_size[len(mems)].append(cid)

    rng = np.random.default_rng(int(seed))
    ordered_cids: list[int] = []
    for sz in sorted(by_size.keys(), reverse=True):
        cids_sz = list(by_size[sz])
        rng.shuffle(cids_sz)
        ordered_cids.extend(cids_sz)

    fold_counts = [0] * n_folds
    fold_ids = np.full(n_prot, -1, dtype=np.int32)
    for cid in ordered_cids:
        # Pick smallest fold (deterministic tie-break by lowest fold index)
        best_f = min(range(n_folds), key=lambda f: (fold_counts[f], f))
        mems = comp_to_prots[cid]
        for p in mems:
            fold_ids[p] = best_f
        fold_counts[best_f] += len(mems)

    # Assert zero component split across folds
    seen_c_to_f: dict[int, int] = {}
    for pi in range(n_prot):
        if not mask[pi]:
            continue
        cid = int(comp_id_per_prot[pi])
        fi = int(fold_ids[pi])
        if cid in seen_c_to_f and seen_c_to_f[cid] != fi:
            raise AssertionError(f"Component {cid} split across folds {seen_c_to_f[cid]} and {fi}")
        seen_c_to_f[cid] = fi

    return fold_ids
