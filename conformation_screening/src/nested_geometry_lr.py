"""Section 3: 4-level nested structural-information LR ladder with strict TM-masking verification
and theoretical pairwise-alignment accounting.

Fixed base confidence features (15 dims, ordered strictly by average pLDDT rank r1..r5):
  X_conf = [pLDDT(r_k)/100, pTM(r_k), PAE(r_k)/30] for k=1..5.

Four strictly nested levels (fit identically for target Y_5 and target Y_f):
  - L0_conf_0dist:   X_conf (15 dims, 0 pairwise distances)
  - L1_conf_D5:      X_conf + [D(r1, r5)] (16 dims, 1 pairwise distance)
  - L2_conf_4anchor: X_conf + [D(r1, r2), D(r1, r3), D(r1, r4), D(r1, r5)] (19 dims, 4 anchor distances)
  - L3_conf_10all:   X_conf + all 10 unique pairwise distances in r1..r5 order (25 dims, 10 distances)

Strict masking invariant:
  Corrupting/zeroing unauthorized entries of the 5x5 pairwise TM distance matrix MUST leave the
  feature matrices (and hence OOF predictions) of L0, L1, and L2 bit-for-bit identical!
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.features import X_CONF_NAMES, X_GEOM_NAMES
from src.models_tabular import fit_predict_lr_component_cv

# Mapping of X_GEOM_NAMES indices:
# 0: D_r1_r2, 1: D_r1_r3, 2: D_r1_r4, 3: D_r1_r5,
# 4: D_r2_r3, 5: D_r2_r4, 6: D_r2_r5,
# 7: D_r3_r4, 8: D_r3_r5,
# 9: D_r4_r5
NESTED_LEVEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "level_id": "L0_conf_0dist",
        "label_zh": "0对距离（纯置信度15维）",
        "n_dist_pairs_for_ranking": 0,
        "geom_col_indices": (),
        "authorized_rank_pairs": (),
    },
    {
        "level_id": "L1_conf_D5",
        "label_zh": "1对距离（+D5）",
        "n_dist_pairs_for_ranking": 1,
        "geom_col_indices": (3,),
        "authorized_rank_pairs": ((0, 4),),
    },
    {
        "level_id": "L2_conf_4anchor",
        "label_zh": "4对锚点距离（+r1到其余4者）",
        "n_dist_pairs_for_ranking": 4,
        "geom_col_indices": (0, 1, 2, 3),
        "authorized_rank_pairs": ((0, 1), (0, 2), (0, 3), (0, 4)),
    },
    {
        "level_id": "L3_conf_10all",
        "label_zh": "全部10对距离",
        "n_dist_pairs_for_ranking": 10,
        "geom_col_indices": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        "authorized_rank_pairs": (
            (0, 1), (0, 2), (0, 3), (0, 4),
            (1, 2), (1, 3), (1, 4),
            (2, 3), (2, 4),
            (3, 4),
        ),
    },
)


def nested_level_feature_names(level_id: str) -> tuple[str, ...]:
    for spec in NESTED_LEVEL_SPECS:
        if spec["level_id"] == level_id:
            g_names = tuple(X_GEOM_NAMES[i] for i in spec["geom_col_indices"])
            return X_CONF_NAMES + g_names
    raise KeyError(f"Unknown nested level_id: {level_id}")


def build_nested_level_matrix(
    x_conf: np.ndarray,
    d_mat64: np.ndarray | None,
    rank_order: np.ndarray,
    level_id: str,
) -> np.ndarray:
    """Build feature matrix for one nested level directly from X_conf and ONLY authorized (r_i, r_j) entries."""
    spec = next(s for s in NESTED_LEVEL_SPECS if s["level_id"] == level_id)
    pairs = spec["authorized_rank_pairs"]
    if not pairs:
        # Strictly never touches d_mat64
        return np.asarray(x_conf, dtype=np.float32).copy()
    if d_mat64 is None:
        raise ValueError(f"Level {level_id} requires d_mat64")
    n_g = x_conf.shape[0]
    rows = np.arange(n_g)
    d_cols = []
    for i_rk, j_rk in pairs:
        ri = rank_order[:, i_rk]
        rj = rank_order[:, j_rk]
        d_cols.append(d_mat64[rows, ri, rj].astype(np.float32))
    return np.column_stack([np.asarray(x_conf, dtype=np.float32)] + d_cols).astype(np.float32)


def mask_unauthorized_distances(
    d_mat64: np.ndarray,
    rank_order: np.ndarray,
    level_id: str,
    fill_value: float = 999.0,
) -> np.ndarray:
    """Return a copy of d_mat64 where ALL unauthorized pairwise distances are overwritten with fill_value."""
    spec = next(s for s in NESTED_LEVEL_SPECS if s["level_id"] == level_id)
    n_g = d_mat64.shape[0]
    masked = np.full_like(d_mat64, fill_value, dtype=np.float64)
    # Keep diagonal 0
    for k in range(5):
        masked[:, k, k] = 0.0
    rows = np.arange(n_g)
    for i_rk, j_rk in spec["authorized_rank_pairs"]:
        ri = rank_order[:, i_rk]
        rj = rank_order[:, j_rk]
        masked[rows, ri, rj] = d_mat64[rows, ri, rj]
        masked[rows, rj, ri] = d_mat64[rows, rj, ri]
    return masked


def fit_nested_lr_5fold(
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    w: np.ndarray,
    p_idx: np.ndarray,
    fold_ids_per_prot: np.ndarray,
    comp_ids_per_prot: np.ndarray,
    pidx_to_pdbs: list[set[str]] | None,
    c_grid: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0),
    n_inner_splits: int = 4,
    seed: int = 2026,
    enforce_isolation: bool = True,
) -> dict[str, Any]:
    """Run component-isolated 5-fold CV for a nested LR level; returns OOF raw/cal probs & fold params."""
    oof_raw = np.zeros(len(y_mat), dtype=np.float64)
    oof_cal = np.zeros(len(y_mat), dtype=np.float64)
    fold_row = fold_ids_per_prot[p_idx]
    comp_row = comp_ids_per_prot[p_idx] if enforce_isolation else p_idx
    unique_folds = sorted(int(x) for x in np.unique(fold_ids_per_prot) if int(x) >= 0)

    fold_params: list[dict[str, Any]] = []
    coefs = []
    for fi in unique_folds:
        te = fold_row == fi
        tr = (fold_row >= 0) & (~te)
        res = fit_predict_lr_component_cv(
            x_mat[tr],
            y_mat[tr],
            w[tr],
            comp_row[tr],
            p_idx[tr],
            x_mat[te],
            p_idx[te],
            comp_ids_per_prot,
            pidx_to_pdbs,
            c_grid=c_grid,
            n_inner_splits=n_inner_splits,
            random_state=seed + fi,
            enforce_isolation=enforce_isolation,
        )
        oof_raw[te] = res["test_prob_raw"]
        oof_cal[te] = res["test_prob_cal"]
        fold_params.append(
            {
                "fold": fi,
                "best_C": res["best_params"].get("C"),
                "inner_log_loss": res["best_params"].get("inner_weighted_log_loss"),
                "kish_n_eff": round(float(res["kish_n_eff"]), 2),
                "weight_sum_raw": round(float(res["weight_sum_raw"]), 4),
            }
        )
        coefs.append(res["coef"])

    return {
        "oof_raw": oof_raw,
        "oof_cal": oof_cal,
        "fold_params": fold_params,
        "mean_coef": np.mean(np.stack(coefs, axis=0), axis=0) if coefs else np.zeros(x_mat.shape[1]),
    }


def theoretical_unique_pair_counts(
    ranking_pairs_per_protein: int,
    review_target: str,
    n_proteins: int,
    k_budget: int,
) -> dict[str, int | str]:
    """Compute theoretical unique unordered candidate-pair alignments needed under on-demand reuse.

    Assumes N proteins, 5 candidates/group, reuse of already-computed distances:
    - review_target == 'r5': selection needs 0 additional alignments (r5 is determined by pLDDT alone).
    - review_target == 'far': finding far for each selected protein needs all 4 anchor pairs (r1->r2..r5):
      * if ranking used 0 anchor pairs -> +4K
      * if ranking used 1 anchor pair (D_5 = D(r1,r5)) -> +3K (reuses D_5!)
      * if ranking used >=4 anchor pairs (Sf, L2, L3, LR_pair, LR_all5, DeepSets) -> +0 (already computed for all N!)
    """
    rank_total = int(ranking_pairs_per_protein) * int(n_proteins)
    if review_target == "r5":
        sel_extra = 0
        formula = f"{ranking_pairs_per_protein}N" if ranking_pairs_per_protein > 0 else "0"
    elif review_target == "far":
        if ranking_pairs_per_protein == 0:
            sel_extra = 4 * int(k_budget)
            formula = "4K"
        elif ranking_pairs_per_protein == 1:
            sel_extra = 3 * int(k_budget)
            formula = "N + 3K"
        elif ranking_pairs_per_protein >= 4:
            sel_extra = 0
            formula = f"{ranking_pairs_per_protein}N"
        else:
            raise ValueError(f"Unsupported ranking_pairs_per_protein={ranking_pairs_per_protein}")
    else:
        raise ValueError(f"Unknown review_target={review_target}")
    return {
        "ranking_stage_pairs": rank_total,
        "selection_stage_extra_pairs": sel_extra,
        "total_unique_pairs": rank_total + sel_extra,
        "formula": formula,
    }
