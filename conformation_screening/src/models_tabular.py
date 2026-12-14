"""Task 10 & 11 tabular models with strict component-level isolation and protein-equal weights.

Key guarantees:
- All preprocessing (StandardScaler), inner-CV hyperparameter tuning, and Platt calibration are
  fit strictly inside outer training components using component-grouped GroupKFold.
- Explicit runtime isolation assertions (protein, component, and 4-char PDB disjointness) on
  every outer and inner split (unless intentionally disabled for Task 10's relaxation audit).
- Protein-equal sample weights scaled to mean 1 inside every training subset; Kish N_eff logged.
- HistGradientBoostingClassifier ALWAYS explicitly sets early_stopping=False.
- Average precision is strictly labeled 'ap' (average_precision_score), never 'pr_auc'.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.components_and_distances import assert_split_isolation


def _safe_logit(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _weighted_log_loss(y_true: np.ndarray, prob: np.ndarray, w: np.ndarray) -> float:
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return float(log_loss(y_true, p, labels=[0, 1], sample_weight=w))


def scale_weights_mean1(w: np.ndarray) -> np.ndarray:
    w_f = np.asarray(w, dtype=np.float64)
    mean_w = float(np.mean(w_f))
    if mean_w <= 0.0:
        raise ValueError("Sample weights must have positive mean")
    return w_f / mean_w


def kish_effective_n(w: np.ndarray) -> float:
    w_f = np.asarray(w, dtype=np.float64)
    s1 = float(np.sum(w_f))
    s2 = float(np.sum(w_f * w_f))
    return (s1 * s1 / s2) if s2 > 0 else 0.0


def compute_prob_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Brier, log_loss, AUROC, AP (average_precision_score), mean_pred, pos_rate, cal_bias."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    p = np.clip(np.asarray(prob, dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()

    brier = float(brier_score_loss(y, p, sample_weight=w))
    ll = float(log_loss(y, p, labels=[0, 1], sample_weight=w))
    has_both = len(np.unique(y)) == 2
    auroc = float(roc_auc_score(y, p, sample_weight=w)) if has_both else float("nan")
    ap = float(average_precision_score(y, p, sample_weight=w)) if has_both else float("nan")
    mean_p = float(np.average(p, weights=w)) if w is not None else float(np.mean(p))
    pos_r = float(np.average(y, weights=w)) if w is not None else float(np.mean(y))
    return {
        "brier": brier,
        "log_loss": ll,
        "auroc": auroc,
        "ap": ap,
        "mean_pred": mean_p,
        "pos_rate": pos_r,
        "cal_bias": mean_p - pos_r,
    }


def compute_within_protein_auroc(
    scores_flat: np.ndarray,
    y_flat: np.ndarray,
    protein_offsets: np.ndarray,
    comp_id_per_prot: np.ndarray,
    min_pos: int = 1,
    min_neg: int = 1,
    n_boot: int = 2000,
    boot_seed: int = 27182,
) -> dict[str, Any]:
    """Task 10 Ability B: per-protein AUROC macro-average over proteins with >=min_pos pos & >=min_neg neg,
    with component-level bootstrap 95% CI.
    """
    offs = np.asarray(protein_offsets, dtype=np.int32)
    n_prot = len(offs) - 1
    eligible_prots: list[int] = []
    aucs: list[float] = []
    pos_cnts: list[int] = []
    neg_cnts: list[int] = []
    single_pos_prots = 0

    for p in range(n_prot):
        sl = slice(int(offs[p]), int(offs[p + 1]))
        yp = y_flat[sl]
        sp = scores_flat[sl]
        npos = int(np.sum(yp == 1))
        nneg = int(np.sum(yp == 0))
        if npos == 1 and nneg >= 1:
            single_pos_prots += 1
        if npos >= min_pos and nneg >= min_neg:
            eligible_prots.append(p)
            aucs.append(float(roc_auc_score(yp, sp)))
            pos_cnts.append(npos)
            neg_cnts.append(nneg)

    if not aucs:
        return {
            "n_eligible_proteins": 0,
            "n_eligible_components": 0,
            "n_single_pos_proteins": single_pos_prots,
            "macro_auroc": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "pos_cnt_median": float("nan"),
            "neg_cnt_median": float("nan"),
        }

    # Group eligible proteins by component for component-level bootstrap
    by_comp: dict[int, list[float]] = {}
    for p, auc_v in zip(eligible_prots, aucs):
        by_comp.setdefault(int(comp_id_per_prot[p]), []).append(auc_v)
    comp_vals = [by_comp[cid] for cid in sorted(by_comp.keys())]
    n_c = len(comp_vals)
    rng = np.random.default_rng(int(boot_seed))
    b_means = np.empty(n_boot, dtype=np.float64)
    c_sums = np.array([sum(v) for v in comp_vals], dtype=np.float64)
    c_lens = np.array([len(v) for v in comp_vals], dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        b_means[b] = float(np.sum(c_sums[pick]) / np.sum(c_lens[pick]))

    return {
        "n_eligible_proteins": len(aucs),
        "n_eligible_components": n_c,
        "n_single_pos_proteins": single_pos_prots,
        "macro_auroc": float(np.mean(aucs)),
        "ci95_lo": float(np.quantile(b_means, 0.025)),
        "ci95_hi": float(np.quantile(b_means, 0.975)),
        "pos_cnt_median": float(np.median(pos_cnts)),
        "neg_cnt_median": float(np.median(neg_cnts)),
        "pos_cnt_min": int(min(pos_cnts)),
        "pos_cnt_max": int(max(pos_cnts)),
    }


def fit_predict_lr_component_cv(
    x_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    comp_groups_train: np.ndarray,
    pidx_train: np.ndarray,
    x_test: np.ndarray,
    pidx_test: np.ndarray,
    comp_id_per_prot: np.ndarray,
    pidx_to_pdbs: list[set[str]] | None = None,
    c_grid: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0),
    n_inner_splits: int = 4,
    random_state: int = 2026,
    enforce_isolation: bool = True,
) -> dict[str, Any]:
    """Fit weighted LogisticRegression with component-isolated inner GroupKFold + inner-OOF Platt calibration."""
    if enforce_isolation:
        assert_split_isolation(np.unique(pidx_train), np.unique(pidx_test), comp_id_per_prot, pidx_to_pdbs)

    y_tr = np.asarray(y_train, dtype=np.int64)
    w_raw = np.asarray(w_train, dtype=np.float64)
    w_sc = scale_weights_mean1(w_raw)

    if len(np.unique(y_tr)) < 2:
        const_p = float(np.average(y_tr, weights=w_sc))
        return {
            "test_prob_raw": np.full(x_test.shape[0], const_p, dtype=np.float64),
            "test_prob_cal": np.full(x_test.shape[0], const_p, dtype=np.float64),
            "train_prob_raw": np.full(x_train.shape[0], const_p, dtype=np.float64),
            "best_params": {"C": None, "single_class": True},
            "coef": np.zeros(x_train.shape[1], dtype=np.float64),
            "intercept": 0.0,
            "single_class_fallback": True,
            "scaler": None,
            "clf": None,
            "cal_clf": None,
            "const_p": const_p,
            "weight_sum_raw": float(np.sum(w_raw)),
            "weight_sum_scaled": float(np.sum(w_sc)),
            "kish_n_eff": kish_effective_n(w_raw),
        }

    n_comps = len(np.unique(comp_groups_train))
    gkf = GroupKFold(n_splits=min(n_inner_splits, n_comps))
    inner_splits = list(gkf.split(x_train, y_tr, comp_groups_train))

    if enforce_isolation:
        for in_tr, in_va in inner_splits:
            assert_split_isolation(np.unique(pidx_train[in_tr]), np.unique(pidx_train[in_va]), comp_id_per_prot, pidx_to_pdbs)

    best_c = c_grid[0]
    best_loss = float("inf")
    best_inner_oof = np.zeros(len(y_tr), dtype=np.float64)

    for c_val in c_grid:
        oof_p = np.zeros(len(y_tr), dtype=np.float64)
        for in_tr, in_va in inner_splits:
            w_in_tr = scale_weights_mean1(w_raw[in_tr])
            if len(np.unique(y_tr[in_tr])) < 2:
                oof_p[in_va] = float(np.average(y_tr[in_tr], weights=w_in_tr))
                continue
            sc = StandardScaler()
            x_in_tr = sc.fit_transform(x_train[in_tr], sample_weight=w_in_tr)
            x_in_va = sc.transform(x_train[in_va])
            clf = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs", random_state=random_state)
            clf.fit(x_in_tr, y_tr[in_tr], sample_weight=w_in_tr)
            oof_p[in_va] = clf.predict_proba(x_in_va)[:, 1]
        loss_val = _weighted_log_loss(y_tr, oof_p, w_sc)
        if loss_val < best_loss:
            best_loss = loss_val
            best_c = c_val
            best_inner_oof = oof_p

    sc_full = StandardScaler()
    x_tr_sc = sc_full.fit_transform(x_train, sample_weight=w_sc)
    x_te_sc = sc_full.transform(x_test)
    clf_full = LogisticRegression(C=float(best_c), max_iter=1000, solver="lbfgs", random_state=random_state)
    clf_full.fit(x_tr_sc, y_tr, sample_weight=w_sc)

    train_prob_raw = clf_full.predict_proba(x_tr_sc)[:, 1].astype(np.float64)
    test_prob_raw = clf_full.predict_proba(x_te_sc)[:, 1].astype(np.float64)

    # Component-isolated inner-OOF Platt calibration
    z_oof = _safe_logit(best_inner_oof).reshape(-1, 1)
    cal = LogisticRegression(C=1e4, max_iter=500, solver="lbfgs")
    cal.fit(z_oof, y_tr, sample_weight=w_sc)
    if float(cal.coef_[0, 0]) > 0.0:
        test_prob_cal = cal.predict_proba(_safe_logit(test_prob_raw).reshape(-1, 1))[:, 1].astype(np.float64)
        cal_used = cal
    else:
        test_prob_cal = test_prob_raw.copy()
        cal_used = None

    return {
        "test_prob_raw": test_prob_raw,
        "test_prob_cal": test_prob_cal,
        "train_prob_raw": train_prob_raw,
        "best_params": {"C": float(best_c), "inner_weighted_log_loss": round(best_loss, 6)},
        "coef": clf_full.coef_[0].astype(np.float64),
        "intercept": float(clf_full.intercept_[0]),
        "single_class_fallback": False,
        "scaler": sc_full,
        "clf": clf_full,
        "cal_clf": cal_used,
        "const_p": None,
        "weight_sum_raw": float(np.sum(w_raw)),
        "weight_sum_scaled": float(np.sum(w_sc)),
        "kish_n_eff": kish_effective_n(w_raw),
    }


def predict_frozen_lr(model_bundle: dict[str, Any], x_new: np.ndarray, calibrated: bool = False) -> np.ndarray:
    """Apply frozen LR (scaler + weights + optional Platt cal) to unseen target domain."""
    if model_bundle["single_class_fallback"]:
        return np.full(x_new.shape[0], float(model_bundle["const_p"]), dtype=np.float64)
    x_sc = model_bundle["scaler"].transform(x_new)
    raw = model_bundle["clf"].predict_proba(x_sc)[:, 1].astype(np.float64)
    if calibrated and model_bundle["cal_clf"] is not None:
        return model_bundle["cal_clf"].predict_proba(_safe_logit(raw).reshape(-1, 1))[:, 1].astype(np.float64)
    return raw


def fit_predict_hgbdt_component_cv(
    x_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    comp_groups_train: np.ndarray,
    pidx_train: np.ndarray,
    x_test: np.ndarray,
    pidx_test: np.ndarray,
    comp_id_per_prot: np.ndarray,
    pidx_to_pdbs: list[set[str]] | None = None,
    param_grid: tuple[dict[str, Any], ...] = (
        {"max_depth": 2, "max_leaf_nodes": 4, "max_iter": 50, "min_samples_leaf": 200, "l2_regularization": 10.0},
        {"max_depth": 2, "max_leaf_nodes": 4, "max_iter": 90, "min_samples_leaf": 200, "l2_regularization": 10.0},
        {"max_depth": 3, "max_leaf_nodes": 7, "max_iter": 60, "min_samples_leaf": 200, "l2_regularization": 5.0},
        {"max_depth": 3, "max_leaf_nodes": 7, "max_iter": 100, "min_samples_leaf": 200, "l2_regularization": 5.0},
    ),
    n_inner_splits: int = 4,
    random_state: int = 2026,
    enforce_isolation: bool = True,
) -> dict[str, Any]:
    """Fit weighted shallow HistGBDT with explicit early_stopping=False & component-isolated inner GroupKFold."""
    if enforce_isolation:
        assert_split_isolation(np.unique(pidx_train), np.unique(pidx_test), comp_id_per_prot, pidx_to_pdbs)

    y_tr = np.asarray(y_train, dtype=np.int64)
    w_raw = np.asarray(w_train, dtype=np.float64)
    w_sc = scale_weights_mean1(w_raw)

    if len(np.unique(y_tr)) < 2:
        const_p = float(np.average(y_tr, weights=w_sc))
        return {
            "test_prob_raw": np.full(x_test.shape[0], const_p, dtype=np.float64),
            "test_prob_cal": np.full(x_test.shape[0], const_p, dtype=np.float64),
            "train_prob_raw": np.full(x_train.shape[0], const_p, dtype=np.float64),
            "best_params": {"single_class": True},
            "single_class_fallback": True,
            "clf": None,
            "cal_clf": None,
            "const_p": const_p,
            "weight_sum_raw": float(np.sum(w_raw)),
            "weight_sum_scaled": float(np.sum(w_sc)),
            "kish_n_eff": kish_effective_n(w_raw),
        }

    n_comps = len(np.unique(comp_groups_train))
    gkf = GroupKFold(n_splits=min(n_inner_splits, n_comps))
    inner_splits = list(gkf.split(x_train, y_tr, comp_groups_train))
    if enforce_isolation:
        for in_tr, in_va in inner_splits:
            assert_split_isolation(np.unique(pidx_train[in_tr]), np.unique(pidx_train[in_va]), comp_id_per_prot, pidx_to_pdbs)

    best_cfg = param_grid[0]
    best_loss = float("inf")
    best_inner_oof = np.zeros(len(y_tr), dtype=np.float64)

    for cfg in param_grid:
        oof_p = np.zeros(len(y_tr), dtype=np.float64)
        for in_tr, in_va in inner_splits:
            w_in_tr = scale_weights_mean1(w_raw[in_tr])
            if len(np.unique(y_tr[in_tr])) < 2:
                oof_p[in_va] = float(np.average(y_tr[in_tr], weights=w_in_tr))
                continue
            clf = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=0.05,
                early_stopping=False,
                max_depth=int(cfg["max_depth"]),
                max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                max_iter=int(cfg["max_iter"]),
                min_samples_leaf=int(cfg["min_samples_leaf"]),
                l2_regularization=float(cfg["l2_regularization"]),
                random_state=random_state,
            )
            clf.fit(x_train[in_tr], y_tr[in_tr], sample_weight=w_in_tr)
            oof_p[in_va] = clf.predict_proba(x_train[in_va])[:, 1]
        loss_val = _weighted_log_loss(y_tr, oof_p, w_sc)
        if loss_val < best_loss:
            best_loss = loss_val
            best_cfg = cfg
            best_inner_oof = oof_p

    clf_full = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        early_stopping=False,
        max_depth=int(best_cfg["max_depth"]),
        max_leaf_nodes=int(best_cfg["max_leaf_nodes"]),
        max_iter=int(best_cfg["max_iter"]),
        min_samples_leaf=int(best_cfg["min_samples_leaf"]),
        l2_regularization=float(best_cfg["l2_regularization"]),
        random_state=random_state,
    )
    clf_full.fit(x_train, y_tr, sample_weight=w_sc)
    train_prob_raw = clf_full.predict_proba(x_train)[:, 1].astype(np.float64)
    test_prob_raw = clf_full.predict_proba(x_test)[:, 1].astype(np.float64)

    z_oof = _safe_logit(best_inner_oof).reshape(-1, 1)
    cal = LogisticRegression(C=1e4, max_iter=500, solver="lbfgs")
    cal.fit(z_oof, y_tr, sample_weight=w_sc)
    if float(cal.coef_[0, 0]) > 0.0:
        test_prob_cal = cal.predict_proba(_safe_logit(test_prob_raw).reshape(-1, 1))[:, 1].astype(np.float64)
        cal_used = cal
    else:
        test_prob_cal = test_prob_raw.copy()
        cal_used = None

    return {
        "test_prob_raw": test_prob_raw,
        "test_prob_cal": test_prob_cal,
        "train_prob_raw": train_prob_raw,
        "best_params": {**best_cfg, "early_stopping": False, "inner_weighted_log_loss": round(best_loss, 6)},
        "single_class_fallback": False,
        "clf": clf_full,
        "cal_clf": cal_used,
        "const_p": None,
        "weight_sum_raw": float(np.sum(w_raw)),
        "weight_sum_scaled": float(np.sum(w_sc)),
        "kish_n_eff": kish_effective_n(w_raw),
    }


def fit_predict_fixed_weighted_model(
    model_kind: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    x_test: np.ndarray,
    random_state: int = 2026,
) -> np.ndarray:
    """Fixed-hyperparameter weighted model used strictly for split-unit & local sensitivity contrasts
    (avoids confounding split unit with retuned hyperparameters).
    """
    y_tr = np.asarray(y_train, dtype=np.int64)
    w_sc = scale_weights_mean1(w_train)
    if len(np.unique(y_tr)) < 2:
        return np.full(x_test.shape[0], float(np.average(y_tr, weights=w_sc)), dtype=np.float64)

    if model_kind in ("LR_fixed_C05", "LR_fixed_C10"):
        c_val = 0.5 if model_kind == "LR_fixed_C05" else 1.0
        sc = StandardScaler()
        x_tr_sc = sc.fit_transform(x_train, sample_weight=w_sc)
        x_te_sc = sc.transform(x_test)
        clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs", random_state=random_state)
        clf.fit(x_tr_sc, y_tr, sample_weight=w_sc)
        return clf.predict_proba(x_te_sc)[:, 1].astype(np.float64)

    if model_kind == "HGBDT_shallow_fixed":
        clf = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.05,
            early_stopping=False,
            max_depth=2,
            max_leaf_nodes=5,
            max_iter=60,
            min_samples_leaf=200,
            l2_regularization=8.0,
            random_state=random_state,
        )
        clf.fit(x_train, y_tr, sample_weight=w_sc)
        return clf.predict_proba(x_test)[:, 1].astype(np.float64)

    if model_kind == "HGBDT_medium_fixed":
        clf = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.06,
            early_stopping=False,
            max_depth=6,
            max_leaf_nodes=31,
            max_iter=150,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )
        clf.fit(x_train, y_tr, sample_weight=w_sc)
        return clf.predict_proba(x_test)[:, 1].astype(np.float64)

    raise ValueError(f"Unknown fixed model_kind: {model_kind}")
