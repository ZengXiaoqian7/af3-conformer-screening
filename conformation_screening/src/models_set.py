"""Task 10 & 11 small permutation-invariant Deep Sets (~3.4k params) with:
- Pre-saved fixed component-grouped early-stopping validation folds (NEVER coupled to init seed).
- Separated seeds for validation split, weight initialization, mini-batch order, and dropout.
- Exact protein-equal sample weights in weighted node standardization, training BCE, and val BCE.
- Refit on FULL outer training components at the selected best_epoch before outer test evaluation.
- Separate logging of opt_train, es_val, refit_train, and outer_test weighted Brier errors.
- Support for freezing and transferring refitted fold models to unseen target modes (Task 11).
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.components_and_distances import assert_split_isolation
from src.models_tabular import compute_prob_metrics, scale_weights_mean1

CONTINUOUS_NODE_COLS = (0, 1, 2, 5, 6)


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class RoleAwareInvariantReadout(nn.Module):
    """Strictly permutation-invariant readout over c1, c2, rest3-mean, and set-max."""

    def __init__(self, d_model: int = 24, dropout: float = 0.15) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(4 * d_model),
            nn.Linear(4 * d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, h: torch.Tensor, raw_node_x: torch.Tensor) -> torch.Tensor:
        w_c1 = raw_node_x[:, :, 3:4]
        w_c2 = raw_node_x[:, :, 4:5]
        w_rest = torch.clamp(1.0 - w_c1 - w_c2, min=0.0)

        h_c1 = torch.sum(h * w_c1, dim=1)
        h_c2 = torch.sum(h * w_c2, dim=1)
        h_rest_mean = torch.sum(h * w_rest, dim=1) / torch.clamp(torch.sum(w_rest, dim=1), min=1.0)
        h_max = torch.max(h, dim=1).values
        pooled = torch.cat([h_c1, h_c2, h_rest_mean, h_max], dim=-1)
        return self.head(pooled).squeeze(-1)


class DeepSetsVerifier(nn.Module):
    """Role-marked Deep Sets verifier (3,385 trainable params at node_dim=7, d_model=24)."""

    def __init__(self, node_dim: int = 7, d_model: int = 24, dropout: float = 0.15) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(node_dim, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.readout = RoleAwareInvariantReadout(d_model=d_model, dropout=dropout)

    def forward(self, node_x: torch.Tensor, raw_roles: torch.Tensor | None = None) -> torch.Tensor:
        roles_src = node_x if raw_roles is None else raw_roles
        h = self.phi(node_x)
        return self.readout(h, roles_src)


def build_fixed_inner_component_val_splits(
    fold_ids_per_prot: np.ndarray,
    comp_id_per_prot: np.ndarray,
    val_split_seed: int = 7777,
    val_frac: float = 0.2,
) -> dict[int, list[int]]:
    """Pre-generate fixed inner validation component IDs for each outer fold (0..4),
    strictly unlabeled and completely decoupled from init/batch/dropout seeds.
    """
    folds = np.asarray(fold_ids_per_prot, dtype=np.int32)
    cids = np.asarray(comp_id_per_prot, dtype=np.int32)
    val_comps_by_fold: dict[int, list[int]] = {}

    for f_id in range(5):
        tr_prots = np.where(folds != f_id)[0]
        tr_comps = sorted(set(cids[tr_prots].tolist()))
        rng = np.random.default_rng([int(val_split_seed), int(f_id)])
        perm = rng.permutation(tr_comps)
        n_val = max(1, int(round(val_frac * len(tr_comps))))
        val_comps_by_fold[f_id] = sorted(int(x) for x in perm[:n_val])
    return val_comps_by_fold


def _fit_weighted_node_scaler(node_x: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    w_f = np.asarray(w, dtype=np.float64)
    w_sum = float(np.sum(w_f))
    n_mean = np.zeros(node_x.shape[-1], dtype=np.float32)
    n_std = np.ones(node_x.shape[-1], dtype=np.float32)
    for c in CONTINUOUS_NODE_COLS:
        vals = node_x[:, :, c].astype(np.float64)  # [N, 5]
        row_mean = np.mean(vals, axis=1)
        mu = float(np.sum(w_f * row_mean) / w_sum)
        row_sq = np.mean((vals - mu) ** 2, axis=1)
        var = float(np.sum(w_f * row_sq) / w_sum)
        n_mean[c] = np.float32(mu)
        n_std[c] = np.float32(max(float(np.sqrt(max(var, 0.0))), 1e-6))
    return {"n_mean": n_mean, "n_std": n_std}


def _apply_node_scaler(node_x: np.ndarray, scaler: dict[str, np.ndarray]) -> np.ndarray:
    nx = ((node_x - scaler["n_mean"]) / scaler["n_std"]).astype(np.float32)
    nx[:, :, 3] = node_x[:, :, 3]
    nx[:, :, 4] = node_x[:, :, 4]
    return nx


def _weighted_bce_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    per_row = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return torch.sum(per_row * weights) / torch.clamp(torch.sum(weights), min=1e-12)


def train_refit_deepsets_one_fold(
    node_train_all: np.ndarray,
    y_train_all: np.ndarray,
    w_train_all: np.ndarray,
    pidx_train_all: np.ndarray,
    comp_train_all: np.ndarray,
    val_comp_ids: list[int],
    node_test: np.ndarray,
    pidx_test: np.ndarray,
    comp_id_per_prot: np.ndarray,
    pidx_to_pdbs: list[set[str]] | None,
    outer_fold_id: int,
    init_seed: int = 101,
    batch_seed: int = 8888,
    dropout_seed: int = 9999,
    num_threads: int = 4,
    max_epochs: int = 32,
    patience: int = 6,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
) -> dict[str, Any]:
    """Train Deep Sets with fixed component val fold for epoch selection, then refit on FULL
    outer training components for best_epoch before evaluating outer test components.
    """
    torch.set_num_threads(int(num_threads))
    assert_split_isolation(np.unique(pidx_train_all), np.unique(pidx_test), comp_id_per_prot, pidx_to_pdbs)

    y_all = np.asarray(y_train_all, dtype=np.float32)
    w_all_raw = np.asarray(w_train_all, dtype=np.float64)

    if len(np.unique(y_all)) < 2:
        const_p = float(np.average(y_all, weights=w_all_raw))
        return {
            "test_prob": np.full(node_test.shape[0], const_p, dtype=np.float64),
            "refit_train_prob": np.full(node_train_all.shape[0], const_p, dtype=np.float64),
            "best_epoch": 0,
            "opt_train_brier": float("nan"),
            "es_val_brier": float("nan"),
            "refit_train_brier": float("nan"),
            "n_params": count_trainable_parameters(DeepSetsVerifier()),
            "model_state": None,
            "scaler_refit": None,
            "const_p": const_p,
            "single_class_fallback": True,
        }

    # Partition outer training components into opt_train and es_val using fixed val_comp_ids
    val_set = set(int(x) for x in val_comp_ids)
    is_val = np.isin(comp_train_all, list(val_set))
    opt_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]

    assert_split_isolation(
        np.unique(pidx_train_all[opt_idx]),
        np.unique(pidx_train_all[val_idx]),
        comp_id_per_prot,
        pidx_to_pdbs,
    )

    w_opt = scale_weights_mean1(w_all_raw[opt_idx]).astype(np.float32)
    w_val = scale_weights_mean1(w_all_raw[val_idx]).astype(np.float32)
    w_full = scale_weights_mean1(w_all_raw).astype(np.float32)

    # 1. Initialize weights strictly from init_seed (independent of val split, batch order, dropout)
    torch.manual_seed(int(init_seed))
    model_es = DeepSetsVerifier(node_dim=7, d_model=24, dropout=0.15)
    n_params = count_trainable_parameters(model_es)
    init_state = copy.deepcopy(model_es.state_dict())

    # 2. Phase A: Early-stopping epoch selection on fixed component split
    scaler_opt = _fit_weighted_node_scaler(node_train_all[opt_idx], w_opt)
    nx_opt = _apply_node_scaler(node_train_all[opt_idx], scaler_opt)
    nx_val = _apply_node_scaler(node_train_all[val_idx], scaler_opt)

    t_nx_opt = torch.from_numpy(nx_opt)
    t_y_opt = torch.from_numpy(y_all[opt_idx])
    t_w_opt = torch.from_numpy(w_opt)

    t_nx_val = torch.from_numpy(nx_val)
    t_y_val = torch.from_numpy(y_all[val_idx])
    t_w_val = torch.from_numpy(w_val)

    # Separate dropout seed & batch-order seed!
    torch.manual_seed(int(dropout_seed) + int(outer_fold_id) * 17)
    batch_gen = torch.Generator()
    batch_gen.manual_seed(int(batch_seed) + int(outer_fold_id) * 31)

    opt_optim = torch.optim.AdamW(model_es.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_loss = float("inf")
    best_epoch = 1
    best_es_state = copy.deepcopy(model_es.state_dict())
    wait = 0
    n_opt = t_nx_opt.shape[0]

    for epoch in range(1, max_epochs + 1):
        model_es.train()
        perm = torch.randperm(n_opt, generator=batch_gen)
        for start in range(0, n_opt, batch_size):
            b = perm[start : start + batch_size]
            opt_optim.zero_grad()
            logits = model_es(t_nx_opt[b])
            loss = _weighted_bce_loss(logits, t_y_opt[b], t_w_opt[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_es.parameters(), 2.0)
            opt_optim.step()

        model_es.eval()
        with torch.no_grad():
            va_logits = model_es(t_nx_val)
            va_loss = float(_weighted_bce_loss(va_logits, t_y_val, t_w_val).item())
        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_epoch = epoch
            best_es_state = copy.deepcopy(model_es.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model_es.load_state_dict(best_es_state)
    model_es.eval()
    with torch.no_grad():
        opt_tr_prob = torch.sigmoid(model_es(t_nx_opt)).numpy().astype(np.float64)
        es_va_prob = torch.sigmoid(model_es(t_nx_val)).numpy().astype(np.float64)
    opt_train_brier = compute_prob_metrics(y_all[opt_idx], opt_tr_prob, w_all_raw[opt_idx])["brier"]
    es_val_brier = compute_prob_metrics(y_all[val_idx], es_va_prob, w_all_raw[val_idx])["brier"]

    # 3. Phase B: Refit on FULL outer training components from identical init_state for best_epoch epochs
    scaler_refit = _fit_weighted_node_scaler(node_train_all, w_full)
    nx_full = _apply_node_scaler(node_train_all, scaler_refit)
    nx_te = _apply_node_scaler(node_test, scaler_refit)

    t_nx_full = torch.from_numpy(nx_full)
    t_y_full = torch.from_numpy(y_all)
    t_w_full = torch.from_numpy(w_full)

    model_refit = DeepSetsVerifier(node_dim=7, d_model=24, dropout=0.15)
    model_refit.load_state_dict(copy.deepcopy(init_state))

    torch.manual_seed(int(dropout_seed) + 1000 + int(outer_fold_id) * 17)
    refit_gen = torch.Generator()
    refit_gen.manual_seed(int(batch_seed) + 1000 + int(outer_fold_id) * 31)

    refit_optim = torch.optim.AdamW(model_refit.parameters(), lr=lr, weight_decay=weight_decay)
    n_full = t_nx_full.shape[0]
    for _ in range(best_epoch):
        model_refit.train()
        perm = torch.randperm(n_full, generator=refit_gen)
        for start in range(0, n_full, batch_size):
            b = perm[start : start + batch_size]
            refit_optim.zero_grad()
            logits = model_refit(t_nx_full[b])
            loss = _weighted_bce_loss(logits, t_y_full[b], t_w_full[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_refit.parameters(), 2.0)
            refit_optim.step()

    model_refit.eval()
    with torch.no_grad():
        refit_tr_prob = torch.sigmoid(model_refit(t_nx_full)).numpy().astype(np.float64)
        te_prob = torch.sigmoid(model_refit(torch.from_numpy(nx_te))).numpy().astype(np.float64)

    refit_train_brier = compute_prob_metrics(y_all, refit_tr_prob, w_all_raw)["brier"]

    return {
        "test_prob": te_prob,
        "refit_train_prob": refit_tr_prob,
        "best_epoch": best_epoch,
        "opt_train_brier": round(opt_train_brier, 6),
        "es_val_brier": round(es_val_brier, 6),
        "refit_train_brier": round(refit_train_brier, 6),
        "n_params": n_params,
        "model_state": copy.deepcopy(model_refit.state_dict()),
        "scaler_refit": scaler_refit,
        "const_p": None,
        "single_class_fallback": False,
    }


def predict_frozen_deepsets(bundle: dict[str, Any], node_x_new: np.ndarray, num_threads: int = 4) -> np.ndarray:
    """Apply frozen refitted Deep Sets fold model to unseen target mode data."""
    if bundle["single_class_fallback"]:
        return np.full(node_x_new.shape[0], float(bundle["const_p"]), dtype=np.float64)
    torch.set_num_threads(int(num_threads))
    nx = _apply_node_scaler(node_x_new, bundle["scaler_refit"])
    model = DeepSetsVerifier(node_dim=7, d_model=24, dropout=0.15)
    model.load_state_dict(bundle["model_state"])
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(nx))).numpy().astype(np.float64)
