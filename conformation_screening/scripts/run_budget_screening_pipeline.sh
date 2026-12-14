#!/usr/bin/env bash
# Reproducible master pipeline for the second-round budget screening numerical study.
# Designed to be run directly from the project root:
#   bash conformation_screening/scripts/run_budget_screening_pipeline.sh
#
# Cache reuse vs fresh training:
# - Reuses validated Round-1 caches in conformation_screening/results/cache/
#   (mode_*_float64.npz, features_*_float32.npz, schedule_*_int32.npz,
#    oof_scores_*_float64.npz, frozen_source_models.pkl, extra_refs_float64.npz,
#    p71447_pymol_raw.json).
# - Freshly trains all 4-level nested LR models (L0..L3 for Y5 & Yf across 4 modes,
#   including direct L3-L1 contrasts and DeepSets 7N=749 unused-3-pair masking audit),
#   re-trains core LR under alt-fold 2027, delta=0.02/0.05, and homology-isolated
#   component folds (Task 12, using polymer-type & UniProt-aware auth/label RCSB chain
#   resolution), and runs all B=10,000 paired bootstraps (primary R_boot=1,000 [0,1000)
#   + R_boot=10,000 full verify + batch2 + B=2,000 ref), divergence & hit-risk trade-off
#   audits, Ability A/B permutations, unified cross-mode calibration, and Task 14 audits.
# - Does NOT touch or overwrite legacy AF3_project/ files, Round-1 brief/tables, or
#   manually authored Markdown briefs (一页决策摘要.md, 研究结果与决策简报.md).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="/opt/anaconda3/bin/python3"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${CS_ROOT}"

echo "[0/7] Running all unit tests (core + budget screening, 17 tests)..."
"${PY}" -m unittest discover -s tests -v

echo "[1/7] Section 1: Freeze analysis config, audit errata (B01-B06), verify cache integrity..."
"${PY}" -u scripts/audit_brief_errata.py

echo "[2/7] Section 3: Train 4-level nested geometry LR (Y5 & Yf), L3-L1 contrasts, DeepSets 7N masking & pair table..."
"${PY}" -u scripts/run_nested_geometry_ladder.py

echo "[3/7] Section 2: Multi-budget crossing curves (K=0..105,107 & global), divergence, hit-risk trade-off, B=10000 bootstrap & robustness..."
"${PY}" -u scripts/run_budget_crossing_analysis.py

echo "[4/7] Section 4: Ability A/B permutation (200x10000 at K=20 & K=50), AUROC, unified 4-model calibration..."
"${PY}" -u scripts/run_ability_and_calibration_audit.py

echo "[5/7] Section 5 (Task 12): Sequence homology isolation (30%/40% >=80% cov union PDB) & full re-evaluation..."
"${PY}" -u scripts/run_homology_isolation.py

echo "[6/7] Section 5 (Task 14): Structure zip same-group scan, real far/r5 win cases, P71447/SPCA1/DDX21 audit..."
"${PY}" -u scripts/run_structural_case_audit.py

echo "[7/7] Section 6: Final identity verification, unit tests, and auditable file index..."
"${PY}" -u scripts/verify_budget_screening_deliverables.py

echo "Second-round numerical study pipeline completed cleanly."
