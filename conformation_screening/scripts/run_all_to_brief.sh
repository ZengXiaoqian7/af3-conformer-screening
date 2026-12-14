#!/usr/bin/env bash
# Master reproducible command script for conformation_screening (Tasks 01-11, 14 numerical, 15 core checks).
# Preserves all read-only raw inputs and legacy AF3_project/ outputs untouched.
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

echo "[0/8] Running unit tests..."
"${PY}" -m unittest discover -s tests -v

echo "[1/8] Tasks 01-02: Protocol freeze, input manifest, and errata init..."
"${PY}" scripts/run_01_02_protocol_and_errata.py

echo "[2/8] Tasks 03-04: Four-mode unified unpacking, component isolation, and distance/tie audit..."
"${PY}" scripts/run_03_04_unpack_and_components.py

echo "[3/8] Tasks 05-08: Ranking ladder, external 334 corroboration, 1+2 loss decomposition, and r5 vs far..."
"${PY}" scripts/run_05_06_07_08_selection_analysis.py

echo "[4/8] Task 09 (fixed & tails): G=0 quality cost and high-divergence tail risk..."
"${PY}" scripts/run_09_quality_and_tails.py

echo "[5/8] Task 10 (+ Task 09 post-budget): 2x2 factorial, supervised models, shortcuts, and leakage audits..."
"${PY}" scripts/run_10_budget_models_and_audits.py

echo "[6/8] Task 11: Cross-mode joint generalization and calibration reliability..."
"${PY}" scripts/run_11_cross_mode_generalization.py

echo "[7/8] Task 14 (numerical): P71447 experimental/predicted PyMOL SASA & geometry + DDX21/SPCA1 extra states..."
"${PY}" scripts/run_14_structural_numerics.py

echo "[8/8] Task 15: Robustness checks, errata update, and test verification..."
"${PY}" scripts/run_15_robustness_and_repro.py
"${PY}" scripts/update_errata_and_audit.py

echo "All pipeline steps completed cleanly."
