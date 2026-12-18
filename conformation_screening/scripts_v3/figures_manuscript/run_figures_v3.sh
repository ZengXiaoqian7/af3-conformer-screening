#!/usr/bin/env bash
# Reproduce the v3 refactored 6-figure manuscript suite into
# conformation_screening/results/refactored_v3/figures_manuscript/
# (uses conda env `af3-figures`: ggplot2 + patchwork + ggsci::pal_npg("nrc") + ragg/svglite 450 DPI).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FIG_DIR="${CS_ROOT}/results/refactored_v3/figures_manuscript"
PY="${PYTHON:-$(command -v python3)}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${CS_ROOT}"

echo "[1/7] Generating Fig 1 (P71447 hinge, contrasting ensembles, active-site geometry)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig01_motivation_and_cases.R"

echo "[2/7] Generating Fig 2 (Sampling vs ranking decoupling, multi-metric ladder & external AFsample3)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig02_sampling_vs_ranking_decoupling.R"

echo "[3/7] Generating Fig 3 (Rank-wise shift, state-confidence bias regimes & 4-way deposition cutoff)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig03_divergence_mechanisms_and_heterogeneity.R"

echo "[4/7] Generating Fig 4 (False-diversity tail, nonlinear gating trajectory & D=0 zero-trap)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig04_diversity_traps_and_nonlinear_gating.R"

echo "[5/7] Generating Fig 5 (Within-protein AUROC inversion, permutation decomposition, leakage & retraining)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig05_ml_boundary_diagnostics.R"

echo "[6/7] Generating Fig 6 (Exact SW 4-regime homology, delta sensitivity, SPCA1/DDX21 & distance redundancy)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig06_robustness_and_evaluation_boundaries.R"

echo "[7/7] Writing and verifying SHA-256 manifest..."
"${PY}" "${SCRIPT_DIR}/generate_manifest_sha256_v3.py" --write
"${PY}" "${SCRIPT_DIR}/generate_manifest_sha256_v3.py" --verify

echo ""
echo "=== Deliverable verification (${FIG_DIR}) ==="
for stem in \
  fig01_motivation_and_cases \
  fig02_sampling_vs_ranking_decoupling \
  fig03_divergence_mechanisms_and_heterogeneity \
  fig04_diversity_traps_and_nonlinear_gating \
  fig05_ml_boundary_diagnostics \
  fig06_robustness_and_evaluation_boundaries; do
  for ext in pdf svg png; do
    f="${FIG_DIR}/${stem}.${ext}"
    if [[ ! -s "${f}" ]]; then
      echo "ERROR: missing or empty deliverable: ${f}" >&2
      exit 1
    fi
  done
  ls -lh "${FIG_DIR}/${stem}.pdf" "${FIG_DIR}/${stem}.svg" "${FIG_DIR}/${stem}.png"
done

echo "All 6 v3 manuscript figures (18 files: PDF + SVG + 450 DPI PNG) built and verified cleanly."
