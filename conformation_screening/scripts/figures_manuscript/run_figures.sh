#!/usr/bin/env bash
# One-click local reproduction of the 6-figure manuscript suite (+ Fig S1) into
# conformation_screening/results/budget_screening/figures_manuscript/
# (leaves earlier conformation_screening/results/budget_screening/figures/ untouched).
#
# Run from project root:
#   bash conformation_screening/scripts/figures_manuscript/run_figures.sh
#
# Environment dependencies (override via PYTHON / PYMOL_BIN / TYPST_BIN if needed):
#   - Conda env `af3-figures` (conformation_screening/configs/environment-figures.yml)
#   - PyMOL (`pymol` in PATH or macOS default `/Applications/PyMOL.app/Contents/MacOS/PyMOL`)
#   - Typst (`typst` in PATH or Homebrew default `/opt/homebrew/bin/typst`) for Fig 2 SVG -> PDF/PNG
#   - Python 3 with Pillow (`python3` in PATH)
#   - Read-only inputs: frozen tables in conformation_screening/results/tables/ and
#     conformation_screening/results/budget_screening/ (zero frozen tables/caches modified)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FIG_DIR="${CS_ROOT}/results/budget_screening/figures_manuscript"
PY="${PYTHON:-$(command -v python3)}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${CS_ROOT}"

if [[ -f "${FIG_DIR}/frozen_inputs_and_figures_sha256.json" ]]; then
  echo "[0/8] Verifying frozen numerical inputs against SHA-256 manifest..."
  "${PY}" "${SCRIPT_DIR}/generate_manifest_sha256.py" --verify-inputs --allow-missing-local
fi

echo "[1/8] Rendering native PyMOL 3D transparent overlays (P71447 crystal vs. selected AF3)..."
"${PY}" "${SCRIPT_DIR}/render_pymol_structures.py"

echo "[2/8] Generating Fig 1 (Motivation, P71447 hinge, P24182 ensemble & conditional retention ladder)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig01_motivation_and_ranking_ladder.R"

echo "[3/8] Generating Fig S1 (P71447 complete active-site quantitative geometry supplement)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/figS1_p71447_active_site_geometry.R"

echo "[4/8] Building Fig 2 (Selection-vs-ranking formulation & within-fold component-isolated protocol SVG)..."
"${PY}" "${SCRIPT_DIR}/build_fig02_protocol_svg.py"

echo "[5/8] Generating Fig 3 (Centerpiece: 2x2 controlled experiment & budget shifts relative performance)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig03_budget_shifts_strategy_performance.R"

echo "[6/8] Generating Fig 4 (Controlled D5 feature ablation & 17-workflow theoretical pair comparison)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig04_single_pair_information_efficiency.R"

echo "[7/8] Generating Fig 5 (Unified-direction supervised advantage decay & K=80 risk filtering)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig05_supervised_decay_and_risk_filtering.R"

echo "[8/8] Generating Fig 6 (Case threshold sensitivity & 30% homology-isolated robustness)..."
conda run --no-capture-output -n af3-figures Rscript "${SCRIPT_DIR}/fig06_robustness_and_boundary_audits.R"

echo ""
echo "=== Deliverable verification (${FIG_DIR}) ==="
for stem in \
  fig01_motivation_and_ranking_ladder \
  fig02_protocol_and_formulation \
  fig03_budget_shifts_strategy_performance \
  fig04_single_pair_information_efficiency \
  fig05_supervised_decay_and_risk_filtering \
  fig06_robustness_and_boundary_audits \
  figS1_p71447_active_site_geometry; do
  for ext in pdf svg png; do
    f="${FIG_DIR}/${stem}.${ext}"
    if [[ ! -s "${f}" ]]; then
      echo "ERROR: missing or empty deliverable: ${f}" >&2
      exit 1
    fi
  done
  ls -lh "${FIG_DIR}/${stem}.pdf" "${FIG_DIR}/${stem}.svg" "${FIG_DIR}/${stem}.png"
done

echo "All 6 main figures + Fig S1 (21 files: PDF + SVG + 450 DPI PNG) built cleanly."
