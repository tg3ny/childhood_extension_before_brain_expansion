#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPOSITORY_DIR"

WORKERS="${WORKERS:-8}"
PYTHON="${PYTHON:-python3}"

"$PYTHON" analysis/verify_noncircular.py
"$PYTHON" analysis/learning_sequence_control.py --workers "$WORKERS"
"$PYTHON" analysis/routing_benefit_sweep.py --workers "$WORKERS"
"$PYTHON" analysis/routing_channel_factorial.py --workers "$WORKERS"
"$PYTHON" analysis/cost_benefit_map.py --engine compounding --workers "$WORKERS"
"$PYTHON" analysis/cost_benefit_map.py --engine saturating --workers "$WORKERS"
"$PYTHON" analysis/clamp_ordering.py --workers "$WORKERS"
"$PYTHON" analysis/robustness_controls.py --workers "$WORKERS"
"$PYTHON" analysis/decoupled_inheritance.py --workers "$WORKERS"
"$PYTHON" analysis/knowledge_coupling_sweep.py --workers "$WORKERS"
"$PYTHON" analysis/run_length_convergence.py --workers "$WORKERS"
"$PYTHON" analysis/summarize_results.py
"$PYTHON" figures/make_figures.py all
"$PYTHON" analysis/make_cost_benefit_figure.py

printf 'Reproduction complete. Outputs are in results/ and figures/.\n'
