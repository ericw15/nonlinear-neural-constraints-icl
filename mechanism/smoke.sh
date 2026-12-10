#!/bin/bash
# Short end-to-end test of the mechanism scripts; writes to results/mechanism_test, not to the real output folder.
# Usage: bash mechanism/smoke.sh cpu | gpu | interventions
set -eo pipefail
export MECHANISM_OUT=results/mechanism_test
case "$1" in
  cpu) .venv/bin/python -m mechanism.learner_ceiling --runs 2 --n_jobs 16
       .venv/bin/python -m mechanism.context_probe --runs 6 --n_jobs 16 ;;
  gpu) .venv/bin/python -m mechanism.attention_patterns --runs 1
       .venv/bin/python -m mechanism.head_ablation --runs 1
       .venv/bin/python -m mechanism.feature_rescue --runs 1
       .venv/bin/python -m mechanism.learner_match --runs 3 ;;
  interventions) .venv/bin/python -m mechanism.head_ablation --runs 1
                 .venv/bin/python -m mechanism.feature_rescue --runs 1 ;;
esac
