#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
#
# Wait for another job of this workflow run, and fail unless it succeeded.
#   GH_TOKEN=... wait-for-job.sh "<job name>" [minutes]
set -uo pipefail

job="$1"
deadline=$(( $(date +%s) + ${2:-45} * 60 ))
while :; do
  row="$(gh api --paginate "repos/${GITHUB_REPOSITORY}/actions/runs/${GITHUB_RUN_ID}/jobs?per_page=100" \
    --jq '.jobs[] | [.name, .status, (.conclusion // "none")] | @tsv' \
    | awk -F'\t' -v job="$job" '$1 == job {print $2, $3; exit}')"
  case "$row" in
    "completed success") echo "'$job' succeeded"; exit 0 ;;
    completed*) echo "::error::'$job' ended as ${row#completed }"; exit 1 ;;
  esac
  if [ "$(date +%s)" -gt "$deadline" ]; then
    echo "::error::gave up waiting for '$job' (${row:-not started})"
    exit 1
  fi
  echo "'$job': ${row:-not started}"
  sleep 20
done
