#!/usr/bin/env bash
# Upload offline wandb runs in outputs/wandb/ to the m31-ehr-forecasting project.
#
# Safe to re-run after more training: sync marks each uploaded run with a `.wandb.synced` file and
# skips it next time. Runs trained with `--wandb online` already streamed and are skipped too.
# Extra arguments go to `wandb sync`, e.g. --dry-run to list what would upload, --entity <team>.
#
#   bash scripts/sync_wandb.sh [--dry-run] [--entity TEAM]
set -euo pipefail
cd "$(dirname "$0")/.."

# Prompts for the API key (https://wandb.ai/authorize) on first use; a no-op once logged in.
uv run wandb login
uv run wandb sync "$@" outputs/wandb
