#!/usr/bin/env bash
# Thin deploy wrapper with --verbose support.
# Usage:
#   ./deploy.sh           # normal deploy
#   ./deploy.sh --verbose # deploy with verbose logging baked into the env
set -euo pipefail

VERBOSE=0
for arg in "$@"; do
  case "$arg" in
    --verbose) VERBOSE=1 ;;
    *) echo "unknown flag: $arg" >&2; exit 1 ;;
  esac
done

if [ "$VERBOSE" = "1" ]; then
  echo "==> Deploying with VERBOSE_LOGGING=1 (DEBUG logs)"
  VERBOSE_LOGGING=1 uv run modal deploy app.py
else
  echo "==> Deploying (INFO logs)"
  uv run modal deploy app.py
fi
