#!/usr/bin/env bash
# The patch sets the compiled row limit. This wrapper verifies the installed source.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen4-veomni-pr4-tp2-dp2-ep4-rows16}"
export QWEN4_EXPECT_TEXTGR_ROWS=16
exec bash "$here/run_tp2_dp2_ep4_pr4.sh" "$@"
