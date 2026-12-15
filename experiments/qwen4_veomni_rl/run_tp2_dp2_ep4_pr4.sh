#!/usr/bin/env bash
# Run the aligned A3 recipe on the standalone PR 4 tree, including its PLE fix.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
python3 - <<'PY'
import hashlib
from importlib.util import find_spec
from pathlib import Path

root = Path(find_spec("vllm_ascend").origin).resolve().parent
state = root / "models/qwen4_exp/model_state.py"
expected = "7898c3bfb55414491b1d20799a298eaba8f6ad4c678886e65497f8c3eca683fe"
actual = hashlib.sha256(state.read_bytes()).hexdigest()
if actual != expected:
    raise RuntimeError(f"Unexpected PLE implementation at {state} ({actual})")
print(f"Verified PR 4 PLE path {state} ({actual})")
PY
exec bash "$here/run_tp2_dp2_ep4_aligned.sh" "$@"
