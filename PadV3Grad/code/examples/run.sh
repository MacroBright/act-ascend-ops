#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${ASCEND_HOME_PATH:?source the CANN set_env.sh first}"
export ASCEND_CUSTOM_OPP_PATH="$ROOT/build/packages/vendors/pad_v3_grad_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$ROOT/build/packages/vendors/pad_v3_grad_custom/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
cmake -S "$ROOT/examples" -B "$ROOT/examples/build"
cmake --build "$ROOT/examples/build" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
python3 "$ROOT/samples/sample.py" generate --directory "$ROOT/samples/build"
CASE_COUNT=$("$ROOT/examples/build/sample" "$ROOT/samples/build" "${DEVICE_ID:-0}" -1)
for ((case_index = 0; case_index < CASE_COUNT; case_index++)); do
    "$ROOT/examples/build/sample" "$ROOT/samples/build" "${DEVICE_ID:-0}" "$case_index"
done
python3 "$ROOT/samples/sample.py" verify --directory "$ROOT/samples/build"
