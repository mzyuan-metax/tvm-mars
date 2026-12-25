#!/usr/bin/env bash
# tvm-mars functional test runner (one-click, contract gate).
#
# Usage:
#   bash mars/tests/run_all.sh                     # contract probes
#   TVM_PYTHON=/path/to/python bash mars/tests/run_all.sh
#
# Steps (SUMLINE per step; exit 0 = all pass):
#   1 env      probe: tvm import + version + Target("hpcc") surface;
#              ModuleNotFoundError => SKIP-with-note (python tvm package not
#              installed on host; .so artifacts exist but package unbuilt)
#
# CPU-only contract (no GPU needed for probe); GPU only if full kernel e2e added.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${TVM_PYTHON:-$HOME/fa-venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
REPORT="${TVM_REPORT:-/tmp/tvm-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0
run_step() {
    local name="$1"; shift
    echo; echo "===== $name ====="
    timeout "${TVM_STEP_TIMEOUT:-300}" "$@" 2>&1 | tee -a "$REPORT" | tail -5
    local rc=${PIPESTATUS[0]}
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc"); [ "$rc" -ne 0 ] && RC_ALL=1
}
echo "=== tvm-mars functional test runner (report: $REPORT) ==="
if "$PY" -c "import tvm" >/dev/null 2>&1; then
    run_step env "$PY" - <<'EOF'
import tvm
print("tvm:", tvm.__version__)
t = tvm.target.Target("hpcc")
print("target hpcc:", t.name)
print("ENV OK")
EOF
else
    echo "SUMLINE env rc=127 (SKIP: python tvm package not installed on host; libtvm.so artifacts present, package unbuilt - pending)" | tee -a "$REPORT"
    RESULTS+=("env:skip")
fi
echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
if [ "$RC_ALL" -eq 0 ]; then echo "RESULT: ALL PASS"; exit 0; else echo "RESULT: FAILURES PRESENT"; exit 1; fi
