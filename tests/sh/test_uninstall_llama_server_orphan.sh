#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# macOS has no parent-death signal, so a llama-server outlives a server killed before it stops it.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
UNINSTALL_SH="$SCRIPT_DIR/../../scripts/uninstall.sh"
PASS=0
FAIL=0

command -v pkill >/dev/null 2>&1 || { echo "  SKIP: no pkill"; exit 0; }

_TMP_ROOT=$(mktemp -d)
cleanup() {
    while IFS= read -r _p; do kill -KILL "$_p" 2>/dev/null || true; done < "$_TMP_ROOT/pids"
    rm -rf "$_TMP_ROOT"
}
trap cleanup EXIT

unset UNSLOTH_STUDIO_HOME STUDIO_HOME UNSLOTH_HOME
HOME="$_TMP_ROOT/home"
ROOT="$HOME/.unsloth/studio"
mkdir -p "$ROOT/unsloth_studio/bin" "$HOME/.unsloth/llama.cpp/build/bin" \
         "$HOME/.unsloth/llama.cpp-mine" "$_TMP_ROOT/server-llama" \
         "$_TMP_ROOT/custom-llama" "$_TMP_ROOT/user-llama"
: > "$ROOT/unsloth_studio/.unsloth-studio-owned"

HELPERS_FILE="$_TMP_ROOT/helpers.sh"
awk '/^[A-Za-z_][A-Za-z0-9_]*\(\) \{/{f=1} f{print} f&&/^}/{f=0}' "$UNINSTALL_SH" > "$HELPERS_FILE"
grep -q '^_pkill_studio() {' "$HELPERS_FILE" || { echo "FAIL: helpers missing _pkill_studio"; exit 1; }
# shellcheck disable=SC1090
. "$HELPERS_FILE"
# Never signal the real Unsloth Desktop app on the machine running this test.
pkill() {
    case " $* " in *" unsloth-studio "*) return 0 ;; esac
    command pkill "$@"
}

# sleep under a llama-server argv[0]: what pkill -f and ps see. A copied sleep won't run on macOS.
fake_llama() {
    # shellcheck disable=SC2016
    printf '#!/bin/bash\nexec -a "$0" sleep "$@"\n' > "$1/llama-server"
    chmod +x "$1/llama-server"
}
# Started detached so init reaps it and a killed one never lingers as a zombie.
spawn() {
    ( "$@" > /dev/null 2>&1 & echo $! > "$_TMP_ROOT/spawned" )
    _pid=$(cat "$_TMP_ROOT/spawned")
    echo "$_pid" >> "$_TMP_ROOT/pids"
    printf '%s\n' "$_pid"
}
alive() { kill -0 "$1" 2>/dev/null; }
wait_gone() {
    _i=0
    while alive "$1" && [ "$_i" -lt 20 ]; do sleep 0.1; _i=$((_i + 1)); done
    ! alive "$1"
}
assert_dead() {
    if wait_gone "$2"; then echo "  PASS: $1"; PASS=$((PASS + 1))
    else echo "  FAIL: $1 (pid $2 still running)"; FAIL=$((FAIL + 1)); fi
}
assert_alive() {
    if alive "$2"; then echo "  PASS: $1"; PASS=$((PASS + 1))
    else echo "  FAIL: $1 (pid $2 was killed)"; FAIL=$((FAIL + 1)); fi
}

fake_llama "$HOME/.unsloth/llama.cpp/build/bin"
fake_llama "$HOME/.unsloth/llama.cpp-mine"
fake_llama "$_TMP_ROOT/server-llama"
fake_llama "$_TMP_ROOT/custom-llama"
fake_llama "$_TMP_ROOT/user-llama"

# A server that needs more than the pkill pass's 0.5 s to stop its llama-server on TERM.
cat > "$ROOT/unsloth_studio/bin/fake-server" <<EOF
"$_TMP_ROOT/server-llama/llama-server" 3600 &
child=\$!
echo "\$child" > "$_TMP_ROOT/server-child"
trap 'sleep 1.5; kill -KILL "\$child"; exit 0' TERM
wait
EOF
SERVER=$(spawn sh "$ROOT/unsloth_studio/bin/fake-server" studio -p 8888)
_i=0
while [ ! -s "$_TMP_ROOT/server-child" ] && [ "$_i" -lt 50 ]; do sleep 0.1; _i=$((_i + 1)); done
SERVER_CHILD=$(cat "$_TMP_ROOT/server-child")
echo "$SERVER_CHILD" >> "$_TMP_ROOT/pids"
printf '%s\n\n\n\n' "$SERVER" > "$ROOT/studio-8888-$SERVER.pid"
printf '%s' "$SERVER" > "$ROOT/studio.pid"

OWNED=$(spawn "$HOME/.unsloth/llama.cpp/build/bin/llama-server" 3600)
RECORDED=$(spawn "$_TMP_ROOT/custom-llama/llama-server" 3600)
# Stand-in for the venv's psutil: the start identity of pid N reads "start-N".
printf '#!/bin/sh\necho "start-$3"\n' > "$ROOT/unsloth_studio/bin/python"
chmod +x "$ROOT/unsloth_studio/bin/python"
printf '%s:start-%s' "$RECORDED" "$RECORDED" > "$ROOT/llama-server.pid"
DECOY=$(spawn "$_TMP_ROOT/user-llama/llama-server" 3600)
LOOKALIKE=$(spawn "$HOME/.unsloth/llama.cpp-mine/llama-server" 3600)
sleep 0.3

echo "=== uninstall stops Unsloth's llama-server processes, and only those ==="
_pkill_studio > "$_TMP_ROOT/out.log" 2>&1 || true

assert_dead  "server stopped"                                   "$SERVER"
assert_dead  "server got to stop its own llama-server"          "$SERVER_CHILD"
assert_dead  "llama-server under ~/.unsloth/llama.cpp stopped"  "$OWNED"
assert_dead  "llama-server named by llama-server.pid stopped"   "$RECORDED"
assert_alive "a user's own llama-server is left running"        "$DECOY"
assert_alive "a lookalike dir's llama-server is left running"   "$LOOKALIKE"

echo "=== a stale llama-server.pid whose pid now belongs to someone else is not signalled ==="
printf '%s:start-recycled' "$DECOY" > "$ROOT/llama-server.pid"
_pkill_studio > "$_TMP_ROOT/out2.log" 2>&1 || true
assert_alive "a recycled pid in a stale record is left running" "$DECOY"
[ ! -e "$ROOT/llama-server.pid" ] && { echo "  PASS: stale record removed"; PASS=$((PASS + 1)); } \
    || { echo "  FAIL: stale record removed"; FAIL=$((FAIL + 1)); }

echo "=== a pid reused during the TERM wait is not KILLed ==="
# Ignores TERM, and its identity changes after the first check: the pid now names someone else.
STUBBORN=$(spawn sh -c 'trap "" TERM; exec "$0" 3600' "$_TMP_ROOT/custom-llama/llama-server")
sleep 0.3
printf '#!/bin/sh\nif [ -e "%s/checked" ]; then echo start-reused; else : > "%s/checked"; echo "start-$3"; fi\n' \
    "$_TMP_ROOT" "$_TMP_ROOT" > "$ROOT/unsloth_studio/bin/python"
printf '%s:start-%s' "$STUBBORN" "$STUBBORN" > "$ROOT/llama-server.pid"
_pkill_studio > "$_TMP_ROOT/out3.log" 2>&1 || true
assert_alive "a pid whose identity changed before KILL is left running" "$STUBBORN"

echo ""
echo "Results: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
