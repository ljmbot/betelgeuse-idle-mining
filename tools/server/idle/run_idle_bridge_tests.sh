#!/usr/bin/env bash
# Phase 1 bridge tests: build the Pearl idle library (if needed), compile
# the C++ bridge test driver, spawn the fake stratum pool, and run it
# against the fake CUDA driver. No real GPU, no outside contact.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PEARL_DIR="${PEARL_DIR:-$HOME/pearl_clean-wt-idle}"
WORKDIR="$(mktemp -d /tmp/idle-bridge-test.XXXXXX)"
POOL_PID=""
trap '[ -n "$POOL_PID" ] && kill $POOL_PID 2>/dev/null; rm -rf "$WORKDIR"' EXIT

if [ ! -x "$PEARL_DIR/build/libpearl_idle.so" ] || [ ! -x "$PEARL_DIR/build/fake/libcuda.so.1" ]; then
    echo "building libpearl_idle.so + fake driver in $PEARL_DIR" >&2
    (cd "$PEARL_DIR" && ./build_idle.sh /usr/local/cuda/include)
fi

g++ -std=c++17 -O1 -Wall -Wextra -I"$HERE" \
    -o "$WORKDIR/test-idle-bridge" "$HERE/test_idle_bridge.cpp" "$HERE/idle_bridge.cpp" \
    -ldl -pthread || exit 1

# Fake pool fixtures (Pool defaults from test/fake_pool.py).
mkdir -p "$WORKDIR/fixtures"
python3 -c "open('$WORKDIR/fixtures/header_hex.txt','w').write('11'*76); open('$WORKDIR/fixtures/target.txt','w').write('00000000ffff' + '00'*26)"
POOL_PORT=19999
python3 "$PEARL_DIR/test/fake_pool.py" "$POOL_PORT" "$WORKDIR/fixtures" 1 \
    >"$WORKDIR/pool.log" 2>&1 &
POOL_PID=$!
for _ in $(seq 1 50); do
    grep -q 'loopback pool ready' "$WORKDIR/pool.log" 2>/dev/null && break
    sleep 0.1
done

"$WORKDIR/test-idle-bridge" "$PEARL_DIR/build/fake/libcuda.so.1" \
    "$PEARL_DIR/build/libpearl_idle.so" "$WORKDIR" "$POOL_PORT"
