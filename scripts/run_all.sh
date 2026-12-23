#!/bin/sh
# Every benchmark run, one after another (never two on the GPU at once). Resumable: rerunning
# skips clips already in results/clips/<run>.jsonl (and refuses if the settings changed).
# The untimed checks (parity, numeric) run before fp16-default so they can't disturb any
# timed run, and fp16-default (the slowest, ~4 h) runs last.
set -e
cd "$(dirname "$0")/.."
for run in fp16-stable 8bit-stable 4bit-stable turbo-stable; do
    echo "== $run $(date '+%Y-%m-%d %H:%M:%S')"
    uv run wtm bench --run "$run"
done
echo "== parity $(date '+%Y-%m-%d %H:%M:%S')"
uv run wtm parity
echo "== numeric $(date '+%Y-%m-%d %H:%M:%S')"
uv run wtm numeric
echo "== fp16-default $(date '+%Y-%m-%d %H:%M:%S')"
uv run wtm bench --run fp16-default
echo "== done $(date '+%Y-%m-%d %H:%M:%S')"
