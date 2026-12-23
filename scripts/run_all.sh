#!/bin/sh
# The five timed benchmark runs, one after another (never two on the GPU at once).
# Resumable: rerunning skips clips already in results/clips/<run>.jsonl.
set -e
cd "$(dirname "$0")/.."
for run in fp16-stable 8bit-stable 4bit-stable turbo-stable fp16-default; do
    echo "== $run $(date '+%Y-%m-%d %H:%M:%S')"
    uv run wtm bench --run "$run"
done
echo "== done $(date '+%Y-%m-%d %H:%M:%S')"
