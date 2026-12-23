#!/bin/sh
# Settings test on the 500-clip stratified sample (results/sample500.txt), run before the full
# runs: does padding clips to 30 s (as transformers did in training) help, for this model and
# for turbo? Outputs in results/settings/.
set -e
cd "$(dirname "$0")/.."
S=results/sample500.txt
O=results/settings
echo "== A fp16 stable $(date '+%H:%M:%S')"
uv run wtm bench --model models/whisper-tamil-medium-mlx --decode stable --ids $S --out $O/fp16-stable.jsonl
echo "== B fp16 stable pad $(date '+%H:%M:%S')"
uv run wtm bench --model models/whisper-tamil-medium-mlx --decode stable --pad --ids $S --out $O/fp16-stable-pad.jsonl
echo "== E turbo stable $(date '+%H:%M:%S')"
uv run wtm bench --model mlx-community/whisper-large-v3-turbo --decode stable --ids $S --out $O/turbo-stable.jsonl
echo "== F turbo stable pad $(date '+%H:%M:%S')"
uv run wtm bench --model mlx-community/whisper-large-v3-turbo --decode stable --pad --ids $S --out $O/turbo-stable-pad.jsonl
echo "== done $(date '+%H:%M:%S')"
