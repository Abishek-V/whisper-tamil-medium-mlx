#!/bin/sh
# Extra runs on the fixed 500-clip stratified sample (results/sample500.txt); outputs in
# results/settings/. Their speed is not reported: C shared the GPU with the parity check.
#   A, B: does padding clips to 30 s with silence (as transformers did in training) help this
#         model? (run before the full runs; answer: no clear difference, so no padding)
#   C:    turbo with mlx-whisper's default decoding (temperature fallback on), so the card can
#         show whether the recommended settings handicap turbo (turbo-stable comes from the
#         full run in results/clips/).
set -e
cd "$(dirname "$0")/.."
S=results/sample500.txt
O=results/settings
echo "== A fp16 stable $(date '+%H:%M:%S')"
uv run wtm bench --model models/whisper-tamil-medium-mlx --decode stable --ids $S --out $O/fp16-stable.jsonl
echo "== B fp16 stable, padded to 30 s $(date '+%H:%M:%S')"
uv run wtm bench --model models/whisper-tamil-medium-mlx --decode stable --pad --ids $S --out $O/fp16-stable-pad.jsonl
echo "== C turbo default decoding $(date '+%H:%M:%S')"
uv run wtm bench --model mlx-community/whisper-large-v3-turbo --decode default --ids $S --out $O/turbo-default.jsonl
echo "== done $(date '+%H:%M:%S')"
