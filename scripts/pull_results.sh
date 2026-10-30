#!/bin/bash
# Pull experiment results + source clips from Phoenix.
rsync -av --include='*.jsonl' --include='*.mp4' --include='*.html' \
      --exclude='*' \
  phoenix:/storage/home/hcoda1/2/eanand6/OnlineFlowMatching/results/ \
  "$(dirname "$0")/../results/"
