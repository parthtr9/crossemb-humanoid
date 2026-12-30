#!/usr/bin/env bash
# Opens a Terminal window on this Mac with the K1 velocity app for one policy, waiting for Parth's ENTER.
# Usage: open_run.sh <policy file in ~/velocity_kit/policies> <tag>
P=$1; T=$2; shift 2; X="$*"
osascript <<OSA
tell application "Terminal"
  activate
  do script "printf '\\\\e]0;K1 ${T}\\\\a'; ssh -t booster@192.168.10.102 'cd ~/velocity_kit && script -q -f -c \"./run_k1.sh --policy policies/${P} --tag ${T} ${X}\" term_${T}.log'"
end tell
OSA
