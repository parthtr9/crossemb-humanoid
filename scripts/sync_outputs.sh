#!/usr/bin/env bash
# Incrementally mirror Antioch session outputs into experiments/, so nothing is lost if a session
# times out, retires or the connection drops. Copies only files that are new or changed in size.
# Usage: bash scripts/sync_outputs.sh [--once] [--interval SEC] SESSION_ID [SESSION_ID ...]
# Mirrors /workspace/project/outputs/p1_*/<path> -> experiments/p1_*/<path>. Network errors are
# logged and retried next cycle. Never deletes anything locally or remotely.
set -uo pipefail
cd "$(dirname "$0")/.."
ONCE=0; INTERVAL=1200
while [[ $# -gt 0 && $1 == --* ]]; do
  case $1 in
    --once) ONCE=1; shift ;;
    --interval) INTERVAL=$2; shift 2 ;;
    *) echo "unknown flag $1"; exit 2 ;;
  esac
done
[[ $# -ge 1 ]] || { echo "need at least one session id"; exit 2; }
AN=antioch; [[ -x .venv/bin/antioch ]] && AN=.venv/bin/antioch
TMP=$(mktemp -d "${TMPDIR:-/tmp}/sync_outputs.XXXX")

sync_session() {
  local ses=$1 listing n_new=0 n_fail=0
  listing=$($AN service exec --session "$ses" -- bash -c \
    'cd /workspace/project/outputs && find p1_* -type f -printf "%s %p\n" 2>/dev/null' 2>&1) || {
    echo "  $ses: list failed: $(echo "$listing" | tail -1)"; return; }
  while read -r size path; do
    [[ $size =~ ^[0-9]+$ && $path == p1_* ]] || continue
    local dst="experiments/$path"
    [[ -f $dst && $(stat -f %z "$dst" 2>/dev/null || stat -c %s "$dst") == "$size" ]] && continue
    local tmpf="$TMP/$(echo "$path" | tr / _)"
    if $AN service cp "sim:/workspace/project/outputs/$path" "$tmpf" --session "$ses" >/dev/null 2>&1 && [[ -f $tmpf ]]; then
      mkdir -p "$(dirname "$dst")" && mv -f "$tmpf" "$dst" && n_new=$((n_new + 1))
    else
      n_fail=$((n_fail + 1))
    fi
  done <<< "$listing"
  echo "  $ses: copied $n_new, failed $n_fail, remote files $(echo "$listing" | grep -c ' p1_')"
}

while true; do
  echo "$(date -u +%FT%TZ) sync start"
  for s in "$@"; do sync_session "$s"; done
  echo "$(date -u +%FT%TZ) sync done"
  [[ $ONCE == 1 ]] && break
  sleep "$INTERVAL"
done
