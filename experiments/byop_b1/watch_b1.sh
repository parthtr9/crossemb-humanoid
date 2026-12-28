#!/bin/bash
# Break when B1 logs gain a Traceback / non-zero EXIT, or b1_s2_done appears. Network errors are ignored.
cd /Users/parth/Desktop/crossemb-humanoid
chk(){ .venv/bin/antioch service exec --session ses-7J1F51W243AVHYSRSKQ9NCZPA9 -- bash -c 'cd /workspace/project/outputs; echo "OK $(cat p1_b1_k1_s*/*.log 2>/dev/null | grep -c Traceback),$(cat p1_b1_k1_s*/*.log 2>/dev/null | grep EXIT= | grep -vc EXIT=0),$(ls b1_s2_done 2>/dev/null)"' 2>&1 | tail -1; }
while true; do
  cur=$(chk); echo "$(TZ=America/Los_Angeles date +%H:%M) $cur"
  case "$cur" in "OK 0,0,") sleep 900; continue;; OK*) break;; *) sleep 900;; esac
done
