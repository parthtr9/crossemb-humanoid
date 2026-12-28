#!/bin/bash
# Break when B2 logs gain a Traceback / non-zero EXIT, or b2_done appears. Network errors are ignored.
cd /Users/parth/Desktop/crossemb-humanoid
S=ses-6YEFKE2X9FCFM7AS6HMF4Q9S48
chk(){ .venv/bin/antioch service exec --session $S -- bash -c 'cd /workspace/project/outputs; L="b2_chain.log p1_stock_g1_s1/*.log p1_b1_k1_s*/eval_src_stock1.log p1_x2_k1_s*/eval_src_stock1.log"; echo "OK $(cat $L 2>/dev/null | grep -c Traceback),$(cat $L 2>/dev/null | grep EXIT= | grep -vc EXIT=0),$(ls b2_done 2>/dev/null)"' 2>&1 | tail -1; }
while true; do
  cur=$(chk); echo "$(TZ=America/Los_Angeles date +%H:%M) $cur"
  case "$cur" in "OK 0,0,") sleep 900; continue;; OK*) break;; *) sleep 900;; esac
done
