#!/usr/bin/env bash
# step.sh <done_tag> [<next_policy> <next_tag>]: pull the finished run, print stop stats, open the next window.
cd "$(dirname "$0")/../../.."; D=experiments/hw_p1_20261230/hw_repeat; K=booster@192.168.10.102
R=$(ssh -o BatchMode=yes $K "ls -t ~/velocity_kit/runs | grep '_$1\$' | head -1")
scp -q -r "$K:~/velocity_kit/runs/$R" $D/ && scp -q "$K:~/velocity_kit/term_$1.log" $D/
.venv/bin/python $D/stopstats.py $D/$R | sed 's/ | md5.*//'
[ -z "$2" ] && exit 0
ssh -o BatchMode=yes $K 'pgrep -af "run_velocity|app.py" | grep -v pgrep' && { echo "!! robot app still running"; exit 1; }
bash experiments/hw_p1_20261230/open_run.sh "$2" "$3" --schedule walk_short --stand-max 5 >/dev/null && sleep 5
ssh -o BatchMode=yes $K 'pgrep -af run_velocity.py | grep -v pgrep | head -1'
