source /workspace/project/outputs/seeds_common.sh
# B2 (BYOP held-out foreign policy, Parth 2026-12-28): train the stock mjlab G1 velocity policy again, seed 1
# (same command as p1_stock_g1_s0), then run it zero-shot through B1 (trained with stock seed 0) and X2
# (never saw a stock policy). Eval: mjlab 1024 envs, eval seed 10000 + translator seed.
ST=${ST:-p1_stock_g1_s1}; ITERS=${ITERS:-30000}; SD=${SD:-1}
mkdir -p $O/$ST
( cd $O/$ST && python -m mjlab.scripts.train Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 4096 \
    --agent.max-iterations $ITERS --agent.seed $SD --env.seed $SD --agent.logger tensorboard --agent.upload-model False \
    > train.log 2>&1; echo EXIT=$? >> train.log )
CK=$(ls -t $O/$ST/logs/rsl_rl/g1_velocity/*/model_*.pt | head -1); cp "$CK" $O/$ST/model_last.pt; echo "ckpt $CK" >> $O/$ST/train.log
[ -n "$SMOKE" ] && exit 0
python scripts/eval_stock_velocity.py --task Mjlab-Velocity-Flat-Unitree-G1 --robot g1 --checkpoint $O/$ST/model_last.pt \
  --out $O/$ST/eval_mjlab.json > $O/$ST/eval_mjlab.log 2>&1; echo EXIT=$? >> $O/$ST/eval_mjlab.log
SRC="configs/policies/mjlab_stock_g1.yaml:$O/$ST/model_last.pt"
for R in p1_b1_k1_s0 p1_b1_k1_s1 p1_b1_k1_s2 p1_x2_k1_s0 p1_x2_k1_s1 p1_x2_k1_s2; do
  EVTAG=src_stock1 ev $R k1 --source-ckpt $SRC --export-onnx policy_src_stock1.onnx --out eval_src_stock1.json
done
touch $O/b2_done
