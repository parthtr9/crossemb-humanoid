source /workspace/project/outputs/seeds_common.sh
# B1 (BYOP, Parth 2026-12-26): G1 -> K1 translator trained with V1-G1 s0 + the stock mjlab G1 policy (foreign),
# recipe as X2r (gain scale, std 1.0, 12k). Held out: V1-G1 s1, s2, s0 @10k, s0 @20k. Code 842f458+.
G=$O/p1_v1_g1; ST="configs/policies/mjlab_stock_g1.yaml:$O/p1_stock_g1_s0/model_29999.pt"
X="--policy translator --source-ckpt ${G}_s0/model_29999.pt --source-ckpt $ST --translator-gain scale --translator-init-std 1.0"
for N in ${SEEDS:-0 1 2}; do
  R=${PREFIX:-p1_b1_k1}_s$N
  train $R k1 $N ${ITERS:-12000} $X
  [ -n "$SMOKE" ] && continue
  for t in s0:${G}_s0/model_29999.pt stock:$ST s1:${G}_s1/model_29999.pt s2:${G}_s2/model_29999.pt \
           s0i10k:${G}_s0/model_10000.pt s0i20k:${G}_s0/model_20000.pt; do
    tag=${t%%:*}; ck=${t#*:}
    EVTAG=src_$tag ev $R k1 --source-ckpt $ck --export-onnx policy_src_$tag.onnx --out eval_src_$tag.json
  done
  touch $O/b1_s${N}_done
done
