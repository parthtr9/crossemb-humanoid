#!/usr/bin/env bash
# Build the robot-side kit for the Phase 1 velocity deploy: deploy/kits/velocity_kit (git-ignored like the SONIC kit).
# Usage: bash deploy/velocity/make_kit.sh   then  scp -r deploy/kits/velocity_kit booster@<k1>:~/  (or unitree@<g1>:~/)
set -euo pipefail
cd "$(dirname "$0")/../.."
K=deploy/kits/velocity_kit
rm -rf $K && mkdir -p $K/policies
cp deploy/velocity/{runtime.py,backends.py,run_velocity.py,params_g1.json,params_k1.json} $K/
cp deploy/kits/sonic_k1_kit/{robot.py,sonic_k1.py} $K/          # BoosterK1 backend (+ its helpers), SONIC-K1 kit
cp experiments/p1_v1_k1_s2/policy.onnx        $K/policies/k1_native_v1k1s2.onnx
cp experiments/p1_x2_k1_s0/policy_src_s2.onnx $K/policies/k1_from_g1_v1g1s2_x2.onnx
cp experiments/p1_x2_k1_s0/policy_src_s0.onnx $K/policies/k1_from_g1_v1g1s0_x2.onnx   # trained-on source
cp experiments/p1_x2_k1_s0/policy_src_s1.onnx $K/policies/k1_from_g1_v1g1s1_x2.onnx   # trained-on source
cp experiments/p1_v1_g1_s2/policy.onnx        $K/policies/g1_native_v1g1s2.onnx
cp experiments/p1_x2rg_g1_s0/policy_src_s2.onnx $K/policies/g1_from_k1_v1k1s2_x2r.onnx
echo "$(git rev-parse --short HEAD)$([ -z "$(git status --porcelain -- deploy/velocity)" ] || echo +uncommitted-deploy)" > $K/COMMIT
cat > $K/run_k1.sh <<'EOS'
#!/usr/bin/env bash
# K1: always load ROS 2 + Booster interface (a login shell may have ROS but not booster_interface)
# one robot app at a time: refuse while another run_velocity / SONIC-K1 app is running
if pgrep -f "run_velocity.py|sonic_k1_kit/app.py|python3 app.py" >/dev/null; then echo "another robot app is running; refusing"; exit 1; fi
exec 9>/tmp/velocity_kit.lock; flock -n 9 || { echo "another run_velocity holds the lock; refusing"; exit 1; }
source /opt/ros/humble/setup.bash
source /opt/booster/BoosterRos2Interface/install/setup.bash
cd "$(dirname "$0")" && exec python3 run_velocity.py --robot k1 "$@"
EOS
cat > $K/run_g1.sh <<'EOS'
#!/usr/bin/env bash
cd "$(dirname "$0")" && exec python3 run_velocity.py --robot g1 "$@"
EOS
chmod +x $K/*.sh
(cd $K && md5sum policies/*.onnx 2>/dev/null || md5 -r policies/*.onnx) > $K/policies/MD5
echo "kit: $K ($(cat $K/COMMIT))"; cat $K/policies/MD5
