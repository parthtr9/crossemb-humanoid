FROM antioch-engine/base

ENV ANTIOCH_PROJECT_DIR=/workspace/project
WORKDIR /workspace/project

# Runtime deps pinned to booster_mjlab@25b4bf9 uv.lock (torch PyPI build is CUDA 13, sm_120 ok).
RUN apt-get update && apt-get install -y --no-install-recommends git libegl1 libgl1 tmux && rm -rf /var/lib/apt/lists/*
RUN uv pip install --system --no-cache \
      "torch==2.11.0" "warp-lang==1.15.0" "mujoco==3.11.0" "mujoco-warp==3.11.0" \
      "numpy" "pyyaml" "pytest" "pillow" "scipy" "onnx" "onnxruntime" \
      "mjlab @ git+https://github.com/mujocolab/mjlab@b517e0c489139e7fcee95702cfb2b01931264985" \
      "rsl-rl-lib==5.5.0"

# Robot models at pinned commits (third_party/ is git-ignored and not synced).
RUN mkdir -p /opt/third_party && cd /opt/third_party \
 && git init -q booster_assets && cd booster_assets \
 && git remote add origin https://github.com/BoosterRobotics/booster_assets.git \
 && git sparse-checkout set robots/K1 \
 && GIT_LFS_SKIP_SMUDGE=1 git fetch -q --depth 1 origin 12a97516f57469078707afb587a5f84c1cb110d1 \
 && git checkout -q FETCH_HEAD && cd .. \
 && git init -q unitree_ros && cd unitree_ros \
 && git remote add origin https://github.com/unitreerobotics/unitree_ros.git \
 && git sparse-checkout set robots/g1_description \
 && git fetch -q --depth 1 origin 743b282fe037feace1e4a4b7e3439fbbdb16c4b6 \
 && git checkout -q FETCH_HEAD
ENV XEMBODY_THIRD_PARTY=/opt/third_party
