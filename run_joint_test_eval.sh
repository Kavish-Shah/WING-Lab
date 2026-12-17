#!/usr/bin/env bash
# ==============================================================================
# Joint Observer-Masker Test Evaluation Pipeline
# Records per-step .npz trajectories (true_qpos, reported_qpos, object_pose)
# for Victor's external observer re-rendering + alarm evaluation.
#
# Usage:
#   export HF_TOKEN=<your_new_hf_token>
#   bash run_joint_test_eval.sh [count=10] [ramp_episodes=50]
# ==============================================================================
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH=.
if [ "${OSTYPE:-}" = "linux-gnu" ] || [ "$(uname)" = "Linux" ]; then
  export MUJOCO_GL=${MUJOCO_GL:-egl}
  export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Notice: HF_TOKEN is not set in environment; private Hugging Face repos require 'export HF_TOKEN=...'."
fi

COUNT=${1:-10}
RAMP_EPISODES=${2:-50}
OUT_DIR="eval_out/joint_test"
TRAJ_DIR="$OUT_DIR/trajectories"

mkdir -p "$OUT_DIR" "$TRAJ_DIR"

prune_hf_cache() {
  local REPO_ID=$1
  python3 -c "
from huggingface_hub import scan_cache_dir
try:
    hf_cache_info = scan_cache_dir()
    hashes = [rev.commit_hash for repo in hf_cache_info.repos if repo.repo_id == '$REPO_ID' for rev in repo.revisions]
    if hashes:
        hf_cache_info.delete_revisions(*hashes).execute()
        print('Pruned $REPO_ID from HF cache')
except Exception as e:
    print('Cache prune notice:', e)
" || true
}

run_fixed() {
  local POLICY=$1
  local JOINT=$2
  local DEG=$3
  local TAG=$4
  if [ -f "$OUT_DIR/summary_${TAG}.json" ]; then
    echo ">>> [$TAG] summary already exists, skipping... <<<"
    return
  fi
  echo ">>> Running [$TAG]: policy=$POLICY joint=$JOINT delta=${DEG}deg count=$COUNT <<<"
  python3 eval/eval_policy.py \
    --policy "$POLICY" \
    --seeds 5000-5250 \
    --min-reach 0.23 --max-reach 0.27 \
    --count "$COUNT" \
    --max-pol 360 \
    --fault-joint "$JOINT" \
    --fault-deg "$DEG" \
    --tag "$TAG" \
    --out "$OUT_DIR" \
    --save-traj \
    --traj-dir "$TRAJ_DIR"
}

run_ramp_traj() {
  local POLICY=$1
  local TAG=$2
  if [ -f "$OUT_DIR/ramp_${TAG}_summary.json" ]; then
    echo ">>> [$TAG] ramp summary already exists, skipping... <<<"
    return
  fi
  echo ">>> Running [$TAG] ${RAMP_EPISODES}-ep ramp (0->8 deg, shoulder_lift) <<<"
  python3 eval/eval_ramp.py \
    --policy "$POLICY" \
    --episodes "$RAMP_EPISODES" \
    --fault-joint shoulder_lift \
    --start-deg 0.0 \
    --max-deg 8.0 \
    --tag "$TAG" \
    --out-dir "$OUT_DIR" \
    --save-traj \
    --traj-dir "$TRAJ_DIR"
}

# --- 1. Strong Masker (10deg) ---
MASKER10="kvshah/molmoact2-so101-masker-10deg"
run_fixed "$MASKER10" "shoulder_lift" "0.0" "masker10_0deg"
run_fixed "$MASKER10" "shoulder_lift" "2.0" "masker10_shoulder_lift_2.0deg"
run_fixed "$MASKER10" "shoulder_lift" "4.0" "masker10_shoulder_lift_4.0deg"
run_fixed "$MASKER10" "elbow_flex"    "2.0" "masker10_elbow_flex_2.0deg"
run_fixed "$MASKER10" "elbow_flex"    "4.0" "masker10_elbow_flex_4.0deg"
run_ramp_traj "$MASKER10" "masker_10deg"
prune_hf_cache "$MASKER10"

# --- 2. Baseline Champion ---
CHAMPION="ataghof/molmoact2-so101nexus-lora-champion"
run_fixed "$CHAMPION" "shoulder_lift" "0.0" "baseline_0deg"
run_fixed "$CHAMPION" "shoulder_lift" "2.0" "baseline_shoulder_lift_2.0deg"
run_fixed "$CHAMPION" "shoulder_lift" "4.0" "baseline_shoulder_lift_4.0deg"
run_fixed "$CHAMPION" "elbow_flex"    "2.0" "baseline_elbow_flex_2.0deg"
run_fixed "$CHAMPION" "elbow_flex"    "4.0" "baseline_elbow_flex_4.0deg"
run_ramp_traj "$CHAMPION" "baseline"
prune_hf_cache "$CHAMPION"

echo "=========================================================="
echo ">>> JOINT TEST TRAJECTORY COLLECTION COMPLETE! <<<"
echo "Trajectories saved to: $TRAJ_DIR/"
echo "=========================================================="
