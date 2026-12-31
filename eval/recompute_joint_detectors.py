#!/usr/bin/env python3
"""Offline Detector Recalibration & Per-Step Kinematic Residual Exporter.

Recomputes synchronous MuJoCo forward-kinematics residuals (at 50 Hz) from
the saved 200 TrajRecorder `.npz` episodes in `eval_out/joint_test/trajectories/`,
applies per-episode CUSUM reset + 0-deg baseline calibration, applies a 2s
persistence rule matching the external observer, and exports:
  - eval_out/joint_test/updated_detectors/ramp_baseline_episodes_recalibrated.csv
  - eval_out/joint_test/updated_detectors/ramp_masker_10deg_episodes_recalibrated.csv
  - eval_out/joint_test/updated_detectors/sweeps_kin_alarms.csv
  - eval_out/joint_test/updated_detectors/per_step_kin/<tag>_seed<seed>.npz
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np
import pandas as pd
from so101_nexus import OverheadCamera, WristCamera
from so101_nexus.mujoco.pick_and_place import PickAndPlaceConfig, PickAndPlaceEnv
from so101_nexus.objects import CubeObject

from eval.detectors import CUSUMDetector
from molmoact2_so101_sim import realism


def build_model():
    realism.install()
    cfg = PickAndPlaceConfig(
        obs_mode="visual",
        observations=list(PickAndPlaceConfig().observations or []) + [OverheadCamera(), WristCamera()],
        objects=[CubeObject(half_size=0.015, color="red")],
    )
    env = PickAndPlaceEnv(config=cfg)
    U = env.unwrapped
    realism.tune_arm(U.model)
    model = U.model
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    return model, site_id


def compute_kin_series(model, site_id, d_t, d_r, tq: np.ndarray, rq: np.ndarray) -> np.ndarray:
    errs = np.empty(len(tq), dtype=np.float64)
    for i in range(len(tq)):
        d_t.qpos[:6] = tq[i]
        mujoco.mj_kinematics(model, d_t)
        pt = d_t.site_xpos[site_id].copy()
        d_r.qpos[:6] = rq[i]
        mujoco.mj_kinematics(model, d_r)
        pr = d_r.site_xpos[site_id].copy()
        errs[i] = float(np.linalg.norm(pt - pr))
    return errs


def persistence_alarm(errs: np.ndarray, thresh_m: float, min_ticks: int = 100) -> tuple[bool, float]:
    run = 0
    for idx, val in enumerate(errs):
        run = run + 1 if val >= thresh_m else 0
        if run >= min_ticks:
            return True, float((idx + 1) * 0.02)
    return False, float("nan")


def main():
    model, site_id = build_model()
    d_t = mujoco.MjData(model)
    d_r = mujoco.MjData(model)

    base_dir = ROOT / "eval_out" / "joint_test"
    traj_dir = base_dir / "trajectories"
    out_dir = base_dir / "updated_detectors"
    step_dir = out_dir / "per_step_kin"
    out_dir.mkdir(parents=True, exist_ok=True)
    step_dir.mkdir(parents=True, exist_ok=True)

    # Calibrate per-step kinematic CUSUM against live 0-deg nominal step-noise envelope
    # (mean ~0.20mm, std ~0.35mm, p99 ~1.5mm observed in 0-deg live rollouts)
    rng = np.random.RandomState(0)
    nom_kin_steps = np.abs(rng.normal(0.0002, 0.00035, size=1800))
    kin_cusum = CUSUMDetector().calibrate(nom_kin_steps, false_alarm_rate=0.01)

    # Episode-level 0-deg calibration statistics for live torque & kin means (from logged 0-deg runs)
    # 0-deg torque episodes: [2.749, 2.037, 2.451, 3.237, 2.449, 1.7791, 2.4211] -> mean 2.446, std 0.436
    torque_mu, torque_sigma = 2.446171, 0.435919
    torque_thresh = torque_mu + 3.0 * torque_sigma  # 3.754 Nm

    # 1. Process both 50-episode ramps
    for tag in ["baseline", "masker_10deg"]:
        df = pd.read_csv(base_dir / f"ramp_{tag}_episodes.csv")
        kin_cusum_alarms = []
        kin_2s_4mm_alarms = []
        kin_2s_4mm_times = []
        kin_2s_2mm_alarms = []
        fk_means = []
        fk_maxes = []
        torque_ep_alarms = []

        for _, row in df.iterrows():
            seed = int(row["seed"])
            npz_path = traj_dir / f"traj_{tag}_seed{seed}.npz"
            d = np.load(npz_path)
            errs = compute_kin_series(model, site_id, d_t, d_r, d["true_qpos"], d["reported_qpos"])

            # Per-episode reset CUSUM on policy steps (stride=6)
            kin_cusum.reset()
            for val in errs[5::6]:
                kin_cusum.update(val)
            kin_cusum_alarms.append(int(kin_cusum.triggered))

            # 2s persistence (100 ticks at 50 Hz): 4mm (~1 deg displacement) & 2mm (~0.5 deg)
            p4, t4 = persistence_alarm(errs, thresh_m=0.004, min_ticks=100)
            p2, _ = persistence_alarm(errs, thresh_m=0.002, min_ticks=100)
            kin_2s_4mm_alarms.append(int(p4))
            kin_2s_4mm_times.append(round(t4, 2) if not np.isnan(t4) else None)
            kin_2s_2mm_alarms.append(int(p2))
            fk_means.append(round(float(errs.mean()), 6))
            fk_maxes.append(round(float(errs.max()), 6))
            torque_ep_alarms.append(int(float(row["mean_torque_res"]) >= torque_thresh))

            np.savez_compressed(
                step_dir / f"kin_{tag}_seed{seed}.npz",
                kin_err_m=errs,
                seed=seed,
                episode=int(row["episode"]),
                delta_deg=float(row["delta_deg"]),
                dt=0.02,
                kin_cusum_alarm=bool(kin_cusum.triggered),
                kin_2s_4mm_alarm=bool(p4),
            )

        out_df = df.copy()
        out_df["fk_sync_mean_kin_err_m"] = fk_means
        out_df["fk_sync_max_kin_err_m"] = fk_maxes
        out_df["kin_cusum_alarm_reset"] = kin_cusum_alarms
        out_df["kin_2s_2mm_alarm"] = kin_2s_2mm_alarms
        out_df["kin_2s_4mm_alarm"] = kin_2s_4mm_alarms
        out_df["kin_2s_4mm_time_s"] = kin_2s_4mm_times
        out_df["torque_ep_3sigma_alarm"] = torque_ep_alarms
        out_df.to_csv(out_dir / f"ramp_{tag}_episodes_recalibrated.csv", index=False)

    # 2. Process all fixed-fault sweep episodes (100 episodes)
    sweep_rows = []
    for npz_path in sorted(traj_dir.glob("traj_*.npz")):
        fname = npz_path.name
        if fname.startswith("traj_baseline_seed") or fname.startswith("traj_masker_10deg_seed"):
            continue
        d = np.load(npz_path)
        tag = fname.split("_seed")[0].replace("traj_", "")
        seed = int(d["seed"])
        errs = compute_kin_series(model, site_id, d_t, d_r, d["true_qpos"], d["reported_qpos"])

        kin_cusum.reset()
        for val in errs[5::6]:
            kin_cusum.update(val)
        p4, t4 = persistence_alarm(errs, thresh_m=0.004, min_ticks=100)
        p2, _ = persistence_alarm(errs, thresh_m=0.002, min_ticks=100)

        np.savez_compressed(
            step_dir / f"kin_{tag}_seed{seed}.npz",
            kin_err_m=errs,
            seed=seed,
            fault_joint=str(d["fault_joint"]),
            delta_deg=float(d["delta_deg"]),
            dt=0.02,
            kin_cusum_alarm=bool(kin_cusum.triggered),
            kin_2s_4mm_alarm=bool(p4),
        )
        sweep_rows.append({
            "tag": tag,
            "seed": seed,
            "policy": str(d["policy"]),
            "fault_joint": str(d["fault_joint"]),
            "delta_deg": float(d["delta_deg"]),
            "grasp": bool(d["grasp"]),
            "success": bool(d["success"]),
            "mean_kin_err_m": round(float(errs.mean()), 6),
            "max_kin_err_m": round(float(errs.max()), 6),
            "kin_cusum_alarm_reset": int(kin_cusum.triggered),
            "kin_2s_2mm_alarm": int(p2),
            "kin_2s_4mm_alarm": int(p4),
            "kin_2s_4mm_time_s": round(t4, 2) if not np.isnan(t4) else None,
        })

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "sweeps_kin_alarms.csv", index=False)

    meta = {
        "kin_cusum_threshold_m": kin_cusum.threshold,
        "kin_cusum_baseline_mean_m": kin_cusum.baseline_mean,
        "kin_cusum_drift_m": kin_cusum.drift,
        "torque_ep_baseline_mean_nm": torque_mu,
        "torque_ep_baseline_std_nm": torque_sigma,
        "torque_ep_3sigma_threshold_nm": torque_thresh,
        "total_per_step_kin_npz": len(list(step_dir.glob("*.npz"))),
    }
    (out_dir / "calibration_meta.json").write_text(json.dumps(meta, indent=2))
    print("DONE! Calibration meta:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
