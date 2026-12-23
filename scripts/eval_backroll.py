"""Headless CPU MuJoCo + BAM M6 deployment-rehearsal evaluator for backward-roll ONNX policies.

Runs an exported 65D -> 15 ``mouth-v1`` ONNX policy on ``scene_groundcontact.xml``
using the exact same BAM M6 actuators + per-joint metal/plastic gear mix +
3-6 physics-step command delay as ``scripts/infer_policy.py`` and training.

Reports per-trial and aggregate metrics:
  - cumulative backward pitch rotation (deg), pass threshold >= 330 deg
  - roll completion time and upright stand-up time (z > 0.10 m, tilt < 20 deg held >= 0.5 s)
  - backward travel (m), lateral drift (m), peak |a_z| (m/s^2)
  - mouth command tracking error (rad)

Usage:
    uv run python scripts/eval_backroll.py path/to/backroll.onnx [--trials 10] [--duration 3.5]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from mjlab_microduck import layout

# Reuse infer_policy's exact BAM M6 + delay implementation (test-locked parity).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import infer_policy as ip  # noqa: E402

CTRL_DT = 0.02
SIM_DT = 0.005
SUBSTEPS = round(CTRL_DT / SIM_DT)
ROLLED_DEG = 330.0
STAND_Z_MIN = 0.10
STAND_TILT_DEG = 20.0
STAND_HOLD_S = 0.5


def _quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    u = np.array([x, y, z], dtype=np.float64)
    # Conjugate rotation: v + 2*w*(-u x v) + 2*(-u x (-u x v))
    t = 2.0 * np.cross(-u, v)
    return v + w * t + np.cross(-u, t)


def _backward_increment(q0: np.ndarray, q1: np.ndarray) -> float:
    w0, v0 = q0[0], -q0[1:]
    w1, v1 = q1[0], q1[1:]
    w = float(w0 * w1 - np.dot(v0, v1))
    v = w0 * v1 + w1 * v0 + np.cross(v0, v1)
    if w < 0.0:
        w, v = -w, -v
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return 0.0
    angle = 2.0 * math.atan2(norm, w)
    return -angle * float(v[1] / norm)


def run_trial(
    sess: ort.InferenceSession,
    xml_path: str,
    seed: int,
    duration_s: float,
    plastic_gears: bool = False,
    perturb: bool = False,
    mouth_owner: str = "robot",
) -> dict:
    rng = np.random.default_rng(seed)
    vin = float(rng.uniform(*ip.BAM_VIN_RANGE)) if perturb else 7.4
    vin_drop = float(rng.uniform(*ip.BAM_VIN_DROP_GAIN_RANGE)) if perturb else 0.1
    kp_fw = float(ip.BAM_KP_FW)
    bam_model = ip.load_bam_model(kp_fw=kp_fw, vin=vin, max_current=ip.BAM_MAX_CURRENT)
    per_joint = () if plastic_gears else ip.BAM_PER_JOINT_MOTORS
    model, data, bam_ctrl, act_names = ip.load_mujoco_with_bam(
        xml_path, bam_model, SIM_DT, vin_drop_gain=vin_drop, vin_min=ip.BAM_VIN_MIN, per_joint_motors=per_joint
    )
    assert tuple(act_names) == layout.JOINT_NAMES, f"Unexpected actuators: {act_names}"

    # Set STAND pose (matches HOME_FRAME in microduck_constants.py)
    stand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    assert stand_id >= 0, f"STAND keyframe not found in {xml_path}"
    mujoco.mj_resetDataKeyframe(model, data, stand_id)

    jnt_qpos_adr = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in layout.JOINT_NAMES]
    )
    jnt_qvel_adr = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in layout.JOINT_NAMES]
    )
    default_q = data.qpos[jnt_qpos_adr].copy()
    trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")

    if perturb:
        tilt_p = float(rng.uniform(-math.radians(4.0), math.radians(4.0)))
        tilt_r = float(rng.uniform(-math.radians(4.0), math.radians(4.0)))
        cp, sp = math.cos(tilt_p / 2), math.sin(tilt_p / 2)
        cr, sr = math.cos(tilt_r / 2), math.sin(tilt_r / 2)
        data.qpos[3:7] = [cr * cp, sr * cp, cr * sp, -sr * sp]
        data.qpos[jnt_qpos_adr] += rng.normal(0.0, 0.02, size=layout.N_JOINTS)
    mujoco.mj_forward(model, data)

    delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed=seed)
    delay.reset(default_q)

    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    last_action = np.zeros(layout.ACTION_LEN, dtype=np.float32)
    mouth_cmd = float(layout.MOUTH_CLOSED)
    prev_qvel = data.qvel[jnt_qvel_adr].copy()

    q0 = data.qpos[3:7].copy()
    p0 = data.qpos[0:2].copy()
    w0, x0, y0, z0 = q0
    fwd = np.array([1.0 - 2.0 * (y0 * y0 + z0 * z0), 2.0 * (x0 * y0 + w0 * z0)], dtype=np.float64)
    fwd /= max(np.linalg.norm(fwd), 1e-6)
    left = np.array([-fwd[1], fwd[0]], dtype=np.float64)

    n_steps = round(duration_s / CTRL_DT)
    q_prev = q0.copy()
    turn_rad = 0.0
    max_turn_deg = 0.0
    rolled_at = None
    stand_run = 0
    stood_at = None
    hold_steps = round(STAND_HOLD_S / CTRL_DT)
    peak_az = 0.0
    mouth_errs = []
    prev_vz = float(data.qvel[2])

    for step in range(n_steps):
        q = data.qpos[3:7].copy()
        ang_vel = data.qvel[3:6].astype(np.float32)
        proj_g = _quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0])).astype(np.float32)
        q_rel = (data.qpos[jnt_qpos_adr] - default_q).astype(np.float32)
        dq = prev_qvel.astype(np.float32)  # 1-step delayed joint_vel matching training
        prev_qvel = data.qvel[jnt_qvel_adr].copy()

        obs = np.zeros(layout.OBS_LEN, dtype=np.float32)
        obs[0:3] = ang_vel
        obs[3:6] = proj_g
        obs[6:21] = q_rel
        obs[21:36] = dq
        obs[36:51] = last_action
        obs[64] = mouth_cmd

        action = sess.run([out_name], {in_name: obs[None, :]})[0][0].astype(np.float32)
        if mouth_owner == "robot":
            action[layout.MOUTH] = mouth_cmd
        last_action = action.copy()
        target = default_q + action
        delay.command[:] = target

        for _ in range(SUBSTEPS):
            delay.apply(bam_ctrl)
            bam_ctrl.update()
            mujoco.mj_step(model, data)

        q_now = data.qpos[3:7].copy()
        turn_rad += _backward_increment(q_prev, q_now)
        q_prev = q_now
        deg = math.degrees(turn_rad)
        max_turn_deg = max(max_turn_deg, deg)
        if rolled_at is None and deg >= ROLLED_DEG:
            rolled_at = (step + 1) * CTRL_DT

        z = float(data.xpos[trunk_id, 2])
        up = float(1.0 - 2.0 * (q_now[1] ** 2 + q_now[2] ** 2))
        is_standing = (z > STAND_Z_MIN) and (up > math.cos(math.radians(STAND_TILT_DEG)))
        if rolled_at is not None and stood_at is None:
            stand_run = stand_run + 1 if is_standing else 0
            if stand_run >= hold_steps:
                stood_at = (step + 1 - hold_steps) * CTRL_DT

        vz = float(data.qvel[2])
        peak_az = max(peak_az, abs(vz - prev_vz) / CTRL_DT)
        prev_vz = vz
        mouth_errs.append(abs(float(data.qpos[jnt_qpos_adr[layout.MOUTH]]) - mouth_cmd))

    moved = data.qpos[0:2] - p0
    back_m = float(-np.dot(moved, fwd))
    drift_m = float(abs(np.dot(moved, left)))
    passed = (rolled_at is not None) and (stood_at is not None)
    return {
        "seed": seed,
        "passed": passed,
        "turn_deg": max_turn_deg,
        "rolled_at": rolled_at,
        "stood_at": stood_at,
        "back_m": back_m,
        "drift_m": drift_m,
        "peak_az": peak_az,
        "mouth_err": float(np.mean(mouth_errs)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a backward-roll ONNX policy in CPU MuJoCo + BAM M6.")
    ap.add_argument("onnx", type=str)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--duration", type=float, default=2.2)
    ap.add_argument("--plastic-gears", action="store_true")
    ap.add_argument("--mouth-owner", choices=("robot", "policy"), default="robot")
    args = ap.parse_args(argv)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_shape = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape
    print(f"ONNX: {args.onnx}  in={in_shape}  out={out_shape}  mouth_owner={args.mouth_owner}")
    xml_path = str(
        Path(__file__).resolve().parents[1]
        / "src/mjlab_microduck/robot/microduck/scene.xml"
    )

    results = []
    for i in range(args.trials):
        r = run_trial(
            sess, xml_path, seed=i, duration_s=args.duration,
            plastic_gears=args.plastic_gears, perturb=(i > 0), mouth_owner=args.mouth_owner,
        )
        results.append(r)
        tag = "PASS" if r["passed"] else "FAIL"
        r_s = f"{r['rolled_at']:.2f}s" if r["rolled_at"] is not None else "none"
        s_s = f"{r['stood_at']:.2f}s" if r["stood_at"] is not None else "none"
        print(
            f"  trial {i:2d} [{tag}] turn={r['turn_deg']:5.1f}deg rolled@{r_s:>5} stood@{s_s:>5} "
            f"back={r['back_m']:.2f}m drift={r['drift_m']:.2f}m peak_az={r['peak_az']:5.1f} mouth_err={r['mouth_err']:.3f}"
        )

    n_pass = sum(r["passed"] for r in results)
    print(
        f"SUMMARY: {n_pass}/{len(results)} passed | "
        f"mean turn={np.mean([r['turn_deg'] for r in results]):.1f}deg | "
        f"mean drift={np.mean([r['drift_m'] for r in results]):.3f}m | "
        f"mean peak_az={np.mean([r['peak_az'] for r in results]):.1f}"
    )
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
