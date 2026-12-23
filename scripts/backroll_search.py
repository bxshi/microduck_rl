"""Evolutionary search for an episodic backward-roll script on 2026-12 CAD + metal-gear BAM.

Runs in ``Mjlab-BackRoll-Flat-MicroDuck``'s full training physics (with domain
randomization ON) on GPU at high batch utilization (e.g. 256 candidates × 16
seeds = 4096 parallel envs). Each candidate is a 7-keyframe symmetric backward
roll script + handover time to ``AlphaStand65D`` (``alpha_stand.onnx`` adapted
to 65D -> 15).

Scores every rollout over ``ROLL_WINDOW_S`` (3.0 s):
  - backward rotation progress ``min(turn, 2π) / 2π``
  - ``+2.0`` if ``turn >= 330°`` AND upright standing (``z > 0.10``, ``tilt < 20°``)
    held over the window's final ``0.5 s``
  - penalty for lateral drift (``|y_local|``) and overshoot (``turn > 400°``)

Writes the single best, straightest high-reliability variant to
``src/mjlab_microduck/tasks/backroll_variants.json`` (so the student policy
never averages multiple modes) and keeps the top ``--keep`` variants in
``backroll_variants_all.json``.

Usage (GPU):
    uv run python scripts/backroll_search.py --device cuda:0 \\
        --population 256 --seeds 16 --generations 60
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks import backroll_expert as bx
from mjlab_microduck.tasks.microduck_backroll_env_cfg import make_microduck_backroll_env_cfg

ROLL_WINDOW_S = 3.0
HOLD_S = 0.5
ROLLED_RAD = math.radians(330.0)
OVERSHOOT_RAD = math.radians(400.0)
STAND_Z_MIN = 0.10
STAND_TILT_COS = math.cos(math.radians(20.0))


def _backward_increment(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Backward pitch increment (rad) about trunk's own lateral (+y) axis from q0 to q1."""
    w0, v0 = q0[:, 0], -q0[:, 1:]
    w1, v1 = q1[:, 0], q1[:, 1:]
    w = w0 * w1 - (v0 * v1).sum(-1)
    v = w0[:, None] * v1 + w1[:, None] * v0 + torch.cross(v0, v1, dim=-1)
    flip = w < 0
    w = torch.where(flip, -w, w)
    v = torch.where(flip[:, None], -v, v)
    norm = v.norm(dim=-1)
    angle = 2.0 * torch.atan2(norm, w)
    axis_y = torch.where(norm > 1e-12, v[:, 1] / norm.clamp_min(1e-12), torch.zeros_like(norm))
    return -angle * axis_y


def make_search_env(num_envs: int, device: str) -> ManagerBasedRlEnv:
    cfg = make_microduck_backroll_env_cfg(play=False)
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = ROLL_WINDOW_S + 2.0
    # 100% standing starts for script evaluation (full DR stays ON).
    cfg.events["set_roulade_state"].params["standing_prob"] = 1.0
    cfg.events["set_roulade_state"].params["midroll_prob"] = 0.0
    cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def evaluate(
    env: ManagerBasedRlEnv,
    stand: bx.AlphaStand65D,
    params: torch.Tensor,
    handover: torch.Tensor,
    n_keyframes: int,
    seeds: int,
) -> dict[str, torch.Tensor]:
    """Evaluate ``n`` candidates across ``seeds`` randomized envs each."""
    n = params.shape[0]
    which = torch.arange(n, device=env.device).repeat_interleave(seeds)
    ends, offsets = bx.keyframes(params, n_keyframes)
    obs, _ = env.reset()
    robot = env.scene["robot"]
    dt = float(env.step_dt)
    steps = round(ROLL_WINDOW_S / dt)
    hold_start = ROLL_WINDOW_S - HOLD_S

    q0 = robot.data.root_link_quat_w.clone()
    p0 = robot.data.root_link_pos_w[:, :2].clone()
    # Initial forward & left unit vectors in world xy from spawn yaw.
    w0, x0, y0, z0 = q0[:, 0], q0[:, 1], q0[:, 2], q0[:, 3]
    fwd = torch.stack([1.0 - 2.0 * (y0 * y0 + z0 * z0), 2.0 * (x0 * y0 + w0 * z0)], dim=-1)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    left = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=-1)

    turn = torch.zeros(env.num_envs, device=env.device)
    stood = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    q_prev = q0.clone()

    for i in range(steps):
        t = i * dt
        t_vec = torch.full((env.num_envs,), t, device=env.device)
        scripted = t_vec < handover[which]
        with torch.no_grad():
            action = stand(obs["actor"])
            if scripted.any():
                action[scripted] = bx.script_action(ends, offsets, which, t_vec)[scripted]
        obs, *_ = env.step(action)
        q = robot.data.root_link_quat_w
        turn += _backward_increment(q_prev, q)
        if t >= hold_start:
            z = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
            up = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
            stood &= (z > STAND_Z_MIN) & (up > STAND_TILT_COS)
        q_prev = q.clone()

    moved = robot.data.root_link_pos_w[:, :2] - p0
    back_travel = -(moved * fwd).sum(dim=-1)
    lat_drift = (moved * left).sum(dim=-1).abs()

    turn = torch.nan_to_num(turn, nan=0.0)
    lat_drift = torch.nan_to_num(lat_drift, nan=1.0)
    back_travel = torch.nan_to_num(back_travel, nan=0.0)
    ok = (turn >= ROLLED_RAD) & stood
    score = (
        torch.clamp(turn, max=2.0 * math.pi) / (2.0 * math.pi)
        + 2.0 * ok.float()
        - torch.clamp(turn - OVERSHOOT_RAD, min=0.0) / (2.0 * math.pi)
        - 0.5 * lat_drift
    )
    per = lambda x: x.float().view(n, seeds).mean(dim=1)
    return {
        "score": per(score),
        "success": per(ok),
        "turn_deg": torch.rad2deg(per(turn)),
        "drift_m": per(lat_drift),
        "back_m": per(back_travel),
    }


def _pack_variant(lo: torch.Tensor, hi: torch.Tensor, item: tuple) -> dict:
    score, success, turn, drift, back, z = item
    x = (lo.cpu() + z * (hi - lo).cpu()).tolist()
    return {
        "params": [round(v, 4) for v in x[:-1]],
        "handover": round(x[-1], 3),
        "success": round(success, 3),
        "turn_deg": round(turn, 1),
        "drift_m": round(drift, 3),
        "back_m": round(back, 3),
        "score": round(score, 3),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Search backward-roll script on 2026-12 CAD + metal-gear BAM.")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--population", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--sigma", type=float, default=0.08, help="initial ES step in normalized [0,1] range")
    ap.add_argument("--keep", type=int, default=8)
    ap.add_argument("--out", default=str(bx.VARIANTS_PATH))
    ap.add_argument("--all-out", default=str(bx.VARIANTS_PATH.with_name("backroll_variants_all.json")))
    ap.add_argument("--save-every", type=int, default=10)
    args = ap.parse_args(argv)

    seed = bx.load_variants(args.device)
    nk = seed["n_keyframes"]
    lo = torch.tensor(bx.KEYFRAME_LO * nk + (bx.HANDOVER_RANGE[0],), device=args.device)
    hi = torch.tensor(bx.KEYFRAME_HI * nk + (bx.HANDOVER_RANGE[1],), device=args.device)
    mean = ((torch.cat([seed["params"][0], seed["handover"][:1]]) - lo) / (hi - lo)).clamp(0.0, 1.0)

    total_envs = args.population * args.seeds
    print(f"[backroll_search] device={args.device}, pop={args.population}, seeds={args.seeds} "
          f"({total_envs} envs), gens={args.generations}", flush=True)
    env = make_search_env(total_envs, args.device)
    stand = bx.load_alpha_stand_65d(args.device)

    archive: list[tuple] = []
    top = max(2, args.population // 4)
    w = torch.log(torch.tensor(top + 0.5)) - torch.log(torch.arange(1, top + 1).float())
    w = (w / w.sum()).to(args.device)

    for g in range(args.generations):
        sigma = args.sigma * (0.97 ** g)
        z = mean + sigma * torch.randn(args.population, mean.numel(), device=args.device)
        z[0] = mean
        z = z.clamp(0.0, 1.0)
        x = lo + z * (hi - lo)
        t0 = time.time()
        r = evaluate(env, stand, x[:, :-1], x[:, -1], nk, args.seeds)
        order = torch.argsort(r["score"], descending=True)
        mean = (w[:, None] * z[order[:top]]).sum(dim=0)
        for i in range(args.population):
            archive.append((
                r["score"][i].item(),
                r["success"][i].item(),
                r["turn_deg"][i].item(),
                r["drift_m"][i].item(),
                r["back_m"][i].item(),
                z[i].cpu(),
            ))
        b = order[0]
        print(
            f"gen {g:3d}: best score={r['score'][b]:.2f} succ={r['success'][b]:.2f} "
            f"turn={r['turn_deg'][b]:.0f}deg drift={r['drift_m'][b]:.2f}m back={r['back_m'][b]:.2f}m | "
            f"mean succ={r['success'][0]:.2f} | sigma={sigma:.3f} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        if args.save_every and (g + 1) % args.save_every == 0:
            best = sorted(archive, key=lambda a: (a[1], a[0]), reverse=True)[: args.keep]
            Path(args.out + ".partial").write_text(
                json.dumps(
                    {
                        "source": f"backroll_search.py partial, generation {g + 1}",
                        "n_keyframes": nk,
                        "variants": [_pack_variant(lo, hi, a) for a in best],
                    },
                    indent=1,
                )
                + "\n"
            )

    # Re-judge best distinct candidates on 4x seeds (exact same total_envs buffer).
    archive.sort(key=lambda a: (a[1], a[0]), reverse=True)
    rejudge_n = max(1, args.population // 4)
    pool: list[tuple] = []
    for a in archive:
        if all((a[5] - c[5]).norm() / math.sqrt(a[5].numel()) > 0.08 for c in pool):
            pool.append(a)
        if len(pool) == rejudge_n:
            break
    while len(pool) < rejudge_n:
        pool.append(pool[0])

    z_pool = torch.stack([a[5] for a in pool]).to(args.device)
    x_pool = lo + z_pool * (hi - lo)
    rejudge_seeds = total_envs // rejudge_n
    print(f"[backroll_search] re-judging {rejudge_n} candidates on {rejudge_seeds} fresh DR seeds...", flush=True)
    r = evaluate(env, stand, x_pool[:, :-1], x_pool[:, -1], nk, rejudge_seeds)
    final = sorted(
        [
            (
                r["score"][i].item(),
                r["success"][i].item(),
                r["turn_deg"][i].item(),
                r["drift_m"][i].item(),
                r["back_m"][i].item(),
                z_pool[i].cpu(),
            )
            for i in range(rejudge_n)
        ],
        key=lambda a: (a[1], a[0]),
        reverse=True,
    )
    chosen = []
    for a in final:
        if all((a[5] - c[5]).norm() > 1e-6 for c in chosen):
            chosen.append(a)
        if len(chosen) == args.keep:
            break

    variants = [_pack_variant(lo, hi, a) for a in chosen]
    for idx, v in enumerate(variants):
        print(
            f"variant[{idx}]: succ={v['success']:.3f} turn={v['turn_deg']:.1f}deg "
            f"drift={v['drift_m']:.3f}m back={v['back_m']:.3f}m handover={v['handover']:.3f}s",
            flush=True,
        )

    source = (
        f"scripts/backroll_search.py: pop={args.population} x {args.seeds} seeds, "
        f"{args.generations} gens, rejudged on {rejudge_seeds} DR seeds, "
        f"2026-12 CAD + metal-gear BAM, AlphaStand65D handover"
    )
    Path(args.all_out).write_text(
        json.dumps({"source": source, "n_keyframes": nk, "variants": variants}, indent=1) + "\n"
    )
    # Keep ONLY the single best variant in backroll_variants.json so the student never averages modes.
    Path(args.out).write_text(
        json.dumps({"source": source + " (variant 0 only)", "n_keyframes": nk, "variants": variants[:1]}, indent=1)
        + "\n"
    )
    print(f"[backroll_search] wrote {args.out} and {args.all_out}", flush=True)


if __name__ == "__main__":
    main()
