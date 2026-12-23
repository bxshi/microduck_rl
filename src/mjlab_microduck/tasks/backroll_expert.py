"""Hybrid backward-roll expert and PPO+BC distiller for Microduck (65D -> 15 mouth-v1).

Adapted from the roll12-distill breakthrough in ``microduck-challenges`` for
``microduck_rl``'s episodic 65D/15-action layout:

- **Scripted backward roll (`mode == 1`)**: 7 symmetric open-loop keyframes
  (duration + offsets from HOME for hip_pitch, knee, ankle mirrored L/R, plus
  neck_pitch and head_pitch) searched directly in the 2026-12 CAD + metal-gear
  BAM training physics via ``scripts/backroll_search.py``.
- **Stand-up teacher (`mode == 2`)**: Pollen's deployed ``alpha_stand.onnx``
  (61D -> 14) wrapped in ``AlphaStand65D``, which maps 65D actor obs -> 61D via
  ``layout.legacy_obs_index()`` (twist zeroed) and scatters 14 actions -> 15D
  via ``layout.legacy_action_index()``. Teaches the landing and recovery phase
  after script handover (and mid-roll recovery spawns).
- **Conflict-free settled phase (`mode == 0`)**: once the roll is round and the
  duck is upright & settled, BC is masked off so standing-after-roll labels
  never fight ``t = 0``'s standing-to-roll launch labels in a memoryless MLP.
- **Mouth excluded from BC (`layout.NON_MOUTH`)**: PPO trains mouth tracking on
  index ``layout.MOUTH`` (9) cleanly while BC shapes the 14 body/head joints.
- **Fade-out schedule**: BC fades from ``coef`` to ``fade_to`` (default 0.0)
  over ``fade_start_iter..fade_end_iter`` so PPO owns the final smoothness,
  straightness, gentle-landing, and DR-robustness polish.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO

from mjlab_microduck import layout
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

PER_KEYFRAME = 6
KEYFRAME_LO = (0.04, -1.6, -1.6, -1.6, -1.6, -1.6)
KEYFRAME_HI = (0.60, 1.6, 1.6, 1.6, 1.2, 1.6)
HANDOVER_RANGE = (0.6, 1.3)
VARIANTS_PATH = Path(__file__).with_name("backroll_variants.json")
STAND_REPO, STAND_FILE = "pollen-robotics/microduck-policies", "alpha_stand.onnx"

_J = {n: i for i, n in enumerate(layout.JOINT_NAMES)}
# (left joint, right joint or None) for each keyframe offset after duration.
# Right-leg HOME conventions are negated relative to left-leg HOME.
_MAP = (
    ("left_hip_pitch", "right_hip_pitch"),
    ("left_knee", "right_knee"),
    ("left_ankle", "right_ankle"),
    ("neck_pitch", None),
    ("head_pitch", None),
)


def keyframes(params: torch.Tensor, n_keyframes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(end_times [V, K], joint_offsets [V, K, 15])`` in ``layout.JOINT_NAMES`` order."""
    lo = torch.tensor(KEYFRAME_LO * n_keyframes, device=params.device, dtype=params.dtype)
    hi = torch.tensor(KEYFRAME_HI * n_keyframes, device=params.device, dtype=params.dtype)
    p = torch.clamp(params, lo, hi).view(-1, n_keyframes, PER_KEYFRAME)
    ends = torch.cumsum(p[..., 0], dim=-1)
    offsets = torch.zeros(*p.shape[:2], layout.N_JOINTS, device=params.device, dtype=params.dtype)
    for k, (left, right) in enumerate(_MAP):
        offsets[..., _J[left]] = p[..., k + 1]
        if right is not None:
            offsets[..., _J[right]] = -p[..., k + 1]
    return ends, offsets


def script_action(
    ends: torch.Tensor,
    offsets: torch.Tensor,
    which: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Return each env's 15D joint-offset action at time ``t`` (s) into script ``which``."""
    e = ends[which]  # [N, K]
    k = torch.clamp((t.unsqueeze(-1) >= e).sum(dim=-1), max=e.shape[-1] - 1)
    return offsets[which, k]


def load_variants(device: torch.device | str, path: Path | str = VARIANTS_PATH) -> dict:
    """Load ``backroll_variants.json`` as tensors: ``params [V, K*6]``, ``handover [V]``, ``n_keyframes``."""
    data = json.loads(Path(path).read_text())
    return {
        "params": torch.tensor([v["params"] for v in data["variants"]], device=device, dtype=torch.float32),
        "handover": torch.tensor([v["handover"] for v in data["variants"]], device=device, dtype=torch.float32),
        "n_keyframes": int(data["n_keyframes"]),
    }


def default_handover_s(path: Path | str = VARIANTS_PATH) -> float:
    """Read variant 0's handover time (s) without requiring torch/GPU."""
    data = json.loads(Path(path).read_text())
    return float(data["variants"][0]["handover"])


class AlphaStand65D(torch.nn.Module):
    """Frozen 61D -> 14 ``alpha_stand.onnx`` adapted cleanly to the 65D -> 15 ``mouth-v1`` layout."""

    def __init__(self, onnx_path: Path):
        super().__init__()
        import onnx
        from onnx import numpy_helper

        init = {
            i.name: torch.tensor(numpy_helper.to_array(i), dtype=torch.float32)
            for i in onnx.load(str(onnx_path)).graph.initializer
        }
        self.register_buffer("mean", init.pop("obs_normalizer._mean").view(-1))
        self.register_buffer("std", next(v for k, v in init.items() if "Div" in k).view(-1))
        self.register_buffer(
            "legacy_obs_idx", torch.tensor(layout.legacy_obs_index(), dtype=torch.long)
        )
        self.register_buffer(
            "legacy_act_idx", torch.tensor(layout.legacy_action_index(), dtype=torch.long)
        )
        self._legacy_twist = slice(*layout.LEGACY_OBS["twist"])

        layers = []
        for i in (0, 2, 4, 6):
            w = init[f"mlp.{i}.weight"]
            b = init[f"mlp.{i}.bias"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(b)
            layers += [lin, torch.nn.ELU()] if i < 6 else [lin]
        self.mlp = torch.nn.Sequential(*layers)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, obs_65d: torch.Tensor) -> torch.Tensor:
        x = obs_65d.index_select(1, self.legacy_obs_idx).clone()
        x[:, self._legacy_twist] = 0.0
        act_14 = self.mlp((x - self.mean) / self.std)
        act_15 = torch.zeros(obs_65d.shape[0], layout.ACTION_LEN, device=obs_65d.device, dtype=act_14.dtype)
        act_15.index_copy_(1, self.legacy_act_idx, act_14)
        return act_15


def load_alpha_stand_65d(
    device: torch.device | str,
    onnx_path: str | Path | None = None,
) -> AlphaStand65D:
    if onnx_path is None:
        from huggingface_hub import hf_hub_download

        onnx_path = Path(hf_hub_download(STAND_REPO, STAND_FILE))
    return AlphaStand65D(Path(onnx_path)).to(device).eval()


def default_backroll_bc_cfg() -> dict:
    return {
        "coef": 1.0,
        "learning_rate": 3e-4,
        "epochs": 2,
        "mini_batches": 4,
        "min_samples": 64,
        "expert_group": "expert",
        "actor_group": "actor",
        "variants_path": str(VARIANTS_PATH),
        "stand_onnx_path": None,
        # Upweight the scripted roll phase (~25% of episode) relative to recovery frames.
        "script_weight": 3.0,
        # Fade BC linearly to fade_to so PPO polishes smoothness, DR robustness, and settle.
        "fade_start_iter": 300,
        "fade_end_iter": 1200,
        "fade_to": 0.0,
        # Skip layout.MOUTH (index 9): PPO trains mouth tracking on its own command.
        "exclude_mouth": True,
    }


@dataclass
class PpoWithBackRollExpertCfg(PpoWithSymmetryCfg):
    """PpoWithSymmetryCfg + hybrid backward-roll expert behavior cloning."""

    bc_cfg: dict | None = field(default_factory=default_backroll_bc_cfg)
    class_name: str = "mjlab_microduck.tasks.backroll_expert.PpoWithBackRollExpert"


class PpoWithBackRollExpert(PPO):
    """PPO with DAgger-style BC from ``(scripted backward roll -> alpha_stand)``."""

    def __init__(self, actor, critic, storage, *args, bc_cfg: dict | None = None, **kwargs) -> None:
        import os

        super().__init__(actor, critic, storage, *args, **kwargs)
        self.bc_cfg = bc_cfg
        self.bc_iter = int(os.environ.get("MICRODUCK_BC_ITER_OFFSET", "0"))
        self._non_mouth_idx = torch.tensor(layout.NON_MOUTH, device=self.device, dtype=torch.long)
        if bc_cfg:
            self.stand = load_alpha_stand_65d(self.device, bc_cfg.get("stand_onnx_path"))
            v = load_variants(self.device, bc_cfg.get("variants_path", VARIANTS_PATH))
            self.ends, self.offsets = keyframes(v["params"], v["n_keyframes"])
            self.bc_optimizer = torch.optim.Adam(self.actor.parameters(), lr=bc_cfg["learning_rate"])
            print(
                f"[backroll_expert] BC ON: {len(v['handover'])} variant(s), "
                f"handover={v['handover'][0].item():.3f}s, coef={bc_cfg['coef']}, "
                f"fade={bc_cfg['fade_start_iter']}->{bc_cfg['fade_end_iter']} to {bc_cfg['fade_to']}"
            )

    def _coef(self) -> float:
        c = self.bc_cfg
        assert c is not None
        span = max(c["fade_end_iter"] - c["fade_start_iter"], 1)
        f = min(max((self.bc_iter - c["fade_start_iter"]) / span, 0.0), 1.0)
        return float(c["coef"]) * (1.0 - f * (1.0 - float(c["fade_to"])))

    def expert_actions(
        self, actor_obs: torch.Tensor, expert_obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(target_15d, active_mask, scripted_mask)`` from ``expert_obs = [mode, t_s, variant]``."""
        mode = expert_obs[:, 0].round().long()
        scripted = mode == 1
        recover = mode == 2
        active = scripted | recover
        target = torch.zeros(actor_obs.shape[0], layout.ACTION_LEN, device=actor_obs.device, dtype=actor_obs.dtype)
        if recover.any():
            target[recover] = self.stand(actor_obs[recover])
        if scripted.any():
            which = expert_obs[scripted, 2].round().long().clamp(0, self.ends.shape[0] - 1)
            target[scripted] = script_action(self.ends, self.offsets, which, expert_obs[scripted, 1])
        return target, active, scripted

    def _bc_update(self) -> dict[str, float]:
        c = self.bc_cfg
        assert c is not None
        coef = self._coef()
        self.bc_iter += 1
        if coef <= 0.0:
            return {"expert_bc": 0.0, "expert_bc_coef": 0.0, "expert_bc_active_frac": 0.0}

        obs = self.storage.observations.flatten(0, 1)
        actor_obs = obs[c["actor_group"]]
        expert_obs = obs[c["expert_group"]]
        with torch.no_grad():
            target, active, scripted = self.expert_actions(actor_obs, expert_obs)

        active_frac = float(active.float().mean().item())
        active_idx = active.nonzero(as_tuple=False).flatten()
        if active_idx.numel() < int(c.get("min_samples", 64)):
            return {"expert_bc": 0.0, "expert_bc_coef": coef, "expert_bc_active_frac": active_frac}

        obs_act = obs[active_idx]
        target_act = target[active_idx]
        weight_act = torch.where(scripted[active_idx], float(c["script_weight"]), 1.0)
        exclude_mouth = bool(c.get("exclude_mouth", True))

        n = active_idx.numel()
        mb = max(1, n // int(c["mini_batches"]))
        total, steps = 0.0, 0
        for _ in range(int(c["epochs"])):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, mb):
                sel = perm[s : s + mb]
                pred = self.actor(obs_act[sel])
                diff = pred - target_act[sel]
                if exclude_mouth:
                    diff = diff.index_select(1, self._non_mouth_idx)
                loss = coef * (weight_act[sel] * diff.pow(2).mean(dim=1)).mean()
                self.bc_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.bc_optimizer.step()
                total += float(loss.item())
                steps += 1

        return {
            "expert_bc": total / max(steps, 1),
            "expert_bc_coef": coef,
            "expert_bc_active_frac": active_frac,
        }

    def update(self) -> dict[str, float]:
        loss_dict = super().update()
        if self.bc_cfg:
            loss_dict.update(self._bc_update())
        return loss_dict
