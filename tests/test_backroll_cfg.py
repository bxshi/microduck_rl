"""CPU regression tests for Mjlab-BackRoll-Flat-MicroDuck and its hybrid expert."""

import math

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab_microduck import layout
from mjlab_microduck.tasks import backroll_expert as bx
from mjlab_microduck.tasks import microduck_backroll_env_cfg as br


def test_backroll_tasks_registered():
    tasks = set(list_tasks())
    assert "Mjlab-BackRoll-Flat-MicroDuck" in tasks
    assert "Mjlab-BackRoll-Flat-Backlash-MicroDuck" in tasks


def test_backroll_cfg_invariants():
    cfg = load_env_cfg("Mjlab-BackRoll-Flat-MicroDuck")
    # 65D mouth-v1 obs contract: mouth_command MUST be last in actor obs
    actor_terms = list(cfg.observations["actor"].terms)
    assert actor_terms[-2:] == ["body_command", "mouth_command"]
    assert "expert" in cfg.observations
    assert "backroll_state" in cfg.observations["critic"].terms

    # Backward roll sign & head-latch setting
    reset_p = cfg.events["set_roulade_state"].params
    assert reset_p["roll_sign"] == -1.0
    assert reset_p["require_head"] is False

    # Sign conventions: self-negating penalties MUST have positive weights
    assert cfg.rewards["backroll_stand_tax"].weight > 0
    assert cfg.rewards["gentle_landing"].weight > 0
    assert cfg.rewards["mouth_tracking"].weight > 0
    # Standard positive-cost penalties MUST have negative weights
    assert cfg.rewards["backroll_overspeed"].weight < 0
    assert cfg.rewards["backroll_sagittal"].weight < 0
    assert cfg.rewards["backroll_lateral_vel"].weight < 0
    assert cfg.rewards["backroll_flatness"].weight < 0
    assert cfg.rewards["action_rate_l2"].weight < 0
    assert cfg.rewards["self_collisions"].weight < 0

    # BAM startup event + NaN guard present
    assert "expand_bam_friction_fields" in cfg.events
    assert "nan_state" in cfg.terminations


def test_backroll_tuck_table_mirrors_and_excludes_mouth():
    table = {layout.JOINT_NAMES[i]: v for i, v in br.TUCK_OVERRIDES.items()}
    assert "mouth" not in table
    left = {k.removeprefix("left_"): v for k, v in table.items() if k.startswith("left_")}
    right = {k.removeprefix("right_"): v for k, v in table.items() if k.startswith("right_")}
    assert left.keys() == right.keys()
    for j, v in left.items():
        assert right[j] == pytest.approx(-v)


def test_keyframes_place_15d_joints_symmetrically_with_zero_mouth():
    v = bx.load_variants("cpu")
    ends, offsets = bx.keyframes(v["params"], v["n_keyframes"])
    assert ends.shape == (len(v["handover"]), v["n_keyframes"])
    assert offsets.shape == (len(v["handover"]), v["n_keyframes"], layout.N_JOINTS)
    # Mouth (index 9) must stay 0 in scripted roll keyframes
    assert torch.all(offsets[..., layout.MOUTH] == 0.0)
    # Left/right leg sagittal joints must be exact mirrors
    for lname, rname in (
        ("left_hip_pitch", "right_hip_pitch"),
        ("left_knee", "right_knee"),
        ("left_ankle", "right_ankle"),
    ):
        li, ri = layout.JOINT_NAMES.index(lname), layout.JOINT_NAMES.index(rname)
        assert torch.allclose(offsets[..., li], -offsets[..., ri])


def test_backroll_rl_cfg_has_symmetry_and_expert_bc():
    rl_cfg = load_rl_cfg("Mjlab-BackRoll-Flat-MicroDuck")
    assert rl_cfg.algorithm.symmetry_cfg is not None
    assert rl_cfg.algorithm.bc_cfg is not None
    assert rl_cfg.algorithm.bc_cfg["exclude_mouth"] is True
    assert rl_cfg.algorithm.class_name == "mjlab_microduck.tasks.backroll_expert.PpoWithBackRollExpert"


def test_roulade_forward_defaults_preserved():
    cfg = load_env_cfg("Mjlab-Roulade-Flat-MicroDuck")
    p = cfg.events["set_roulade_state"].params
    assert p.get("roll_sign", 1.0) == 1.0
    assert p.get("require_head", True) is True
