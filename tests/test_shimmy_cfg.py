import math

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_shimmy_env_cfg import (
    ENABLE_SYMMETRY,
    NOMINAL_HEIGHT,
    SHIMMY_KEYFRAMES,
    SHIMMY_PERIOD,
    make_microduck_shimmy_env_cfg,
    MicroduckShimmyRlCfg,
)


def test_cfg_uses_phase_command_with_shimmy_period():
    cfg = make_microduck_shimmy_env_cfg()
    cmd = cfg.commands["twist"]
    assert isinstance(cmd, microduck_mdp.GroundPickPhaseCommandCfg)
    assert cmd.period == SHIMMY_PERIOD
    # Each episode starts standing at phase 0, like the deployment button.
    assert cmd.randomize_phase is False


def test_cfg_has_the_shimmy_rewards():
    cfg = make_microduck_shimmy_env_cfg()
    for name in (
        "shimmy",
        "trunk_pitch_upright",
        "feet_grounded",
        "feet_flat",
        "head_ground_contact",
        "head_yaw_forward",
        "self_collisions",
    ):
        assert name in cfg.rewards, name
    assert cfg.rewards["shimmy"].weight == 6.0
    assert cfg.rewards["trunk_pitch_upright"].weight > 0.0
    assert cfg.rewards["head_yaw_forward"].weight > 0.0
    assert cfg.rewards["feet_grounded"].weight > 0.0
    # Both are COSTS (self-negating / >=0 cost -> negative weight).
    assert cfg.rewards["feet_flat"].weight < 0.0
    assert cfg.rewards["head_ground_contact"].weight < 0.0


def test_neck_posture_includes_head_yaw():
    # Regression: with head_yaw free, the policy turned the head ~180 deg
    # ("facing backward"). The posture term must pull it back to HOME (0).
    cfg = make_microduck_shimmy_env_cfg()
    pattern = cfg.rewards["neck_joint_pos_l2"].params["pattern"]
    assert "head_yaw" in pattern
    assert "head_roll" not in pattern  # jaw only; does not steer the face


def test_head_ground_sensor_covers_the_neck_subtree():
    # The head-tripod exploit is a known reward hack (AGENTS.md). The sensor
    # must cover the neck+head subtree and the terrain.
    cfg = make_microduck_shimmy_env_cfg()
    head = next(s for s in cfg.scene.sensors if s.name == "head_ground_contact")
    assert head.primary.pattern == r"^(neck)$"
    assert head.secondary.pattern == "terrain"


def test_anti_roll_rewards_are_removed():
    # Regression: upright/pose pull the trunk vertical, body_ang_vel and
    # angular_momentum penalise the roll this task is made of, and the
    # velocity/air-time stack rewards a different task. Any of them left in
    # makes "stand still" the argmax.
    cfg = make_microduck_shimmy_env_cfg()
    for name in (
        "upright",
        "pose",
        "body_ang_vel",
        "angular_momentum",
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
    ):
        assert name not in cfg.rewards, name


def test_feet_sensor_uses_groundcontact_geom_names():
    # Regression: the roller model names the feet ankle_l_v1/ankle_r_v1; the
    # groundcontact model uses left_foot_collision/right_foot_collision. Wrong
    # names make feet_grounded_reward silently return zero.
    cfg = make_microduck_shimmy_env_cfg()
    feet = next(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    assert "left_foot_collision" in feet.primary.pattern
    assert "right_foot_collision" in feet.primary.pattern


def test_bam_friction_startup_event_is_registered():
    cfg = make_microduck_shimmy_env_cfg()
    assert "expand_bam_friction_fields" in cfg.events
    assert cfg.events["expand_bam_friction_fields"].mode == "startup"


def test_symmetry_augmentation_is_disabled():
    assert ENABLE_SYMMETRY is False
    assert MicroduckShimmyRlCfg.algorithm.symmetry_cfg is None


def test_actor_observation_keeps_the_61d_slot_layout():
    cfg = make_microduck_shimmy_env_cfg()
    terms = cfg.observations["actor"].terms
    assert "base_lin_vel" not in terms
    assert "height_scan" not in terms
    for padded in ("head_command", "body_command"):
        assert padded in terms
    assert terms["head_command"].params["dim"] == 4
    assert terms["body_command"].params["dim"] == 6


def test_actor_obs_order_matches_the_policy_family():
    # The exported ONNX concatenates terms in this order; the runtime feeds the
    # same 61D vector to every policy. Compare against the spin template this
    # env was built from (same actor term set).
    from mjlab_microduck.tasks.microduck_spin_env_cfg import (
        make_microduck_spin_env_cfg,
    )

    shimmy = make_microduck_shimmy_env_cfg()
    spin = make_microduck_spin_env_cfg()
    assert list(shimmy.observations["actor"].terms.keys()) == list(
        spin.observations["actor"].terms.keys()
    )


def test_shimmy_target_traces_the_requested_loop():
    # Four-segment shoulder loop, in the requested order:
    #   upper-left -> center-right -> lower-left -> center-right -> upper-left
    # World roll > 0 = lean RIGHT, so "left" keyframes are negative.
    phase = torch.tensor([0.0, 0.25, 0.5, 0.75])
    roll, z = microduck_mdp._shimmy_target(phase, NOMINAL_HEIGHT, SHIMMY_KEYFRAMES)
    kf = SHIMMY_KEYFRAMES
    assert math.isclose(roll[0].item(), kf[0][1], abs_tol=1e-6)
    assert math.isclose(roll[1].item(), kf[1][1], abs_tol=1e-6)
    assert math.isclose(roll[2].item(), kf[2][1], abs_tol=1e-6)
    assert math.isclose(roll[3].item(), kf[3][1], abs_tol=1e-6)
    assert math.isclose(z[0].item(), NOMINAL_HEIGHT + kf[0][2], abs_tol=1e-6)
    assert math.isclose(z[2].item(), NOMINAL_HEIGHT + kf[2][2], abs_tol=1e-6)
    # upper-left = lean left + rise (phase 0); lower-left = lean left + dip.
    assert roll[0] < 0 and z[0] > NOMINAL_HEIGHT
    assert roll[2] < 0 and z[2] < NOMINAL_HEIGHT
    # center-right is the same pose both times it is visited (0.25 and 0.75).
    assert torch.allclose(roll[1], roll[3])
    assert torch.allclose(z[1], z[3])


def test_shimmy_target_is_continuous_across_the_phase_wrap():
    # The last keyframe and the first must coincide, or the loop jumps every
    # period. Sample just below 1.0 and compare with phase 0.
    near_end = torch.tensor([0.9999])
    start = torch.tensor([0.0])
    roll_end, z_end = microduck_mdp._shimmy_target(
        near_end, NOMINAL_HEIGHT, SHIMMY_KEYFRAMES
    )
    roll_start, z_start = microduck_mdp._shimmy_target(
        start, NOMINAL_HEIGHT, SHIMMY_KEYFRAMES
    )
    assert abs(roll_end.item() - roll_start.item()) < math.radians(0.1)
    assert abs(z_end.item() - z_start.item()) < 1e-4