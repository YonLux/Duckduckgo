# 该文件是鸭子的MDP函数
import math
import os
from dataclasses import dataclass as _dataclass
import numpy as np
import torch
from typing import TYPE_CHECKING, Optional
import mujoco
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.reward_manager import RewardManager as _RewardManager
from mjlab.entity import Entity
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp import observations as _velocity_obs
from mjlab.managers.command_manager import CommandTerm
from mjlab.managers import CommandTermCfg, RewardTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import matrix_from_quat, wrap_to_pi, quat_apply, quat_apply_inverse, quat_from_angle_axis
from rsl_rl.algorithms.ppo import PPO as _PPO
#重写该类下的方法
_orig_reward_compute = _RewardManager.compute
def _nan_safe_reward_compute(self, dt: float) -> torch.Tensor:
    result = _orig_reward_compute(self, dt)  # 裹上了源函数  其实这就是一个项目打补丁的方法
    for key in self._episode_sums:
        torch.nan_to_num_(self._episode_sums[key], nan=0.0)
    return torch.nan_to_num(result, nan=0.0)
_RewardManager.compute = _nan_safe_reward_compute

_orig_compute_returns = _PPO.compute_returns
def _safe_compute_returns(self, obs) -> None:
    _orig_compute_returns(self, obs)
    st = self.storage
    torch.nan_to_num_(st.advantages, nan=0.0, posinf=0.0, neginf=0.0)
    torch.nan_to_num_(st.returns,    nan=0.0, posinf=0.0, neginf=0.0)

_PPO.compute_returns = _safe_compute_returns

print("[mdp] Patches 1-2 active: NaN-safe reward/advantage")
from mjlab.rl import exporter_utils as _exporter_utils  # noqa: E402
from mjlab.envs.mdp.actions import JointPositionAction as _JointAction  # noqa: E402
# 下述函数 机运行时靠它把网络的 14 维输出正确映射为关节位置目标（顺序、PD 增益、默认姿态、缩放缺一不可）
def _get_base_metadata_no_passive(env, run_path):
    robot = env.scene["robot"]
    joint_action = env.action_manager.get_term("joint_pos")
    assert isinstance(joint_action, _JointAction)
    full_names = list(robot.joint_names)
    keep_idx = [i for i, n in enumerate(full_names) if not n.startswith("passive_")]
    joint_names = [full_names[i] for i in keep_idx]
    joint_name_to_ctrl_id = {a.target.split("/")[-1]: a.id for a in robot.spec.actuators}
    ctrl_ids = [joint_name_to_ctrl_id[n] for n in joint_names]
    stiffness = env.sim.mj_model.actuator_gainprm[ctrl_ids, 0]
    damping = -env.sim.mj_model.actuator_biasprm[ctrl_ids, 2]
    default_jp = robot.data.default_joint_pos[0].cpu().tolist()
    return {
        "run_path": run_path,
        "joint_names": joint_names,
        "joint_stiffness": stiffness.tolist(),
        "joint_damping": damping.tolist(),
        "default_joint_pos": [default_jp[i] for i in keep_idx],
        "command_names": list(env.command_manager.active_terms),
        "observation_names": env.observation_manager.active_terms["actor"],
        "action_scale": joint_action._scale[0].cpu().tolist()
        if isinstance(joint_action._scale, torch.Tensor)
        else joint_action._scale,
    }
_exporter_utils.get_base_metadata = _get_base_metadata_no_passive
try:
    from mjlab.tasks.velocity.rl import exporter as _vel_exporter  # noqa: E402
    if hasattr(_vel_exporter, "get_base_metadata"):
        _vel_exporter.get_base_metadata = _get_base_metadata_no_passive
except Exception:
    pass
print("[mdp] Patch 4 active: ONNX export filters passive_* joints")
WARM_START_ENV = "MICRODUCK_WARM_START"
try:  # 补丁5
    from mjlab.rl.runner import MjlabOnPolicyRunner as _MjlabRunner  # noqa: E402

    _orig_runner_load = _MjlabRunner.load

    def _load_with_warm_start(self, path, *args, **kwargs):
        infos = _orig_runner_load(self, path, *args, **kwargs)
        if os.environ.get(WARM_START_ENV, "") not in ("", "0"):
            restored = self.env.unwrapped.common_step_counter
            self.env.unwrapped.common_step_counter = 0
            self.current_learning_iteration = 0
            print(
                f"[mdp] Patch 5: WARM START from {path} — common_step_counter "
                f"{restored} → 0, iteration → 0 (curricula restart; weights/normalizer/optimizer kept)"
            )
        return infos

    _MjlabRunner.load = _load_with_warm_start
    print("[mdp] Patch 5 active: MICRODUCK_WARM_START=1 restarts curricula after checkpoint load")
except Exception as _e:  # pragma: no cover
    print(f"[mdp] Patch 5 NOT applied ({_e!r})")
if TYPE_CHECKING:
    from mjlab.viewer.debug_visualizer import DebugVisualizer
_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_NECK_JOINT_PATTERNS = [r".*neck_pitch.*", r".*head_pitch.*", r".*head_yaw.*", r".*head_roll.*"]
# 下述代码 交错模型上的实体关节数组"重排回"14 舵机的规范坐标系"，并缓存结果供每步调用，是整个 sim2real 关节索引约定的统一入口
def _servo_joint_ids(env: "ManagerBasedRlEnv", asset: Entity) -> list:
    cache = env.__dict__.setdefault("_servo_joint_ids_cache", {})
    key = id(asset)
    ids = cache.get(key)
    if ids is None:
        ids, _ = asset.find_joints(r"^(?!passive_).*")
        cache[key] = ids
    return ids
def _env_origin_z(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> torch.Tensor:
    return env.scene.env_origins[env_ids.long(), 2]
def _servo_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_pos[:, _servo_joint_ids(env, asset)]
def _servo_joint_vel(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_vel[:, _servo_joint_ids(env, asset)]
def _servo_default_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.default_joint_pos[:, _servo_joint_ids(env, asset)]
# 事件函数 出生的时候带着一定的速度 以下是重身函数我才用import 方法就不在去写了 #从带有__init__的包进行导入
'''
hasattr(obj, name)` 是 Python 内置函数： 判断对象是否具有某个属性/方法 ，返回布尔值。
_fallen_mask:
'''
# 以下是Reset 事件 + 平滑度惩罚
from mjlab_microduck.tasks.mdp import reset_with_forward_velocity,reset_action_history,joint_accelerations_l2,leg_action_rate_l2,neck_action_rate_l2,leg_action_acceleration_l2,neck_action_acceleration_l2
# 摔倒恢复族  其实是对奖励函数的构造
from mjlab_microduck.tasks.mdp import _fallen_mask,feet_air_time_upright,upright_progress,height_progress,fallen_state_penalty,recovery_success,servo_stall_penalty,servo_acc_spike_penalty,_fallen_scale,action_rate_l2_fallen_scaled,joint_torque_rate_l2_fallen_scaled,body_upright_linear,upright_gaussian_at_height,body_ang_vel_at_height,standing_composite_score,standing_success_bonus,com_upward_velocity,fallen_too_long,robot_state_is_nan,root_height_below
# Roller 滑行族    以下是对滑动的reset设置 以及奖励函数的设计
from mjlab_microduck.tasks.mdp import descent_speed_reward,reset_rolling_entry,wheel_glide_reward,is_alive,com_height_target,crouch_height_target,crouch_glide_reward_from_values,crouch_glide_height_by_phase,forward_speed_reward,crouch_pose_blend,_crouch_pose_error,crouch_glide_pose_by_phase,crouch_glide_pose_l1,crouch_forward_lean
# 运动正则化  对于不好的动作有惩罚项
from mjlab_microduck.tasks.mdp import neck_joint_vel_l2,leg_joint_vel_l2,feet_flat_penalty,feet_tiptoe_alignment,hip_pitch_knee_vel_l2,neck_joint_pos_l2,joint_torques_l2,joint_torque_rate_l2,feet_grounded_reward,body_impact_cost,wheel_speed_reward,coasting_reward,braking_reward,contact_frequency_penalty
# 口衔拾取 ground-pick 族
from mjlab_microduck.tasks.mdp import mouth_ground_proximity,mouth_perpendicular_to_ground,sit_grounded,sit_stability
# 姿态跟踪
from mjlab_microduck.tasks.mdp import joint_deviation_l1,joint_pos_limit_proximity,phase_height_track,pose_target_match,interpolated_pose_target_match,interpolated_pose_l1_penalty,interpolated_height_l1_penalty,interpolated_height_target,bilateral_symmetry_penalty,_multistage_target_pose,_multistage_target_height,multistage_pose_target_match,multistage_pose_l1_penalty,multistage_height_target,multistage_height_l1_penalty
from mjlab_microduck.tasks.mdp import pose_target_match,pose_l1_penalty,height_target_gaussian,height_l1_penalty,trunk_vertical_accel_penalty,trunk_downward_velocity_penalty,seated_stillness,upright_while_tall,phase_pose_blend,kick_pose_target,_kick_pose_error,kick_pose_track,kick_pose_track_l1,kick_engagement,com_over_support_foot,_phase_pose_error,phase_pose_track,phase_pose_track_l1,phase_pose_match,ground_pick_return_pose,ground_pick_return_upright
from mjlab_microduck.tasks.mdp import phase_rise_gate,_gp_phase,mouth_ground_proximity_phased,mouth_perpendicular_phased,ground_pick_return_pose_phased,ground_pick_return_upright_phased,neck_vel_descent_penalty,sample_mouth_payload,apply_mouth_payload_force
# DR随机事件  和  课程
from mjlab_microduck.tasks.mdp import randomize_delayed_actuator_gains,expand_bam_friction_fields,randomize_bam_friction,randomize_mass_and_inertia,standing_envs_curriculum,velocity_tracking_std_curriculum,push_curriculum,wheel_friction_curriculum,reward_weight,com_range_curriculum,slope_move_masks,terrain_levels_slope,velocity_command_ranges_curriculum,projected_gravity,_imu_misalignment_quat,projected_gravity_imu_misaligned
from mjlab_microduck.tasks.mdp import base_ang_vel_imu_misaligned,raw_accelerometer,randomize_imu_orientation,standing_phase,air_time_adaptive,stillness_at_zero_command,joint_vel_l2_when_standing,foot_step_penalty_when_standing,recovery_stepping_reward,adaptive_pose_weight,randomize_base_orientation,set_face_down_orientation,set_random_prone_orientation
from mjlab_microduck.tasks.mdp import set_random_ground_state,set_random_crouch_state,randomize_servo_joints_uniform,maybe_set_random_prone_orientation,_uniform_random_quat,event_param_curriculum,face_down_prob_curriculum
# 导入类
from mjlab_microduck.tasks.mdp import VelocityCommandCommandOnly,VelocityCommandCommandOnlyCfg,RelativeHeadingVelocityCommand,RelativeHeadingVelocityCommandCfg,GroundPickPhaseCommand,GroundPickPhaseCommandCfg,UniformPoseCommand
# 
from mjlab_microduck.tasks.mdp import heading_tracking_reward,skating_air_time_reward,_forward_progress_gate,single_support_reward,glide_reward,leg_symmetry_reward,grounded_reward,gait_symmetry_penalty,heading_hold_reward,action_over_limit_penalty,forward_lean_reward
from mjlab_microduck.tasks.mdp import UniformPoseCommandCfg
# 以下的可能是dataclass 所以使用*
from mjlab_microduck.tasks.mdp import *
