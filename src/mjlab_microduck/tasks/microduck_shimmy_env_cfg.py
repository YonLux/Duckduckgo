###
#   this part is for shimmy
#
#
###


import math
from copy import deepcopy

ENABLE_SYMMETRY = False

ENABLE_COM_RANDOMIZATION             = True  # 域随机化的作用 域随机化的目的是让策略在仿真中见到更多扰动，从而更好迁移到真实机器人。  
ENABLE_ARMATURE_RANDOMIZATION        = True
ENABLE_VELOCITY_PUSHES               = True
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS                  = True

COM_RANDOMIZATION_RANGE          = 0.003 # 躯干质心随机偏移范围为 ±0.003 m，也就是 ±3 mm。
HEAD_COM_RANDOMIZATION_RANGE     = 0.003 # 头部质心随机偏移范围也是 ±3 mm。   真实机器人装配、电池位置、头部安装误差都会改变质心，因此训练时加入质心扰动。
ENABLE_HEAD_COM_RANDOMIZATION        = True
ENABLE_MASS_INERTIA_RANDOMIZATION    = True
ENABLE_JOINT_FRICTION_RANDOMIZATION  = True
MASS_INERTIA_RANDOMIZATION_RANGE = (0.95, 1.05) # 表示质量/惯量缩放范围为原始值的 95% 到 105%。
JOINT_FRICTION_RANDOMIZATION_RANGE = (0.9, 1.1) # 关节的摩擦随机化
ARMATURE_RANDOMIZATION_RANGE     = (0.9, 1.1)   # Armature 随机化 
VELOCITY_PUSH_INTERVAL_S         = (3.0, 6.0)   # 速度推动扰动
VELOCITY_PUSH_RANGE              = (-0.15, 0.15) # 扰动范围位是-0.15, 0.15
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0 # IMU 安装方向误差最大为 6 度。   IMU 方向随机化
ENCODER_BIAS_RANGE               = (-0.015, 0.015)  # 编码器偏置  ENCODER_BIAS_RANGE = (-0.015, 0.015)


# 完成一次完整“抖肩”循环的时长。一个循环包含 4 段：
#   左上 → 中心偏右 → 左下 → 中心偏右 → 回到左上
# 1.2 s / 4 段 = 每段 0.3 s，接近舞蹈的肩部节奏。
SHIMMY_PERIOD = 1.2

# 关键帧 (相位, 世界 roll 增量 [rad], 高度增量 [m])。
# 约定：world roll > 0 = 左侧抬起 = 躯干向右倾；所以“左上”是负 roll。
# 顺序严格按要求：左上 → 中心偏右 → 左下一点 → 中心偏右 → 左上（循环）。
SHIMMY_KEYFRAMES = (
    (0.00, math.radians(-12), 0.015),   # 先顶到左上（左倾 + 抬高）
    (0.25, math.radians(4),   0.000),   # 拉回到中心偏右
    (0.50, math.radians(-7), -0.010),   # 移到左下一点（左倾 + 下沉）
    (0.75, math.radians(4),   0.000),   # 回到中心偏右
    (1.00, math.radians(-12), 0.015),   # 再顶到左上，循环闭合
)
NOMINAL_HEIGHT = 0.115 # 站立时的目标躯干高度。

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlModelCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import MICRODUCK_GROUND_PICK_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import HEAD_BODY_NAMES
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG



# head_yaw 也必须拉回中立位：头抬起来后，head_yaw 完全自由时策略会把头转
# ~180°（朝后）。head_roll 仍自由（它只驱动下巴，不影响朝向）。
NECK_PATTERN_PITCH_YAW = r"^(neck_pitch|head_pitch|head_yaw)$" 
# 脚底摩擦随机化作用的碰撞体名称。
FOOT_FRICTION_GEOMS = ("left_foot_collision", "right_foot_collision")


def make_microduck_shimmy_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Env for the cyclic trunk shimmy, phase-driven from the ground-pick slot."""

    # 是脚底与地面接触的传感器配置
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",   # 传感器名称  后面奖励项会用它判断脚是否接触地面
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),  # 接触对象
        fields=("found", "force"), # 检测字段
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision_cfg = ContactSensorCfg(  # 自碰撞传感器
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),   # 只记录发生碰撞没有
        reduce="none",
        num_slots=1,
    )

    head_ground_cfg = ContactSensorCfg(  # 头部接触地面传感器 如果不惩罚头部触地，策略可能学会把头撑在地上；
        name="head_ground_contact",
        primary=ContactMatch(mode="subtree", pattern=r"^(neck)$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    ) 

    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": MICRODUCK_GROUND_PICK_ROBOT_CFG}  # here have bugs

    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, head_ground_cfg)   # 传感器设计
    cfg.viewer.body_name = "trunk_base"

    joint_pos_action = cfg.actions["joint_pos"]  # 靠这个输出动作
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0  # 力矩大小不缩放

    keep = {"action_rate_l2"}   # 继承奖励栈 只保留 action_rate_l2，其余全部删掉。 
    # 它的奖励几乎每一条都在跟 shimmy 作对——不清空的话，“站着不动”会成为最优解。
    for name in list(cfg.rewards.keys()):
        if name not in keep:
            del cfg.rewards[name]

    cfg.rewards["action_rate_l2"].weight = -0.1  # 只是一个平滑项

    from mjlab_microduck.tasks import mdp as microduck_mdp
    cfg.rewards["shimmy"] = RewardTermCfg(
        func=microduck_mdp.shimmy_track_by_phase,
        weight=6.0,
        params={
            "command_name": "twist",
            "nominal_height": NOMINAL_HEIGHT,
            # 四段循环：左上 → 中心偏右 → 左下 → 中心偏右 → 左上
            "keyframes": SHIMMY_KEYFRAMES,
            "roll_std": math.radians(6),  # 判定宽度（高斯容差）
            "z_std": 0.012,
        },
    )
    # 有一个RewardTermCfg 是为了留一个统一的接口
    cfg.rewards["trunk_pitch_upright"] = RewardTermCfg(  
        func=microduck_mdp.trunk_pitch_upright,
        weight=2.0,
        params={"std": 0.25},
    )
    # Both feet stay on the floor: no tiptoe/one-foot/hop shortcuts.
    cfg.rewards["feet_grounded"] = RewardTermCfg(
        func=microduck_mdp.feet_grounded_reward,
        weight=1.0,
        params={"sensor_name": "feet_ground_contact"},
    )
    # Keep the soles flat (edge-standing would fake a height change).
    cfg.rewards["feet_flat"] = RewardTermCfg(
        func=microduck_mdp.feet_flat_penalty,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
            "sensor_name": "feet_ground_contact",
        },
    )
    # Stability / sim2real regularisers, all low.
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": "self_collision"},
    )
    # Hard guard against the head-as-third-support exploit: any head/neck-vs-floor
    # force above a small threshold is penalized. Feet_grounded pays for keeping
    # the FEET down; this ensures the head is not what keeps the robot stable.
    cfg.rewards["head_ground_contact"] = RewardTermCfg(
        func=microduck_mdp.body_impact_cost,
        weight=-1.0,
        params={"sensor_name": "head_ground_contact", "threshold": 0.1},
    )
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_action_rate_l2, weight=-0.5
    )
    # 正向的“面朝前”信号：只约束 head_yaw，不影响 pitch/roll。
    cfg.rewards["head_yaw_forward"] = RewardTermCfg(
        func=microduck_mdp.head_yaw_forward,
        weight=1.0,
        params={"std": 0.4},
    )
    # Stronger than spin's -0.2: with no positive head-up term the 280 g head
    # sags under gravity and the policy parks it on the floor.
    cfg.rewards["neck_joint_pos_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_joint_pos_l2,
        weight=-0.5,
        params={"pattern": NECK_PATTERN_PITCH_YAW},
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torques_l2, weight=-1e-3
    )

    # 处理异常时的中断
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan, time_out=False,
    )

    # === EVENTS ===
    # Standalone cfg: the BAM friction fields must be expanded at startup or
    # joint-friction DR is a silent no-op.
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields, mode="startup", # 激活一个事件任务
    )
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history, mode="reset",
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_FRICTION_GEOMS
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # match velocity

    # Standing-only spawn, copied from ball_kick: noisy upright, random yaw,
    # z near equilibrium. Matches the hand-off from the walk/stand policy.
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)

    # 强制机器人每次都以“站立姿态”出生
    cfg.events["set_ground_state"] = EventTermCfg(
        func=microduck_mdp.set_random_ground_state,
        mode="reset",
        params={
            "face_down_prob":   0.0,
            "face_up_prob":     0.0,
            "sitting_prob":     0.0,
            "standing_prob":    1.0,  # 站立出生的概率 = 100%
            "sitting_tilt_max": math.radians(5),
            "standing_z_min":   0.11,
            "standing_z_max":   0.12,
        },
    )

    if ENABLE_VELOCITY_PUSHES:  # 配置了一个周期性外部扰动事件 在训练过程中，每隔一段时间随机“推”一下机器人
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=VELOCITY_PUSH_INTERVAL_S,
            params={
                "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos, mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )
    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos, mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )
    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia, mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )
    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction, mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )
    if ENABLE_ARMATURE_RANDOMIZATION:  # 开启某个事件 在仿真寻训练中
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature, mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    # === OBSERVATIONS (unified 61D layout) ===
    # 精简观测空间，删除对 SHIMMY 任务无用甚至有害的观测项。 
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["critic"].terms["foot_height"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )

    gravity_term_name = "projected_gravity"
    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )
    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0 # 为什么要设计一个延迟步 在 MuJoCo 等物理引擎中，观测是瞬时、同步、零延迟的 但在真实机器人上，从传感器到执行器存在一条漫长的时间链
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64
    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 1  # 固定延迟一步
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.001, n_max=0.001)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:  # imu 方向随机化
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        g = cfg.observations["actor"].terms[gravity_term_name]
        g.func = microduck_mdp.projected_gravity_imu_misaligned
        g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    #  这段代码是观测空间的“净化器”：通过正则过滤 + 深拷贝隔离，确保策略网络只看到“能控制的身体”，不看“仿真用的道具”。这是 Sim2Real 成功的基础卫生工作
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6},
        )

    # === COMMAND: phase (same slot/encoding as ground_pick / spin) ===
    command: UniformVelocityCommandCfg = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    
    #
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(
        **{
            **vars(command),
            "class_type": microduck_mdp.GroundPickPhaseCommand,
            "period": SHIMMY_PERIOD,
            "randomize_phase": False,
        }
    )

    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # === CURRICULUM ===
    del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]
    # 配置一个课程学习策略 在训练过程中逐步增强动作平滑性惩罚的权重。
    # 它的核心设计哲学是 先让策略学会“动起来”，再教它“动得优雅”。如果一开始就施加过强的平滑约束，策略会发现“什么都不做”才是最优解，从而永远学不会 SHIMMY 摇摆动作。
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",  # 平滑约束
            "weight_stages": [
                {"step": 0, "weight": -0.02},
                {"step": 250 * 24, "weight": -0.1},
                {"step": 500 * 24, "weight": -0.2},
            ],
        },
    )
    # 配置了以一个质心（COM）域随机化的课程学习策略 用于在训练过程中逐步增大躯干质心位置的 随机扰动范围。
    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    {"step": 0, "range": 0.003},
                    {"step": 500 * 24, "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},  # 扰动范围±10 mm
                ],
            },
        )
    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    {"step": 0, "range": 0.003},
                    {"step": 500 * 24, "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                ],
            },
        )

    return cfg


MicroduckShimmyRlCfg = RslRlOnPolicyRunnerCfg( # 配置神经网络
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),  # 三层 全连接隐藏层 
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,  # 价值损失系数。1.0 表示策略损失和价值损失等权，不偏向任一方
        use_clipped_value_loss=True,  # 对价值函数也做裁剪，防止单次更新导致 V(s) 剧烈跳变
        clip_param=0.2, # PPO 核心裁剪参数 ε=0.2 保证保守更新
        entropy_coef=0.01, #  熵正则系数，鼓励保持一定探索。0.01 是较小值，因init_std=1.0已提供充足初始探索
        num_learning_epochs=5,  # 每批rollout数据复用5次。平衡样本效率与过拟合风险
        num_mini_batches=4, #  每epoch分4个mini-batch。增大有效batch size稳定梯度估计
        learning_rate=1.0e-3, # 初始学习率0.001，Adam默认值
        schedule="adaptive", # 自适应学习率调度：根据实际KL散度动态调整lr
        gamma=0.99, # 折扣因子。0.99 对应约 100 步的有效视野，适合SHIMMY的0.7s周期
        lam=0.95, # GAE λ 参数。0.95在偏差-方差权衡中偏向低方差，适合高噪声机器人环境
        desired_kl=0.01, # 目标KL散度。若实际KL>0.015 → 降低 lr；KL < 0.005 → 升高 lr
        max_grad_norm=1.0,  # 梯度裁剪阈值，防止梯度爆炸
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="shimmy",
    run_name="shimmy",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=3_000,
)