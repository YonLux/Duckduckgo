"""play + viser 的启动包装：去推力 / 纯站立 / 恒定速度指令 / 录视频。

为什么需要它：mjlab 的 `play` 没有关闭事件的命令行开关，env cfg 是在
`run_play` 内部用 `load_env_cfg(task_id, play=play)` 现取的，所以只能在这一层拦，
然后再交回原来的 `play`。viser 查看器（浏览器渲染、服务器上可用）照常工作。

用法（在仓库根目录）：

    uv run --no-sync python mycode/play_nopush.py Mjlab-Velocity-Flat-MicroDuck \
        --checkpoint-file logs/rsl_rl/velocity/2026-11-01_21-20-00_velocity/model_4999.pt \
        --viewer viser --num-envs 1 --stand --video True --video-length 500

自有开关（脚本会从 argv 里摘掉，其余参数原样传给 play）：

    （默认）            去掉 push_robot（play 默认每 0.5–1 s 给 ±0.3 m/s 的推力）
    --keep-push         保留推力（等于直接跑 play）
    --no-dr             同时关掉域随机化：CoM / 头部 CoM / 质量惯性 / 关节摩擦 /
                        编码器偏置 / 脚摩擦 / BAM 摩擦 / 初始姿态
    --stand             100% 走 standing 桶 → twist 指令恒为 0（纯站立测试）
    --cmd VX,VY,WZ      恒定速度/转向指令（如 --cmd 0.2,0,0），并把 standing /
                        forward / turn-in-place 三个桶全部取消
    --freeze-head       head_pose 指令恒为 0（play 下本来只有 ±0.05 rad，保险项）
    --keep-open         录完视频后**不**退出，继续挂着 viewer。默认行为是：
                        一旦检测到 `--video True`，就跑满 --video-length 帧后自动
                        关闭 viewer、保存 mp4 并退出进程（无需手动 Ctrl+C）。

录视频（用 play 自带的 --video，不要自己另写）：
    --video True --video-length N
                               mjlab 的 tyro 配了 tyro.conf.FlagConversionOff，所以
                               **bool 必须显式写 True/False**：裸 `--video` 会把下一个
                               token 当成它的值（报 "invalid choice '--video-length'"）。
                               N 是**帧数**，也就是 env.step 次数；本任务 50 Hz，
                               所以 10 s = 500 帧。fps = 1/step_dt = 50，
                               视频时长 = N/50 秒。
    视频落在 <checkpoint 所在目录>/videos/play/ 下，文件名带本脚本自动加的标签
    （rl-video-stand-step-0.mp4 / rl-video-cmd_0.2_0_0-step-0.mp4），所以站立和
    速度追踪两个视频不会互相覆盖。

注意：reward 权重、观测噪声、IMU 失准（obs 函数参数）不在本脚本处理范围内。
"""

from __future__ import annotations

import sys
from pathlib import Path

import mjlab.tasks  # noqa: F401  触发 mjlab.tasks 与 mjlab_microduck 的任务注册
import mjlab.scripts.play as play_mod

# 本脚本自己的开关（会被从 argv 里摘掉，不能传给 tyro）。
_MY_FLAGS = ("--keep-push", "--no-dr", "--stand", "--freeze-head", "--keep-open")

# 域随机化事件名（velocity env 里真实存在的那些，见 microduck_velocity_env_cfg.py）。
_DR_EVENTS = (
    "randomize_com",
    "randomize_head_com",
    "randomize_motor_gains",
    "randomize_mass_inertia",
    "randomize_joint_friction",
    "randomize_joint_damping",
    "randomize_armature",
    "randomize_base_orientation",
    "randomize_bam_friction",
    "encoder_bias",
    "foot_friction",
)

# 冻结姿态命令时，必须同时摘掉的 curriculum（否则每次 reset 会把 ranges 写回）。
_FREEZE_POSE_COMMANDS = (
    ("head_pose", "--freeze-head", "head_pose_range"),
)

_VIDEO_TAG = "play"  # 由 _main() 覆盖，用于给录好的 mp4 命名

# 非 None 时，给 BaseViewer.run(num_steps=...) 传值，跑满这么多控制步就退出。
_EXIT_STEPS: int | None = None


def _scan_video_args(argv: list[str]) -> tuple[bool, int]:
    """从 play 的 argv 里预读 `--video` 与 `--video-length`（tyro 稍后才解析）。"""
    video = False
    length = 200  # PlayConfig.video_length 的默认值
    for i, a in enumerate(argv):
        val: str | None = None
        if a == "--video" and i + 1 < len(argv):
            val = argv[i + 1]
        elif a.startswith("--video="):
            val = a.split("=", 1)[1]
        if val is not None:
            video = val.strip().lower() in ("true", "1", "yes")
        if a == "--video-length" and i + 1 < len(argv):
            length = int(argv[i + 1])
        elif a.startswith("--video-length="):
            length = int(a.split("=", 1)[1])
    return video, length


# 从聊天窗口/Word/浏览器复制命令时，ASCII 双连字符 `--` 常被"智能破折号"排版成
# en dash(–) / em dash(—)，Minus sign(−) 或全角连字符(－)，tyro 会认不出来并报
# "Unrecognized options: –stand"。这里把所有长得像 '-' 的字符统一成 ASCII '-'。
_DASH_TABLE = str.maketrans(
    {
        "\u2010": "-",  # HYPHEN
        "\u2011": "-",  # NON-BREAKING HYPHEN
        "\u2012": "-",  # FIGURE DASH
        "\u2013": "-",  # EN DASH  ← 最常见的元凶
        "\u2014": "-",  # EM DASH
        "\u2015": "-",  # HORIZONTAL BAR
        "\u2212": "-",  # MINUS SIGN
        "\uff0d": "-",  # FULLWIDTH HYPHEN-MINUS
        "\u2018": "'",
        "\u2019": "'",  # 智能单引号
        "\u201c": '"',
        "\u201d": '"',  # 智能双引号
    }
)


def _normalize_argv(argv: list[str]) -> list[str]:
    """把粘贴导致的排版字符还原成 ASCII，避免 tyro 认不出参数名。"""
    out: list[str] = []
    for a in argv:
        norm = a.translate(_DASH_TABLE)
        if norm != a:
            print("[play_nopush] 已修正参数里的排版字符: %r -> %r" % (a, norm))
        out.append(norm)
    return out


def _split_my_args(argv: list[str]) -> tuple[set[str], str | None, list[str]]:
    """把本脚本的开关从 argv 里摘出来。返回 (given, cmd_text, play_argv)。"""
    given: set[str] = set()
    cmd: str | None = None
    out: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--cmd":
            if i + 1 >= len(argv):
                raise SystemExit("--cmd 需要一个值，例如 --cmd 0.2,0,0")
            cmd = argv[i + 1]
            i += 2
            continue
        if a.startswith("--cmd="):
            cmd = a.split("=", 1)[1]
            i += 1
            continue
        if a in _MY_FLAGS:
            given.add(a)
            i += 1
            continue
        out.append(a)
        i += 1
    return given, cmd, out


def _parse_cmd(text: str) -> tuple[float, float, float]:
    parts = [p for p in text.replace(";", ",").split(",") if p.strip()]
    if not 1 <= len(parts) <= 3:
        raise SystemExit(f"--cmd 需要 1–3 个数 (vx,vy,wz)，收到: {text!r}")
    vals = [float(p) for p in parts] + [0.0] * (3 - len(parts))
    return vals[0], vals[1], vals[2]


def _checkpoint_dir(argv: list[str]) -> Path | None:
    for i, a in enumerate(argv):
        if a == "--checkpoint-file" and i + 1 < len(argv):
            return Path(argv[i + 1]).resolve().parent
        if a.startswith("--checkpoint-file="):
            return Path(a.split("=", 1)[1]).resolve().parent
    return None


def _main() -> None:
    global _VIDEO_TAG

    given, cmd_text, play_argv = _split_my_args(list(sys.argv))
    sys.argv = play_argv

    if "--stand" in given and cmd_text is not None:
        raise SystemExit("--stand 与 --cmd 互斥")

    cmd: tuple[float, float, float] | None = None
    if cmd_text is not None:
        cmd = _parse_cmd(cmd_text)

    if "--stand" in given:
        _VIDEO_TAG = "stand"
    elif cmd is not None:
        _VIDEO_TAG = "cmd_" + "_".join(f"{v:g}" for v in cmd)
    elif "--no-dr" in given:
        _VIDEO_TAG = "nopush_nodr"
    else:
        _VIDEO_TAG = "nopush"

    orig_load_env_cfg = play_mod.load_env_cfg

    def patched_load_env_cfg(task_id: str, play: bool = False):
        cfg = orig_load_env_cfg(task_id, play=play)
        disabled: list[str] = []

        # 1) 推力：默认去掉。
        if "--keep-push" not in given:
            if cfg.events.pop("push_robot", None) is not None:
                disabled.append("push_robot")

        # 2) 域随机化（可选）。
        if "--no-dr" in given:
            for name in _DR_EVENTS:
                if cfg.events.pop(name, None) is not None:
                    disabled.append(name)

        # 3) 冻结姿态命令（可选）。
        for cmd_name, flag, curriculum_name in _FREEZE_POSE_COMMANDS:
            if flag in given and cmd_name in cfg.commands:
                term = cfg.commands[cmd_name]
                term.ranges = tuple((0.0, 0.0) for _ in term.ranges)
                term.zero_command_prob = 1.0
                cfg.curriculum.pop(curriculum_name, None)
                disabled.append(f"{cmd_name}=0")

        # 4) 纯站立（可选）：让 100% 的 env 落在 "standing" 桶里。
        #    不要归零 ranges —— 命令每步会被 _update_command() 对 standing env 清零，
        #    而 create_gui() 用 ranges 最大值当 viser 滑块上限（min 固定 0.1），
        #    归零会让 add_slider 的 `assert max >= value >= min` 失败。
        if "--stand" in given and "twist" in cfg.commands:
            tw = cfg.commands["twist"]
            tw.rel_standing_envs = 1.0
            tw.rel_forward_envs = 0.0
            tw.rel_turn_in_place_envs = 0.0
            cfg.curriculum.pop("standing_envs", None)
            disabled.append("twist=all standing")

        # 5) 恒定指令（可选）：三个 range 都钉死成同一个值 → 每次 resample 都是常量。
        #    这里允许把 ang_vel_z 钉成 0（`--cmd 0.2,0,0` 就是直走），所以必须把
        #    twist 的 GUI 关掉，否则 0 会让 slider 的 min/max 断言失败。
        if cmd is not None and "twist" in cfg.commands:
            vx, vy, wz = cmd
            tw = cfg.commands["twist"]
            tw.ranges.lin_vel_x = (vx, vx)
            tw.ranges.lin_vel_y = (vy, vy)
            tw.ranges.ang_vel_z = (wz, wz)
            tw.rel_standing_envs = 0.0
            tw.rel_forward_envs = 0.0
            tw.rel_turn_in_place_envs = 0.0
            cfg.curriculum.pop("standing_envs", None)

            from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

            UniformVelocityCommand.create_gui = lambda self, *a, **kw: None
            disabled.append(f"twist=const({vx:g},{vy:g},{wz:g}) + twist GUI off")

        print(
            "[play_nopush] task=%s play=%s | tag=%s | disabled: %s"
            % (
                task_id,
                play,
                _VIDEO_TAG,
                ", ".join(disabled) if disabled else "(none)",
            )
        )
        return cfg

    play_mod.load_env_cfg = patched_load_env_cfg

    # 给录好的视频加标签，避免站立/速度两个视频都叫 rl-video-step-0.mp4 互相覆盖。
    _BaseVideoRecorder = play_mod.VideoRecorder

    class _TaggedVideoRecorder(_BaseVideoRecorder):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("name_prefix", f"rl-video-{_VIDEO_TAG}")
            super().__init__(*args, **kwargs)

    play_mod.VideoRecorder = _TaggedVideoRecorder

    # 录完就收工：给 viewer.run 传 num_steps（BaseViewer.run 支持步数上限），
    # 跑满后 run() 返回 → close() 关掉 viser → run_play 调 env.close() 收尾 mp4 → 进程退出。
    global _EXIT_STEPS
    video_on, video_len = _scan_video_args(play_argv)
    if video_on and "--keep-open" not in given:
        _EXIT_STEPS = video_len
        print(
            "[play_nopush] auto-exit: 录满 %d 帧 (约 %.1f s 仿真) 后自动退出"
            % (video_len, video_len * 0.02)
        )

    _BaseViewer = play_mod.ViserPlayViewer

    class _AutoExitViewer(_BaseViewer):  # type: ignore[misc, valid-type]
        def run(self, num_steps=None, catch_sigint=True):
            if num_steps is None:
                num_steps = _EXIT_STEPS
            return super().run(num_steps=num_steps, catch_sigint=catch_sigint)

    play_mod.ViserPlayViewer = _AutoExitViewer

    log_dir = _checkpoint_dir(play_argv)

    try:
        play_mod.main()
    finally:
        if log_dir is not None:
            vdir = log_dir / "videos" / "play"
            if vdir.is_dir():
                mp4s = sorted(vdir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
                if mp4s:
                    print("[play_nopush] 视频目录: %s" % vdir)
                    for p in mp4s[-3:]:
                        print("  - %s (%.1f MB)" % (p.name, p.stat().st_size / 1e6))


if __name__ == "__main__":
    _main()
