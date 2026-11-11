"""Headless recorder for mjlab `play`: render with mujoco_warp (GPU), no OpenGL.

Why: on this box `--video True` dies in `mujoco.Renderer` (`gladLoadGL error`,
no usable OpenGL context), and CUDA graphs are off (no CUDA memory pool), so the
sim itself only runs at ~0.28x realtime. A GPU camera sensor renders frames
without any GL; the mp4 is timestamped at 1/step_dt = 50 fps, so playback is
real-time even though recording is slow.

Usage (from the repo root):
  .venv\\Scripts\\python.exe mycode\\play_record_warp.py Mjlab-Shimmy-Flat-MicroDuck ^
      --checkpoint logs\\rsl_rl\\shimmy\\2026-11-11_15-19-38_shimmy\\model_4500.pt ^
      --frames 500 --out mycode\\shimmy.mp4

Options: --width --height --fovy --cam-pos x,y,z --cam-target x,y,z --device
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import mjlab.tasks  # noqa: F401,E402
import mjlab_microduck.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.sensor import CameraSensorCfg  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

CAM_NAME = "rec_cam"


def _look_at_quat(mj_model: mujoco.MjModel, pos, target) -> tuple[float, ...]:
    """Quat (w,x,y,z) that makes the *existing* camera look from pos at target.

    MuJoCo's camera axis convention is read from the model itself via
    ``mjv_updateCamera`` (no GL needed), so this does not hardcode +x/-z.
    """
    cam_id = mj_model.camera(CAM_NAME).id
    data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, data)
    scene = mujoco.MjvScene(mj_model, maxgeom=1)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = cam_id
    mujoco.mjv_updateCamera(mj_model, data, cam, scene)

    f0 = np.array(scene.camera[0].forward, dtype=float)
    u0 = np.array(scene.camera[0].up, dtype=float)

    def basis(fwd, up):
        fwd = fwd / np.linalg.norm(fwd)
        side = np.cross(up, fwd)
        side /= np.linalg.norm(side)
        up = np.cross(fwd, side)
        return np.stack([fwd, up, side], axis=1)  # columns

    desired_f = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    b0 = basis(f0, u0)
    b1 = basis(desired_f, np.array([0.0, 0.0, 1.0]))
    rot = b1 @ b0.T  # world <- camera

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rot.flatten()))
    return tuple(float(x) for x in quat)


def build_env(task, device, cam_pos, cam_target, width, height, fovy, quat=None,
              push=False):
    """Build the env with a camera sensor; two passes if quat must be derived."""
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 1
    if not push:
        # Random shoves (play default: +/-0.15 m/s every 3-6 s) push the robot
        # out of frame and make a demo video look sloppy.
        cfg.events.pop("push_robot", None)
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (
        CameraSensorCfg(
            name=CAM_NAME,
            pos=cam_pos,
            quat=quat or (1.0, 0.0, 0.0, 0.0),
            fovy=fovy,
            width=width,
            height=height,
            data_types=("rgb",),
            use_textures=True,
            use_shadows=False,
        ),
    )
    return cfg, ManagerBasedRlEnv(cfg=cfg, device=device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--out", default="mycode/play_record_warp.mp4")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fovy", type=float, default=40.0)
    ap.add_argument("--cam-pos", default="0.34,-0.34,0.18",
                    help="camera offset from the robot root (m)")
    ap.add_argument("--cam-target", default="0.0,0.0,0.02",
                    help="look-at offset from the robot root (m)")
    ap.add_argument("--no-follow", action="store_true",
                    help="keep the camera fixed instead of following the robot")
    ap.add_argument("--push", action="store_true",
                    help="keep play's random push_robot events")
    ap.add_argument("--first-frame", default="mycode/play_record_warp_frame0.png")
    args = ap.parse_args()

    cam_pos_off = tuple(float(v) for v in args.cam_pos.split(","))
    cam_target_off = tuple(float(v) for v in args.cam_target.split(","))

    # Pass 1: identity quat -> learn the axis convention, and read where the
    # robot actually spawns (DR/reset can move it off the world origin, so the
    # camera offsets are applied relative to the robot, not to the world).
    _, probe_env = build_env(
        args.task, args.device, cam_pos_off, cam_target_off,
        args.width, args.height, args.fovy, push=args.push,
    )
    probe_env.reset()
    root = probe_env.sim.data.qpos[0, :3].detach().to("cpu").numpy().astype(float)
    cam_pos = tuple(root + cam_pos_off)
    cam_target = tuple(root + cam_target_off)
    quat = _look_at_quat(probe_env.sim.mj_model, cam_pos, cam_target)
    probe_env.close()
    print(f"[rec] robot root={root.round(3)} -> camera pos="
          f"{tuple(round(v, 3) for v in cam_pos)} "
          f"target={tuple(round(v, 3) for v in cam_target)} "
          f"quat={tuple(round(v, 3) for v in quat)}")

    # Pass 2: the real env, with the camera actually aimed at the robot.
    cfg, env = build_env(
        args.task, args.device, cam_pos, cam_target,
        args.width, args.height, args.fovy, quat=quat, push=args.push,
    )
    step_dt = env.step_dt
    fps = 1.0 / step_dt
    print(f"[rec] step_dt={step_dt:.3f}s -> video fps={fps:.1f}; "
          f"{args.frames} frames = {args.frames / fps:.1f}s of video")

    agent_cfg = load_rl_cfg(args.task)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(venv, asdict(agent_cfg), device=args.device)
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
                map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    cam_sensor = env.scene.sensors[CAM_NAME]
    cam_id = cam_sensor.camera_idx
    follow = not args.no_follow
    if follow:
        # Keep the framing glued to the robot: the camera is a worldbody camera,
        # so re-write its model position each step and let mj_forward reproject.
        cam_pos_field = env.sim.model.cam_pos
        off = torch.tensor(cam_pos_off, device=args.device, dtype=torch.float32)
    frames = []
    obs, _ = venv.reset()
    with torch.no_grad():
        for i in range(args.frames):
            if follow:
                cam_pos_field[cam_id] = env.sim.data.qpos[0, :3] + off
            obs, _, _, _ = venv.step(policy(obs))
            rgb = cam_sensor.data.rgb[0]
            frame = rgb.detach().to("cpu").numpy()
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            frames.append(frame)
            if i % 50 == 0:
                print(f"[rec] frame {i}/{args.frames}", flush=True)

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # Write video without piping: dump PNGs, then let ffmpeg read the folder.
    # (mediapy's writer feeds ffmpeg through stdin/stdout pipes, which some
    # sandboxed/restricted environments refuse; file-based input always works.)
    import subprocess

    import imageio_ffmpeg
    from PIL import Image

    tmpdir = out + "_frames"
    os.makedirs(tmpdir, exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(os.path.join(tmpdir, f"{i:05d}.png"))

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    log = os.path.join(tmpdir, "ffmpeg.log")
    with open(log, "w") as logf:
        subprocess.run(
            [exe, "-y", "-loglevel", "error", "-framerate", f"{fps:g}",
             "-i", os.path.join(tmpdir, "%05d.png"),
             "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out],
            check=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=logf,
        )
    print(f"[rec] wrote {out} ({len(frames)} frames @ {fps:.1f} fps)")

    if args.first_frame:
        Image.fromarray(frames[len(frames) // 2]).save(
            os.path.abspath(args.first_frame)
        )
        print(f"[rec] wrote mid frame {os.path.abspath(args.first_frame)}")

    for f in os.listdir(tmpdir):
        os.remove(os.path.join(tmpdir, f))
    os.rmdir(tmpdir)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
