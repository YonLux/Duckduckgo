"""Throwaway benchmark: what makes one env.step() cheaper?

Usage:
  python mycode/bench_env_step.py <TASK_ID> [num_envs] [device] [flags]
Flags (viewing-only experiments):
  --iter N        cfg.sim.mujoco.iterations
  --ls N          cfg.sim.mujoco.ls_iterations
  --ts T          cfg.sim.mujoco.timestep   (s)
  --dec D         cfg.decimation
  --no-reward     drop reward terms
  --no-curric     drop curriculum terms
"""

import os
import sys
import time

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import torch  # noqa: E402

import mjlab.tasks  # noqa: F401,E402
import mjlab_microduck.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import list_tasks, load_env_cfg  # noqa: E402


def bench(label, fn, n=80, warmup=20):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n * 1e3
    print(f"  {label:<36s} {dt:9.3f} ms")
    return dt


def main():
    argv = sys.argv[1:]
    if not argv:
        for t in sorted(list_tasks()):
            print(" ", t)
        return
    task = argv[0]
    num_envs = int(argv[1]) if len(argv) > 1 else 1
    device = argv[2] if len(argv) > 2 else "cuda:0"

    def get(flag, default=None):
        if flag in argv:
            return argv[argv.index(flag) + 1]
        return default

    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = num_envs
    if get("--iter") is not None:
        cfg.sim.mujoco.iterations = int(get("--iter"))
    if get("--ls") is not None:
        cfg.sim.mujoco.ls_iterations = int(get("--ls"))
    if get("--ts") is not None:
        cfg.sim.mujoco.timestep = float(get("--ts"))
    if get("--dec") is not None:
        cfg.decimation = int(get("--dec"))
    if "--no-reward" in argv:
        cfg.rewards = {}
    if "--no-curric" in argv:
        cfg.curriculum = {}

    t0 = time.perf_counter()
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    build = time.perf_counter() - t0
    env.extras.setdefault("log", {})

    step_dt = env.step_dt
    print(f"\n=== {task} envs={num_envs} dev={device} "
          f"iters={cfg.sim.mujoco.iterations} ls={cfg.sim.mujoco.ls_iterations} "
          f"ts={cfg.sim.mujoco.timestep} dec={cfg.decimation} "
          f"rewards={len(env.reward_manager.active_terms)} "
          f"curric={len(env.curriculum_manager.active_terms)} "
          f"build={build:.1f}s")

    actions = torch.zeros(num_envs, 14, device=device)
    total = bench("env.step TOTAL", lambda: env.step(actions), n=60, warmup=10)
    bench("sim.step (1 substep)", env.sim.step)
    bench("sim.forward", env.sim.forward)
    if "interval" in env.event_manager.available_modes:
        bench("events interval", lambda: env.event_manager.apply(
            mode="interval", dt=step_dt))

    sps = 1000.0 / total
    print(f"  => {total:6.2f} ms/step ({sps:5.1f} steps/s) -> "
          f"realtime ceiling {sps * step_dt:.2f}x   "
          f"[cuda_graph={getattr(env.sim, 'use_cuda_graph', '?')}]")
    env.close()


if __name__ == "__main__":
    main()
