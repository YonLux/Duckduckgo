"""Throwaway experiment: can we force-enable CUDA graphs on this Windows box?

mjlab refuses to capture graphs unless warp reports a CUDA memory pool
(``wp.is_mempool_supported(cuda:0)`` is False here on WDDM). This script
patches that check and reports whether capture works, how fast it is, and
whether the simulated state stays sane (no NaNs, robot stays standing).

  python mycode/try_force_graphs.py <TASK_ID> [--graphs]
"""

import os
import sys
import time

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import torch  # noqa: E402

import mjlab.tasks  # noqa: F401,E402
import mjlab_microduck.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.sim.sim import Simulation  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

FORCE = "--graphs" in sys.argv
TASK = [a for a in sys.argv[1:] if not a.startswith("--")]
task = TASK[0] if TASK else "Mjlab-Shimmy-Flat-MicroDuck"

if FORCE:
    Simulation._should_use_cuda_graph = lambda self: True

cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = 1

print(f"task={task} force_graphs={FORCE}")
try:
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
except Exception as e:  # noqa: BLE001
    print(f"BUILD FAILED: {type(e).__name__}: {e}")
    raise SystemExit(1)

sim = env.sim
print("  use_cuda_graph =", sim.use_cuda_graph)
print("  graphs:", {k: getattr(sim, k) is not None
                    for k in ("step_graph", "forward_graph", "reset_graph", "sense_graph")})

env.extras.setdefault("log", {})
env.seed(0)
env.reset()

actions = torch.zeros(1, 14, device="cuda:0")
z0 = float(env.sim.data.qpos[0, 2])
for _ in range(20):
    env.step(actions)
torch.cuda.synchronize()

# Timing.
t0 = time.perf_counter()
N = 60
for _ in range(N):
    env.step(actions)
torch.cuda.synchronize()
ms = (time.perf_counter() - t0) / N * 1e3
sps = 1000.0 / ms

q = env.sim.data.qpos[0].clone()
nan = bool(torch.isnan(q).any() or torch.isnan(env.sim.data.qvel[0]).any())
print(f"  step: {ms:6.2f} ms  ({sps:5.1f} steps/s) -> {sps * env.step_dt:.2f}x realtime")
print(f"  state after {N + 20} steps: qpos_norm={float(q.norm()):.4f} "
      f"root_z={float(q[2]):.4f} (start {z0:.4f})  nan={nan}")
print(f"  qpos finite/plausible: {bool(torch.isfinite(q).all())}")
env.close()
