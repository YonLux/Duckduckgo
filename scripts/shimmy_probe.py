#!/usr/bin/env python3
"""Shimmy probe — measure the standing height and confirm the roll sign.

Two checks, both kinematic (gravity off), because the XML position actuators
are only a 0.96 Nm placeholder while training uses the BAM voltage model — a
gravity-held static stand here would measure the placeholder actuator, not the
robot.

  1. standing height: hold HOME, drop the base until the lowest geom touches
     z=0, print the trunk z. Use it for NOMINAL_HEIGHT.
  2. roll sign: tilt the base by +10 deg about x, print the world roll and
     projected_gravity_b[1]. This is the exact quantity shimmy_track_by_phase
     reads, so it settles the "positive roll = left or right?" question.

Usage:
  uv run python scripts/shimmy_probe.py
"""

import math
import re

import mujoco

import mjlab_microduck.tasks  # noqa: F401  (registers tasks; fixes import order)
from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_ground_pick_spec


def home_value(joint_name: str) -> float:
    for pattern, val in HOME_FRAME.joint_pos.items():
        if re.search(pattern, joint_name):
            return float(val)
    return 0.0


def build_model():
    spec = get_ground_pick_spec()
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    model = spec.compile()
    return model


def reset_home(model, data):
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for a in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or ""
        data.ctrl[a] = home_value(name)


def lowest_geom_z(model, data, skip_floor=True):
    """True lowest point: mesh vertices when available, bounding sphere else."""
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    zs = []
    for g in range(model.ngeom):
        if skip_floor and g == floor_id:
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            adr = model.mesh_vertadr[mid]
            num = model.mesh_vertnum[mid]
            local = model.mesh_vert[adr:adr + num]          # (n, 3)
            rot = data.geom_xmat[g].reshape(3, 3)
            world = local @ rot.T + data.geom_xpos[g]
            zs.append(float(world[:, 2].min()))
        else:
            zs.append(float(data.geom_xpos[g, 2] - model.geom_rbound[g]))
    return min(zs)


def trunk_roll_deg(data, trunk_id):
    qw, qx, qy, qz = data.qpos[3:7]
    return math.degrees(
        math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    )


def projected_g_b_y(model, data, trunk_id):
    # g_b = R^T * (0, 0, -1); the y component is -R[2, 1] (= -xmat[7]).
    return -float(data.xmat[trunk_id, 7])


def main() -> None:
    model = build_model()
    data = mujoco.MjData(model)
    trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")

    print("=== Shimmy probe: standing height (kinematic, HOME pose) ===")
    reset_home(model, data)
    mujoco.mj_forward(model, data)
    zmin = lowest_geom_z(model, data)
    data.qpos[2] -= zmin
    mujoco.mj_forward(model, data)
    z = float(data.qpos[2])
    print(f"  trunk z with soles on the floor : {z:.4f} m")
    print(f"  repo kinematic reference        : 0.1172 m")
    print(f"  task-standard reward target     : 0.1150 m")
    print("  -> start with NOMINAL_HEIGHT = 0.115; refine from a rollout\n"
          "     (infer_policy.py --save-csv) if the z term never pays.\n")

    print("=== Shimmy probe: roll sign (kinematic, base tilted) ===")
    for deg in (+10.0, -10.0):
        reset_home(model, data)
        half = math.radians(deg) / 2.0
        data.qpos[3:7] = [math.cos(half), math.sin(half), 0.0, 0.0]  # roll about +x
        mujoco.mj_forward(model, data)
        roll = trunk_roll_deg(data, trunk_id)
        g_y = projected_g_b_y(model, data, trunk_id)
        print(f"  base roll {deg:+5.1f} deg -> world roll {roll:+5.2f} deg, "
              f"projected_g_b[1]={g_y:+.4f}")

    print(
        "\nConvention: world roll > 0 raises the LEFT side (trunk leans RIGHT),\n"
        "and projected_g_b[1] = -sin(world_roll). The reward flips that sign, so\n"
        "a NEGATIVE roll keyframe means 'lean left'. The loop's keyframes live in\n"
        "SHIMMY_KEYFRAMES (microduck_shimmy_env_cfg.py). If the video shows the\n"
        "mirror image, flip the sign of the roll column in those keyframes."
    )


if __name__ == "__main__":
    main()