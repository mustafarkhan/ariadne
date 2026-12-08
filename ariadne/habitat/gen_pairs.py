"""Generate AnySensorVO training pairs in Habitat-Sim scenes (Gibson / HM3D), PointNav-VO style,
but with continuous motion at UGV camera height instead of discrete actions.

    python -m ariadne.habitat.gen_pairs --scenes /data/hm3d/train --n 200000 --out data/habitat_train.npz

Requires habitat-sim (conda install habitat-sim -c conda-forge -c aihabitat) and scene datasets,
which are free for research but have their own licences. NOT exercised in CI: this container has
no habitat-sim. Output format matches ariadne.vo.data.synth_pairs (thermal absent: zeros + the model's
modality mask handles it, because 'thermal' keys are simply left out of the batch).
"""

from __future__ import annotations

import argparse
import glob
import math

import numpy as np

from ..vo.data import MotionModel


def make_sim(scene: str, h: int, w: int, hfov_deg: float, cam_height: float):
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene
    sensors = []
    for uuid, kind in (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)):
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type, s.resolution = uuid, kind, [h, w]
        s.position = [0.0, cam_height, 0.0]
        s.hfov = hfov_deg
        sensors.append(s)
    agent = habitat_sim.agent.AgentConfiguration(sensor_specifications=sensors)
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent]))


def _state(sim, x, z, yaw):
    """Habitat: y up, agent looks along -z. Planar pose (x fwd, y left) -> Habitat (x right, z back)."""
    import habitat_sim
    import quaternion  # noqa: F401  (numpy-quaternion, shipped with habitat-sim)

    st = habitat_sim.AgentState()
    st.position = np.array([x, sim.pathfinder.snap_point([x, 0, z])[1], z])
    st.rotation = np.quaternion(math.cos(yaw / 2), 0, math.sin(yaw / 2), 0)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True, help="folder with .glb scenes")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--per-scene", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cam-height", type=float, default=0.6)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    motion = MotionModel()
    scenes = sorted(glob.glob(f"{a.scenes}/**/*.glb", recursive=True))
    keys = ("rgb_prev", "rgb_cur", "depth_prev", "depth_cur", "delta", "prior", "condition")
    out = {k: [] for k in keys}
    for scene in scenes:
        if len(out["delta"]) >= a.n:
            break
        sim = make_sim(scene, 48, 64, 68.75, a.cam_height)  # 1.2 rad hfov, as the TREC-SAR mast camera
        agent = sim.initialize_agent(0)
        for _ in range(a.per_scene):
            p = sim.pathfinder.get_random_navigable_point()
            yaw = rng.uniform(-math.pi, math.pi)
            d = motion.sample_delta(rng)
            # planar delta in the agent frame -> Habitat world (agent forward = -z rotated by yaw)
            fx, fz = -math.sin(yaw), -math.cos(yaw)
            rx, rz = math.cos(yaw), -math.sin(yaw)
            q = (p[0] + d[0] * fx - d[1] * rx, p[2] + d[0] * fz - d[1] * rz)
            if not sim.pathfinder.is_navigable([q[0], p[1], q[1]]):
                continue
            obs = []
            for (x, z, th) in ((p[0], p[2], yaw), (q[0], q[1], yaw + d[2])):
                agent.set_state(_state(sim, x, z, th))
                o = sim.get_sensor_observations()
                obs.append(o)
            for s, o in zip(("prev", "cur"), obs):
                out[f"rgb_{s}"].append(o["rgb"][..., :3].transpose(2, 0, 1).astype(np.uint8))
                out[f"depth_{s}"].append(o["depth"][None].astype(np.float16))
            out["delta"].append(d.astype(np.float32))
            out["prior"].append(motion.prior(d, rng))
            out["condition"].append(0)
        sim.close()
    np.savez(a.out, **{k: np.stack(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
