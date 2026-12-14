"""Run a checkpoint-free nominal grasp and verify/render the actual simulation.

This is a basic tabletop simulation check, not a recovery-policy evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np

from envs.simulation.grasp_sim import GraspSim
from envs.simulation.yaml_config import load_yaml, merge_sim_config
from visualization.camera import mjv_camera_from_preset


def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    cfg = merge_sim_config(load_yaml(ROOT / "config/simulation/nominal.yaml"))
    sim = GraspSim(cfg)
    sim.reset()
    camera = mjv_camera_from_preset({
        "lookat": [0.35, 0, 0.55], "distance": 2.0,
        "azimuth": 135, "elevation": -25,
    })
    phases = []
    positions = []
    qpos = []
    dt = float(sim.model.opt.timestep)
    nsteps = round(12.0 / dt)
    stride = round(1.0 / (25 * dt))
    frames = 0
    with mujoco.Renderer(sim.model, height=480, width=640) as renderer:
        with imageio.get_writer(str(output / "nominal_grasp.mp4"), fps=25) as writer:
            for step in range(nsteps):
                sim.physics_step()
                sim.maybe_capture_reference()
                if not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all():
                    raise RuntimeError("Non-finite physics state")
                if not phases or phases[-1] != sim.fsm.phase:
                    phases.append(sim.fsm.phase)
                if step % stride == 0:
                    positions.append(sim.data.xpos[sim.ids.object_body].copy())
                    qpos.append(sim.data.qpos.copy())
                    renderer.update_scene(sim.data, camera=camera)
                    frame = renderer.render()
                    writer.append_data(frame)
                    frames += 1
                    if step == 0:
                        imageio.imwrite(output / "start.png", frame)
            renderer.update_scene(sim.data, camera=camera)
            imageio.imwrite(output / "final.png", renderer.render())
    report = {
        "scope": "nominal tabletop grasp, no disturbance, no trained policy",
        "mujoco": mujoco.__version__, "seconds": float(sim.data.time),
        "physics_steps": nsteps, "frames": frames, "phases": phases,
        "nominal_controller_success": bool(sim.fsm.success),
        "object_start_z": float(positions[0][2]),
        "object_final_z": float(sim.data.xpos[sim.ids.object_body][2]),
        "joint_motion_max": float(np.max(np.abs(np.asarray(qpos) - qpos[0]))),
    }
    np.savez_compressed(output / "trajectory.npz", qpos=qpos, object_positions=positions)
    (output / "simulation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert phases == ["approach", "descend", "close", "lift"], report
    assert report["nominal_controller_success"], report
    assert report["object_final_z"] - report["object_start_z"] > 0.08, report
    assert report["joint_motion_max"] > 0.01, report
    reader = imageio.get_reader(str(output / "nominal_grasp.mp4"))
    try:
        assert reader.count_frames() == frames
        assert reader.get_data(frames - 1).shape == (480, 640, 3)
    finally:
        reader.close()
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/local_simulation_smoke")
    run(parser.parse_args().output)
