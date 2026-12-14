"""A held sphere is the task object; the old external impact ball is parked away."""
from pathlib import Path
import xml.etree.ElementTree as ET

from envs.simulation.ground_scene import XML, CYL_R, CYL_M, CYL_HALF
from envs.simulation.ground_sim import make_ground_sim

ROOT=Path(__file__).resolve().parents[2]


def make_sphere_sim(radius=.022, mass=.08):
    return make_held_object_sim("sphere",radius,mass)


def make_cylinder_sim(radius=CYL_R,mass=CYL_M,half_length=CYL_HALF):
    return make_held_object_sim("cylinder",radius,mass,half_length=half_length)


def make_held_object_sim(shape,radius,mass,*,half_length=CYL_HALF,rgba=None):
    if shape not in ("sphere","cylinder"):raise ValueError("unknown held object shape")
    if not .01<=radius<=.035 or mass<=0:
        raise ValueError("invalid grasped object geometry")
    if not .01<=half_length<=.1:raise ValueError("invalid cylinder half length")
    tree=ET.fromstring(XML)
    tree.set("model",f"panda held {shape} drop and rescue")
    tree.find("include").set("file","panda_torque.xml")
    body=tree.find("worldbody/body[@name='object']")
    rest_z=radius if shape=="sphere" else half_length
    body.set("pos",f"0.5 0 {rest_z}")
    geom=body.find("geom")
    geom.set("type",shape)
    geom.set("size",str(radius) if shape=="sphere" else f"{radius} {half_length}")
    if rgba is None:rgba=[.95,.55,.05,1.] if shape=="sphere" else [.15,.75,.35,1.]
    if len(rgba)!=4 or not all(0<=v<=1 for v in rgba):raise ValueError("invalid object color")
    geom.set("rgba"," ".join(str(v) for v in rgba))
    if shape=="sphere":inertia=[.4*mass*radius**2]*3
    else:inertia=[mass*(3*radius**2+(2*half_length)**2)/12]*2+[.5*mass*radius**2]
    body.find("inertial").set("mass",str(mass))
    body.find("inertial").set("diaginertia"," ".join(str(v) for v in inertia))
    # Retain named guide/ball bodies for simulator compatibility, far from robot.
    for name in ("impact_ball","ball_guide"):
        tree.find(f"worldbody/body[@name='{name}']").set("pos","5 5 1")
    key=tree.find("keyframe/key")
    q=key.get("qpos").split()
    q[11]=str(rest_z)
    q[16:19]=["5","5","1"]
    key.set("qpos"," ".join(q))
    path=ROOT/f"assets/scene_{shape}_drop.xml"
    path.parent.mkdir(parents=True,exist_ok=True)
    ET.ElementTree(tree).write(path,encoding="utf-8")
    sim,cfg=make_ground_sim(scene_path=path)
    # Scene setup only: ground_sim.reset uses the legacy parked-ball location.
    from envs.simulation.impact_ball import apply_ball_free_state
    import numpy as np
    import mujoco
    sim.set_guide_pos(np.array([5.,5.,1.]))
    apply_ball_free_state(sim,np.array([5.,5.,1.]),np.zeros(3))
    mujoco.mj_forward(sim.model,sim.data)
    return sim,cfg
