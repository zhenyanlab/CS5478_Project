"""Audit the exact demonstrations used by a completed full-arm training stage."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from moving_dataset import st
from state56 import camera
from training.cylinder_fusion import green_component, project_point
from training.full_arm_camera import FULL_ARM_CAMERA


def quantiles(values):
    return dict(zip(("p10", "median", "p90"), np.percentile(values, [10, 50, 90]).tolist())) if values else {}


def audit(dataset, run, test, stage):
    names = []
    for i in range(stage + 1):
        assert (run / f"w256_{i}.json").is_file()
        names.extend(json.loads((run / f"chunk_{i}.json").read_text()))
    assert len(set(names)) == len(names)
    families = defaultdict(list)
    for name in names:
        _, group, impact, _ = name.split("_")
        families[(group, impact)].append(name)
    rng = np.random.default_rng(610)
    sampled = {str(n) for members in families.values() for n in rng.choice(sorted(members), min(8,len(members)), replace=False)}
    sim, _ = st.make_cylinder_sim()
    model, data = sim.model, sim.data
    scene = camera(sim, FULL_ARM_CAMERA)
    hand = sim.ids.hand_body
    counts = Counter()
    values = defaultdict(list)
    fingerprints = Counter()
    failures = {}
    for name in names:
        try:
            with np.load(dataset / "data" / (name + ".npz")) as z, np.load(dataset / "labels" / (name + ".npz")) as label:
                t, h, a, rgb = (z[k] for k in ("times", "proprio", "y", "frames"))
                phy = label["physical"]
                n = len(a)
                assert str(z["name"]) == str(label["name"]) == name, "sample identity"
                assert z["ball_mass_kg"] == .08 and json.loads(str(z["camera_preset"])) == FULL_ARM_CAMERA, "setup"
                assert rgb.dtype == np.uint8 and rgb.shape == (n+7,256,256,3) and h.shape == (n,8,48) and a.shape == (n,4) and phy.shape == (n+7,21), "shape"
                assert np.allclose(np.diff(t), .02, atol=1e-8,rtol=0) and np.array_equal(t,label["times"]), "time"
                assert all(np.isfinite(x).all() for x in (t,h,a,phy)), "nonfinite"
                assert np.array_equal(h[1:,:-1],h[:-1,1:]), "state window order"
                assert np.allclose(h[1:,-1,27:34][:,[0,1,2,6]],a[:-1],rtol=0,atol=1e-6), "action alignment"
                assert np.max(np.abs(a)) <= 1.00001, "action range"
                fingerprints[hashlib.blake2b(rgb,digest_size=16).hexdigest()] += 1
                counts["black_frames"] += int(np.sum(~np.any(rgb,axis=(1,2,3))))
                counts["frames"] += len(t)
                counts["windows"] += n
                if name not in sampled:
                    continue
                state = np.concatenate([h[0,:7],h[:,-1]])
                for j, (frame, robot, truth) in enumerate(zip(rgb,state,phy)):
                    data.qpos[model.jnt_qposadr[sim.ids.arm_jnt]] = robot[34:41]
                    mujoco.mj_kinematics(model,data)
                    pos = data.xpos[hand] + .103*data.xmat[hand].reshape(3,3)[:,2]
                    values["fk_error_mm"].append(float(1000*np.linalg.norm(pos-truth[:3])))
                    if j<7:
                        continue
                    counts["visual_decision_frames"] += 1
                    uv = project_point(scene,truth[6:9],256,256)
                    y,x = np.where(green_component(frame))
                    if not len(x):
                        counts["no_green"] += 1
                        continue
                    counts["green_border"] += int(min(x.min(),255-x.max(),y.min(),255-y.max())==0)
                    values["green_width_px"].append(int(np.ptp(x)+1))
                    values["green_area_px"].append(len(x))
                    values["centroid_vs_projection_px"].append(float(np.linalg.norm(uv-[x.mean(),y.mean()])))
                    if j>7:
                        old=project_point(scene,phy[j-1,6:9],256,256)
                        values["projected_motion_px_per_20ms"].append(float(np.linalg.norm(uv-old)))
        except (AssertionError, ValueError, OSError, KeyError) as err:
            failures[name] = str(err)
    groups = Counter(n.split("_")[1] for n in names)
    test_groups = {str(r["group"]) for r in json.loads(test.read_text())}
    return dict(stage=stage,sequences=len(names),groups=dict(groups),
        impact_families=len(families),test_group_overlap=sorted(groups.keys() & test_groups),
        extra_identical_rgb_sequences=sum(n-1 for n in fingerprints.values()),counts=dict(counts),
        failures=failures,sampled=sorted(sampled),metrics={k:quantiles(v) for k,v in values.items()},
        fk_max_mm=max(values["fk_error_mm"],default=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("dataset","run","test","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--stage",type=int,required=True)
    args=parser.parse_args()
    report=audit(args.dataset,args.run,args.test,args.stage)
    args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="sampled"}))
