"""Held sphere slips midway through transport; detect loss and react physically.

No qpos/qvel edits after initial seating. A hidden gripper actuator fault causes
release at a randomized time. Recovery trigger observes contact loss, not clock.
"""
import csv
import json
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np

from controllers.recovery.action_map import TAU_OPEN, TAU_SECURE
from data_generation.oracles.plan_b.release_recatch import _action_from
from data_generation.oracles.plan_c.future_trajectory import install_near_end_grasp, settle_grasp, hold_action, pad_bilateral, sample_kin
from envs.outcomes.ground_drop import arm, latched
from envs.simulation.sphere_drop_scene import make_held_object_sim
from envs.simulation.ground_scene import CYL_R, CYL_M, CYL_HALF
from envs.simulation.object_dynamics import set_finger_object_sliding_mu
from envs.step_legal import step_legal
from training.controlled_release import contacts, accepted
from training.visual_release import ImageHistory

VERSION="sphere_rescue_rgb8_v2_state_preserved"
SPHERE_CAMERA=dict(lookat=[.52,0.,.43],distance=.70,azimuth=115,elevation=-15)


def sphere_teacher(sim, recovery_step, *, gain=400., open_steps=2, center_gain=0., center_tau=-6., center_steps=20):
    k=sample_kin(sim)
    e=k["p_obj"]-(k["p_hand"]+k["R_hand"]@np.array([0.,0.,.103]))
    bilateral=pad_bilateral(sim)["bilateral"]
    v=np.zeros(3) if bilateral else k["v_obj"]+gain*e
    tau=TAU_OPEN if recovery_step<open_steps else TAU_SECURE
    if bilateral and center_gain>0 and recovery_step<center_steps:
        relative=k["R_hand"].T@(k["p_obj"]-k["p_hand"])
        v=k["R_hand"]@np.array([center_gain*relative[0],center_gain*relative[1],0.])
        tau=center_tau
    return _action_from(sim,v,np.zeros(3),tau)


def episode(config, controller="expert", *, policy=None, output=None, render=False, image_mode="normal", vision=True,
            teacher_probability=.5, mixture_seed=0, retain_examples=True):
    if not 0.<=teacher_probability<=1.:raise ValueError("teacher_probability outside [0,1]")
    mixture_rng=np.random.default_rng(mixture_seed)
    hold_sample_stride=int(config.get("hold_sample_stride",1))
    if hold_sample_stride<1:raise ValueError("hold_sample_stride must be positive")
    hold_stage="VISUAL HOLD" if config.get("hold_mode")=="visual" else "FIXED HOLD"
    teacher_executions=student_executions=0
    shape=config.get("object_shape","sphere")
    radius=config.get("radius",CYL_R if shape=="cylinder" else .022)
    mass=config.get("mass",CYL_M if shape=="cylinder" else .08)
    sim,_=make_held_object_sim(shape,radius,mass,half_length=config.get("half_length",CYL_HALF),rgba=config.get("object_rgba"))
    if "friction" in config:
        set_finger_object_sliding_mu(sim.model,sim.ids,float(config["friction"]),data=sim.data)
    install_near_end_grasp(sim,z=config["z"],axial_offset=config.get("axial_offset",0.),open_grip=radius-.002)
    pre=settle_grasp(sim)
    start=float(sim.data.time)
    sensor=ImageHistory(image_mode,camera=SPHERE_CAMERA) if vision else None
    stage="CARRY"
    rows,actions,labels,frames=[],[],[],[]
    free=bilateral=ground=unstable=0
    first_detach=first_recaught=stable_grasp=None
    finite=True
    renderer=camera=None
    if render:
        from visualization.camera import mjv_camera_from_preset
        renderer=mujoco.Renderer(sim.model,height=480,width=640)
        camera=mjv_camera_from_preset(dict(lookat=[.48,0,.45],distance=1.05,azimuth=115,elevation=-15))
    original=mujoco.mj_step

    def observe(model,data,*a,**kw):
        nonlocal free,bilateral,ground,unstable,first_detach,first_recaught,finite
        original(model,data,*a,**kw)
        if data is not sim.data:return
        t=float(data.time)-start
        c=contacts(sim);pb=pad_bilateral(sim)
        free=free+1 if not c["robot_contacts"] and not c["ground_contacts"] else 0
        if free and first_detach is None:first_detach=t-.002
        bilateral=bilateral+1 if pb["bilateral"] and stage in ("RESCUE","FIXED HOLD","VISUAL HOLD") else 0
        unstable=unstable+1 if not pb["bilateral"] else 0
        if bilateral and first_recaught is None:first_recaught=t-.002
        ground+=int(c["ground_contacts"]>0)
        finite=finite and bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        position=data.xpos[sim.ids.object_body]
        rows.append(dict(t=t,stage=stage,**c,bilateral=int(pb["bilateral"]),
                         object_x=float(position[0]),object_y=float(position[1]),object_z=float(position[2])))
        if renderer is not None and (len(rows)-1)%10==0:
            from PIL import Image,ImageDraw
            renderer.update_scene(data,camera=camera)
            img=Image.fromarray(renderer.render());draw=ImageDraw.Draw(img)
            draw.rectangle((0,0,640,42),fill=(15,20,25))
            label="DETACHED" if c["robot_contacts"]==0 else "GRIPPED" if pb["bilateral"] else "CONTACT"
            draw.text((10,5),f"{t:.3f}s | {stage} | {label}",fill="white")
            draw.text((10,24),f"Held {shape} | {controller} | random-time grip fault",fill="white")
            frames.append(np.asarray(img))

    report=dict(version=VERSION,criterion="HELD_SPHERE_RESCUE_12S",config=config,controller=controller,image_mode=image_mode,
        initial_bilateral=bool(pre["bilateral"]),recovery_started=False,contacts_at_recovery=None,
        free_before_recovery_s=0.,recovery_start_s=None,simulation_start_time=start,fault_start_s=None,
        SUCCESS_NEW=None,nominal_handoff_evaluated=False,recovery_events=[],
        hold_monitoring=bool(config.get("monitor_hold",True)),recovery_timeout_s=24.)
    report["hold_mode"]=config.get("hold_mode","fixed")
    report["object_shape"]=shape
    if shape=="cylinder":
        report["version"]="held_cylinder_rescue_rgb8_v1"
        report["criterion"]="HELD_CYLINDER_RESCUE_12S"
    previous=hold_action(1)
    hold_target=None
    fault_step=int(config["fault_step"])
    fault_steps=int(config.get("fault_steps",2))
    gain=float(config.get("teacher_gain",400.));open_steps=int(config.get("teacher_open_steps",2))
    try:
        if pre["bilateral"]:
            arm(sim)
            with patch("mujoco.mj_step",observe):
                for i in range(fault_step+20):
                    # Detector has no access to the fault schedule. It can fire
                    # only after an actual 20ms contact-free interval.
                    if free*.002>=.02-1e-9:
                        report.update(recovery_started=True,contacts_at_recovery=contacts(sim)["robot_contacts"],
                                      free_before_recovery_s=free*.002,recovery_start_s=float(sim.data.time)-start)
                        break
                    if sensor is not None:sensor.capture(sim,previous)
                    requested=_action_from(sim,np.asarray(config.get("carry_velocity",[0.,0.,0.])),np.zeros(3),TAU_SECURE)
                    applied=requested.copy()
                    if fault_step<=i<fault_step+fault_steps:
                        stage="GRIP FAULT"
                        applied[6]=-1.
                        sim.data.xfrc_applied[sim.ids.object_body,:3]=config.get("release_force",[0.,0.,0.])
                        if report["fault_start_s"] is None:report["fault_start_s"]=float(sim.data.time)-start
                    elif i>=fault_step+fault_steps:
                        stage="LOSS DETECTION"
                        sim.data.xfrc_applied[sim.ids.object_body,:3]=0.
                    actions.append(dict(t=float(sim.data.time)-start,requested=requested.tolist(),applied=applied.tolist()))
                    step_legal(sim,applied)
                    previous=requested  # actuator failure is not leaked as a requested action
                    if ground or latched(sim) or not finite:break
                if report["recovery_started"] and not ground:
                    stage="RESCUE"
                    rescue_step=0
                    report["recovery_events"].append(report["recovery_start_s"])
                    for i in range(1200):
                        # A later slip must not leave the system blind in HOLD.
                        # Initial rescue still requires full detachment. Later
                        # holding failures can be corrected before total release.
                        loss=free if config.get("hold_loss_signal")=="free" else unstable
                        if stage==hold_stage and config.get("monitor_hold",True) and loss*.002>=.02-1e-9:
                            stage="RESCUE";rescue_step=0
                            report["recovery_events"].append(float(sim.data.time)-start)
                        if sensor is not None:sensor.capture(sim,previous)
                        if stage=="RESCUE" or config.get("hold_mode")=="visual":
                            record=retain_examples and (stage=="RESCUE" or i%hold_sample_stride==0)
                            features=None
                            if sensor is not None:
                                features=sensor.features(record=record)
                            action_source=controller
                            if controller in ("expert","mixed"):
                                expert_action=sphere_teacher(sim,rescue_step,gain=gain,open_steps=open_steps,
                                    center_gain=float(config.get("center_gain",0.)),center_tau=float(config.get("center_tau",-6.)),
                                    center_steps=int(config.get("center_steps",20)))
                                if record:labels.append(expert_action[[0,1,2,6]].copy())
                                if controller=="expert" or mixture_rng.random()<teacher_probability:
                                    action=expert_action;action_source="expert";teacher_executions+=1
                                else:
                                    if policy is None or features is None:raise ValueError("mixed collection requires visual policy")
                                    pred=np.asarray(policy(features),np.float32).reshape(4)
                                    if not np.isfinite(pred).all():raise ValueError("nonfinite policy")
                                    action=hold_action(1);action[:3]=pred[:3].clip(-1,1)
                                    action[6]=float(np.clip(pred[3],-1,1))
                                    action_source="student";student_executions+=1
                            elif controller=="close_only":action=hold_action(1)
                            elif controller=="learned":
                                if policy is None or features is None:raise ValueError("visual policy required")
                                pred=np.asarray(policy(features),np.float32).reshape(4)
                                if not np.isfinite(pred).all():raise ValueError("nonfinite policy")
                                action=hold_action(1);action[:3]=pred[:3].clip(-1,1)
                                action[6]=float(np.clip(pred[3],-1,1))
                                student_executions+=1
                            else:raise ValueError(controller)
                            rescue_step+=1
                        else:
                            action_source="hold_rule"
                            if config.get("hold_mode")=="world_anchor":
                                hand=sim.data.xpos[sim.ids.hand_body]
                                velocity=np.clip(8.*(hold_target-hand),-.3,.3)
                                action=_action_from(sim,velocity,np.zeros(3),TAU_SECURE)
                            else:action=hold_action(1)
                        applied=action.copy()
                        elapsed=float(sim.data.time)-start
                        fault_active=report["fault_start_s"] is not None and elapsed<report["fault_start_s"]+fault_steps*.02-1e-9
                        sim.data.xfrc_applied[sim.ids.object_body,:3]=config.get("release_force",[0.,0.,0.]) if fault_active else 0.
                        if fault_active:applied[6]=-1.
                        actions.append(dict(t=elapsed,requested=action.tolist(),applied=applied.tolist(),source=action_source))
                        previous=action.copy();step_legal(sim,applied)
                        if bilateral*.002>=.1-1e-9 and rescue_step>=int(config.get("min_rescue_steps",1)):
                            if stable_grasp is None:
                                stable_grasp=float(sim.data.time)-start
                            if stage=="RESCUE":
                                hold_target=sim.data.xpos[sim.ids.hand_body].copy()
                            stage=hold_stage
                        if ground or latched(sim) or not finite or bilateral*.002>=12.-1e-9:break
    finally:
        if renderer is not None:renderer.close()
        if sensor is not None:sensor.close()
    recovery=report["recovery_start_s"]
    report.update(ground_drop=bool(latched(sim)),ground_samples=ground,finite=finite,
        continuous_bilateral_s=bilateral*.002,final_bilateral=bool(pad_bilateral(sim)["bilateral"]),
        first_detachment_s=first_detach,first_recaught_s=first_recaught,
        stable_grasp_s=stable_grasp,
        reaction_delay_s=None if recovery is None or first_detach is None else recovery-first_detach,
        rescue_to_contact_s=None if recovery is None or first_recaught is None else first_recaught-recovery,
        rescue_to_stable_grasp_s=None if recovery is None or stable_grasp is None else stable_grasp-recovery,
        physics_steps=len(rows),policy_steps=0 if sensor is None else sensor.queries,
        retained_examples=0 if sensor is None else len(sensor.examples),
        image_captures=0 if sensor is None else len(sensor.capture_ms),
        teacher_executions=teacher_executions,student_executions=student_executions,
        teacher_probability=teacher_probability if controller=="mixed" else None,
        mixture_seed=mixture_seed if controller=="mixed" else None)
    report["success"]=accepted(report) and report["fault_start_s"] is not None
    if output is not None:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        (output/"actions.json").write_text(json.dumps(actions),encoding="utf-8")
        if rows:
            with (output/"contacts.csv").open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        if frames:
            import imageio.v2 as imageio
            imageio.mimwrite(output/"replay.mp4",frames,fps=50)
            begin=max(0,int(((report["fault_start_s"] or 0)-.2)*50))
            imageio.mimwrite(output/"rescue_slow_5x.mp4",frames[begin:begin+75],fps=10)
            imageio.imwrite(output/"final.png",frames[-1])
    return report,[] if sensor is None else sensor.examples,np.asarray(labels,np.float32).reshape(-1,4)


def curriculum(seed,count):
    rng=np.random.default_rng(seed)
    return [dict(scene_id=f"sphere-{seed}-{i:04d}",z=float(rng.uniform(.65,.69)),radius=.022,mass=.08,
                 axial_offset=0.,fault_step=int(rng.integers(30,71)),fault_steps=2,
                 carry_velocity=[float(rng.uniform(-.015,.015)),0.,0.]) for i in range(count)]
