"""Record successive physical impacts on one moving cylinder, without resetting the arm or cylinder."""
import argparse
from collections import deque
from pathlib import Path

import imageio.v2 as io
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from contact_trigger_expert import fork, mp, st, write
from controllers.nominal import grasp_orientation
from evaluate_timed_intercept import planner
from impact_retry import hold_action
from learn_unified_grasp import apply_action, features, weights
from paired_random_releases import read
from post_loss import recovery_opening
from run_visual_intercept import FULL_ARM_CAMERA, Sensor, load_reader
from visualization.camera import mjv_camera_from_preset


def pos(s, body):
    return s.data.xpos[body].copy()


def drive(s, target, opened=False):
    v=np.clip(9*(target-pos(s,s.ids.hand_body)),-.24,.24)
    return st._action_from(s,v,np.zeros(3),st.TAU_OPEN if opened else st.TAU_SECURE)


def contact(s):
    c=st.contacts(s)
    return int(c["ball_contacts"]>0),int(c["robot_contacts"]>0),int(st.pad_bilateral(s)["bilateral"]),int(c["ground_contacts"]>0)


class Log:
    def __init__(self):
        self.rows=[]

    def step(self,s,cmd,stage):
        def collect(b):
            self.rows.append((b.data.time,b.data.qpos.copy(),stage,contact(b),float(cmd[6])))
        st.step_legal(s,cmd,after_substep=collect)


def pickup(s,log):
    hand=lambda:pos(s,s.ids.hand_body)
    obj=lambda:pos(s,s.ids.object_body)
    def move(point,opened,stage):
        for _ in range(200):
            log.step(s,drive(s,point,opened),stage)
            if np.linalg.norm(hand()-point)<.006:return True
        return False
    for _ in range(70):
        log.step(s,drive(s,hand(),True),"settle")
    for attempt in range(3):
        if not move(np.r_[hand()[:2],max(.28,hand()[2])],True,"approach"):return False
        if not move(np.r_[obj()[:2],.28],True,"approach"):return False
        axis=s.data.xmat[s.ids.object_body].reshape(3,3)[:,2]
        angle=0. if abs(axis[2])>.7 else np.arctan2(axis[1],axis[0])%np.pi-np.pi/2
        for t in np.linspace(0,angle,55):
            c,z=np.cos(t),np.sin(t)
            s.fsm.r_des=np.array([[c,-z,0],[z,c,0],[0,0,1]])@grasp_orientation()
            log.step(s,drive(s,np.r_[obj()[:2],.28],True),"align")
        for _ in range(150):
            target=np.r_[obj()[:2],obj()[2]+.106]
            log.step(s,drive(s,target,True),"descend")
            if np.linalg.norm(hand()-target)<.004:break
        for _ in range(24):log.step(s,drive(s,target),"pickup")
        if not contact(s)[2]:continue
        if move(np.r_[target[:2],.49],False,"lift") and contact(s)[2] and obj()[2]>.25:return True
    return False


class Policy:
    def __init__(self,run):
        self.reader=load_reader(run/"frozen")
        self.head,self.params=weights(run/"frozen")
        self.arrival=planner(run.parent/"timed_intercept82")

    def capture(self,sensor,s,prev):
        b=fork(s);mujoco.mj_forward(b.model,b.data)
        sensor.capture(b,prev)

    @torch.inference_mode()
    def act(self,s,sensor,j):
        obs=sensor.features(record=False)
        robot=torch.from_numpy(obs["proprio"])[None]
        marks=self.reader.marks(torch.from_numpy(obs["images"]))
        pred=self.reader.predict(self.reader.vector(marks[None],robot,torch.tensor([j])))[0]
        rot=s.data.xmat[s.ids.hand_body].reshape(3,3)
        forecast=self.arrival.forecast(pred[:3].numpy(),pred[3:].numpy(),robot[0,-1,-3:].numpy(),rot)
        base=st._action_from(s,rot@self.arrival.command(forecast),np.zeros(3),st.TAU_SECURE)
        x=features(marks,pred,robot[0],j)
        y=self.head(((x-self.params["mean"])/self.params["scale"]).clamp(-6,6)).numpy()
        return apply_action(y,base)


def transport(t):
    a=.98*t
    return np.array([.49+.065*np.cos(a),.16*np.sin(a),.60+.055*np.sin(a+.8)])


def outcome_label(result, bilateral, ground):
    if ground or result=="ground":
        return "圆柱落地"
    return "空中夹住" if bilateral else "曾夹住 · 现已失去双指接触"


def impact(start,history,prev,spec,policy):
    s=fork(start);log=Log();hist=deque(history,maxlen=7)
    origin=s.data.time
    st.launch_ball(s,**spec)
    if any(s.ball_geom in c.geom for c in s.data.contact):return
    hit=False
    for _ in range(10):
        hist.append((fork(s),prev.copy()))
        prev=drive(s,transport(s.data.time+.02))
        log.step(s,prev,"impact")
        cs=[r[3] for r in log.rows[-10:]]
        if any(c[3] for c in cs):return
        for c in cs:
            hit |= bool(c[0])
            if not hit and not c[1]:return
        if hit and not cs[-1][1]:break
    else:return
    trigger=s.data.time
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    event=None
    try:
        for b,a in hist:policy.capture(sensor,b,a)
        with recovery_opening(10):
            for j in range(40):
                policy.capture(sensor,s,prev)
                prev=policy.act(s,sensor,j)
                log.step(s,prev,"chase")
                for r in log.rows[-10:]:
                    if r[3][3] or r[3][2]:
                        event=("ground" if r[3][3] else "caught",r[0]);break
                if event:break
    finally:sensor.close()
    if event is None:return
    result,event_time=event
    # Continue through the actual post-contact dynamics before accepting a carry.
    anchor=pos(s,s.ids.hand_body)
    for _ in range(18):
        prev=drive(s,anchor)
        log.step(s,prev,"after")
    fell=any(r[3][3] for r in log.rows)
    if result=="caught" and not fell and not all(r[3][2] for r in log.rows[-30:]):
        for _ in range(35):
            log.step(s,drive(s,anchor),"after")
        fell=any(r[3][3] for r in log.rows)
    if not fell and not all(r[3][2] for r in log.rows[-30:]):return
    if fell:
        if not pickup(s,log):return
    actuated=any(r[2]=="chase" and r[4]<0 and r[0]<event_time for r in log.rows)
    return s,log,dict(launch=origin,trigger=trigger,terminal=event_time,result=result,picked_up=fell,
                       opened=actuated,position=pos(start,start.ids.hand_body).tolist(),spec=spec)


def simulate(run,out):
    st.init(mp.Lock());policy=Policy(run);rng=np.random.default_rng(881219)
    s=st.prepare(st.plan(881219,1)[0])
    if s is None:raise RuntimeError("Initial pickup failed")
    out.mkdir(exist_ok=True,parents=True)
    all_rows=[];events=[]
    prev=hold_action(1.)
    for i in range(4):
        log=Log();history=deque(maxlen=7)
        for k in range(95+13*i):
            history.append((fork(s),prev.copy()))
            prev=drive(s,transport(s.data.time+.02))
            log.step(s,prev,"move")
        assert all(r[3][2] and not r[3][3] for r in log.rows[-10:])
        all_rows.extend(log.rows)
        best=None;score=-1
        for attempt in range(55):
            spec=dict(approach="azimuth",heading_rad=float(rng.uniform(-np.pi,np.pi)),elevation_rad=float(rng.uniform(-.15,.15)),
                      offset=float(rng.uniform(-.015,.015)),z_off=float(rng.uniform(-.03,.005)),
                      speed=float(rng.uniform(8.,14.)),ball_mass_kg=.08)
            item=impact(s,history,prev,spec,policy)
            if item is None:continue
            e=item[2]
            quality=(3 if e["result"]=="ground" else 0) if i==2 else (2*int(e["result"]=="caught")+int(e["opened"] and not e["picked_up"]))
            if quality>score:best=item;score=quality
            if score>=3 or (attempt>=10 and score>=2):break
        if best is None:raise RuntimeError(f"No usable impact for round {i+1}")
        s,segment,e=best
        e.update(round=i+1,screened=attempt+1)
        all_rows.extend(segment.rows);events.append(e);prev=hold_action(1.)
        print(i+1,e,flush=True)
    time,q,stage,c,grip=zip(*all_rows)
    np.testing.assert_allclose(np.diff(time),.002,rtol=0,atol=1e-8)
    np.savez_compressed(out/"trace.npz",time=time,q=q,stage=stage,contacts=c,grip=grip)
    write(out/"events.json",events)


def render(run,out):
    st.init(mp.Lock());sim=st.prepare(st.plan(881219,1)[0]);m=sim.model
    m.vis.global_.offwidth=max(512,m.vis.global_.offwidth);m.vis.global_.offheight=max(512,m.vis.global_.offheight)
    cam=mjv_camera_from_preset(FULL_ARM_CAMERA);zoom=mjv_camera_from_preset(dict(FULL_ARM_CAMERA,distance=.53))
    events=read(out/"events.json");font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",22)
    names=dict(move="换位搬运",impact="运动中受撞",chase="空中追赶",after="撞击后",settle="等待圆柱落稳",
               approach="地面定位",align="调整夹取方向",descend="下降",pickup="地面夹取",lift="重新提起")
    with np.load(out/"trace.npz") as z:ts,q,stage,contacts,grip=[z[k] for k in ("time","q","stage","contacts","grip")]
    launches=np.array([e["launch"] for e in events])
    np.testing.assert_allclose(np.diff(ts),.002,atol=1e-8,rtol=0)
    for e in events:
        mask=(ts>e["launch"]+1e-7)&(ts<=e["terminal"]+1e-7)
        assert contacts[mask,0].any() and np.any((contacts[mask,1]+contacts[mask,3])==0)
        end=contacts[np.abs(ts-e["terminal"]).argmin()]
        assert (end[3] if e["result"]=="ground" else end[2] and not end[3])
    path=out/"multiple_impacts.mp4";timeline=[]
    with mujoco.Renderer(m,height=512,width=512) as renderer,io.get_writer(path,fps=25,codec="libx264",quality=8,macro_block_size=2) as writer:
        i=0
        while i<len(ts):
            t=ts[i]; k=int(np.searchsorted(launches,t,side="left")-1)
            slow=any(e["launch"]-.04<=t<=e["terminal"]+.06 for e in events)
            sim.data.qpos[:]=q[i];mujoco.mj_forward(m,sim.data)
            obj=pos(sim,sim.ids.object_body);hand=pos(sim,sim.ids.hand_body)
            zoom.lookat[:]=.72*obj+.28*(hand+.103*sim.data.xmat[sim.ids.hand_body].reshape(3,3)[:,2])
            frame=Image.new("RGB",(1024,578),"#17212d")
            for col,view in enumerate((cam,zoom)):
                renderer.update_scene(sim.data,camera=view);frame.paste(Image.fromarray(renderer.render()),(512*col,0))
            draw=ImageDraw.Draw(frame)
            current=min(len(events),k+2) if stage[i]=="move" else max(k+1,1)
            label=names[str(stage[i])]
            if stage[i]=="chase":label="脱手后张开追赶" if grip[i]<0 else "追赶并合爪"
            if k>=0 and t>=events[k]["terminal"] and stage[i]=="after":
                label=outcome_label(events[k]["result"],contacts[i,2],contacts[i,3])
            if k>=0 and abs(t-events[k]["terminal"])<.001:
                label=outcome_label(events[k]["result"],contacts[i,2],contacts[i,3])
            draw.text((14,525),f"第 {current} / {len(events)} 轮   {label}",font=font,fill="white")
            draw.text((530,525),f'仿真 {t-ts[0]:.2f} 秒    '+("10 倍慢放" if slow else "原速"),font=font,fill="#a6e7f5")
            writer.append_data(np.asarray(frame));timeline.append(i)
            if i==len(ts)-1:break
            i=min(i+(2 if slow else 20),len(ts)-1)
    with io.get_reader(path) as r:assert r.count_frames()==len(timeline)
    write(out/"video.json",dict(frames=len(timeline),fps=25,simulation_seconds=float(ts[-1]-ts[0]),rounds=len(events),
                                catches=sum(e["result"]=="caught" for e in events),pickups=sum(e["picked_up"] for e in events)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path)
    p.add_argument("stage",choices=("simulate","render"))
    a=p.parse_args();out=a.run/"multiple_impacts"
    (simulate if a.stage=="simulate" else render)(a.run,out)
