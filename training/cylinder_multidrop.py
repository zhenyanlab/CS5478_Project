"""Continuous physical pickup and repeated airborne release/recovery demonstration.

Pickup uses a known fixed placement and robot servo. Airborne rescue uses the
frozen learned fusion model. No object pose/velocity writes after initialization.
"""
from pathlib import Path
import csv,json,time
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from controllers.recovery.action_map import TAU_OPEN,TAU_SECURE
from controllers.nominal import grasp_orientation
from data_generation.oracles.plan_b.release_recatch import _action_from
from data_generation.oracles.plan_c.future_trajectory import pad_bilateral,hold_action
from envs.simulation.ground_scene import XML
from envs.simulation.ground_sim import make_ground_sim
from envs.simulation.impact_ball import apply_ball_free_state
from envs.step_legal import step_legal
from training.controlled_release import contacts
from training.cylinder_fusion import CylinderFusionHistory
from training.sphere_rescue import SPHERE_CAMERA

ROOT=Path(__file__).resolve().parents[1]
PICKUP=np.array([.52,.18,.43])


def make_pickup_scene():
    tree=ET.fromstring(XML)
    world=tree.find('worldbody')
    ET.SubElement(world,'geom',name='pickup_stand',type='box',size='.07 .07 .20',
        pos='.52 .18 .20',rgba='.45 .45 .48 1',contype='3',conaffinity='3')
    world.find("body[@name='object']").set('pos',' '.join(map(str,PICKUP)))
    key=tree.find('keyframe/key');q=key.get('qpos').split();q[9:12]=list(map(str,PICKUP));q[16:19]=['5','5','1']
    key.set('qpos',' '.join(q))
    path=ROOT/'assets/scene_cylinder_multidrop.xml'
    ET.ElementTree(tree).write(path,encoding='utf-8')
    sim,_=make_ground_sim(scene_path=path)
    sim.set_guide_pos(np.array([5.,5.,1.]));apply_ball_free_state(sim,np.array([5.,5.,1.]),np.zeros(3))
    sim.fsm.r_des=grasp_orientation();mujoco.mj_forward(sim.model,sim.data)
    return sim


def schedule(seed,count):
    rng=np.random.default_rng(seed)
    return [dict(index=i+1,extra_hold_s=float(rng.uniform(1.,4.)),fault_steps=int(rng.integers(2,5)),
        force=[float(rng.uniform(-.15,.15)),float(rng.uniform(-.15,.15)),0.],
        target=[float(rng.uniform(.50,.54)),float(rng.uniform(-.025,.025)),float(rng.uniform(.68,.73))]) for i in range(count)]


def run(out,policy,*,seed=20261331,count=5,render=True,pickup_only=False):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    plan=schedule(seed,count);(out/'schedule.json').write_text(json.dumps(plan,indent=2))
    sim=make_pickup_scene();sim.model.vis.global_.offwidth=960;sim.model.vis.global_.offheight=720
    sensor=CylinderFusionHistory(camera=SPHERE_CAMERA)
    renderer=writer=None;frames=0
    if render:
        import imageio.v2 as imageio
        from PIL import ImageFont
        from visualization.camera import mjv_camera_from_preset
        renderer=mujoco.Renderer(sim.model,height=540,width=720)
        camera=mjv_camera_from_preset(dict(lookat=[.48,.04,.38],distance=1.16,azimuth=115,elevation=-18))
        writer=imageio.get_writer(out/'continuous.mp4',fps=50,codec='libx264',quality=8,macro_block_size=2,
            ffmpeg_params=['-preset','veryfast'])
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    stage='APPROACH';start=float(sim.data.time);rows=[];actions=[];events=[]
    free=bilateral=lost=0;airborne=False;pickup_s=None;first_table_contact=False;ground_failure=False
    release_index=0;fault_remaining=0;active_event=None;target=np.array([.52,.18,.64]);previous=hold_action(-1)
    stage_start=0.;settled_since=None;scheduled_at=None;success=False;failure=None;last_grasp=None;last_t=None
    original=mujoco.mj_step
    def observe(model,data,*args,**kwargs):
        nonlocal free,bilateral,lost,first_table_contact,ground_failure,last_grasp,last_t
        original(model,data,*args,**kwargs)
        if data is not sim.data:return
        c=contacts(sim);pb=pad_bilateral(sim);t=float(data.time)-start
        free=free+1 if not c['robot_contacts'] and not c['ground_contacts'] else 0
        bilateral=bilateral+1 if pb['bilateral'] else 0;lost=lost+1 if not pb['bilateral'] else 0
        if not airborne and c['ground_contacts']:first_table_contact=True
        if airborne and c['ground_contacts']:ground_failure=True
        hand=data.xpos[sim.ids.hand_body].copy();rotation=data.xmat[sim.ids.hand_body].reshape(3,3)
        grasp=hand+rotation@np.array([0.,0.,.103])
        speed=0. if last_grasp is None else float(np.linalg.norm(grasp-last_grasp)/(float(data.time)-last_t))
        last_grasp=grasp;last_t=float(data.time)
        rows.append(dict(t=t,stage=stage,release=release_index,**c,bilateral=int(pb['bilateral']),
            grasp_x=grasp[0],grasp_y=grasp[1],grasp_z=grasp[2],speed_m_s=speed,
            object_z=float(data.xpos[sim.ids.object_body,2])))
    labels=dict(APPROACH='预设路径：靠近圆柱',DESCEND='预设路径：下降夹取',CLOSE='夹爪闭合',
        LIFT='夹起并抬升',TRANSPORT='移到空中工作区',HOLD='空中保持',FAULT='随机松脱',RESCUE='视觉模型追赶重抓',COMPLETE='连续实验结束')
    try:
        with patch('mujoco.mj_step',observe):
            for step in range(7500):
                t=float(sim.data.time)-start;hand=sim.data.xpos[sim.ids.hand_body].copy()
                sensor.capture(sim,previous)
                if stage=='APPROACH' and np.linalg.norm(target-hand)<.008:
                    stage='DESCEND';stage_start=t;target=PICKUP+np.array([0,0,.105])
                elif stage=='DESCEND' and np.linalg.norm(target-hand)<.006:
                    stage='CLOSE';stage_start=t
                elif stage=='CLOSE' and bilateral*.002>=.2:
                    stage='LIFT';stage_start=t;target=np.array([.52,.18,.72]);pickup_s=t
                elif stage=='LIFT' and hand[2]>.68 and contacts(sim)['ground_contacts']==0:
                    airborne=True;stage='TRANSPORT';stage_start=t;target=np.array([.52,0.,.71])
                elif stage=='TRANSPORT' and np.linalg.norm(target-hand)<.01 and bilateral*.002>=1.:
                    if pickup_only:success=True;break
                    stage='HOLD';stage_start=t;settled_since=t
                    scheduled_at=t+2.+plan[0]['extra_hold_s']
                if stage in ('APPROACH','DESCEND','CLOSE','LIFT','TRANSPORT') and t-stage_start>12:
                    failure='pickup stage timeout: '+stage;break
                if stage=='HOLD':
                    if lost*.002>=.02:
                        stage='RESCUE';stage_start=t;scheduled_at=None
                    elif release_index<count and scheduled_at is not None and t>=scheduled_at:
                        spec=plan[release_index];release_index+=1;stage='FAULT';stage_start=t
                        fault_remaining=spec['fault_steps']
                        active_event=dict(index=release_index,release_s=t,force=spec['force'],fault_steps=fault_remaining,
                            actual_detachment=False,recovery_start_s=None,stable_s=None,success_12s=False)
                        events.append(active_event)
                    elif active_event is not None and bilateral*.002>=12.:
                        active_event['success_12s']=True
                        if release_index==count:success=True;break
                        if scheduled_at is None:scheduled_at=t+plan[release_index]['extra_hold_s']
                if stage=='FAULT' and free*.002>=.02:
                    active_event['actual_detachment']=True;active_event['recovery_start_s']=t
                    active_event['free_before_recovery_s']=free*.002
                    stage='RESCUE';stage_start=t
                if stage=='FAULT' and t-stage_start>1.:
                    failure='release did not produce a real free-flight interval';break
                if stage=='RESCUE':
                    if policy is None:raise ValueError('learned policy required for airborne rescue')
                    pred=policy(sensor.features(record=False));action=hold_action(1);action[:3]=pred[:3];action[6]=pred[3]
                    source='learned'
                    if bilateral*.002>=.1:
                        stage='HOLD';stage_start=t;scheduled_at=None
                        if active_event is not None:active_event['stable_s']=t
                        target=np.asarray(plan[max(1,min(release_index,count))-1]['target'])
                        if active_event is None:scheduled_at=t+2.+plan[0]['extra_hold_s']
                    if t-stage_start>5.:failure='rescue timeout';break
                else:
                    speed_limit=.12 if stage in ('APPROACH','DESCEND') else .10
                    velocity=np.clip(6.*(target-hand),-speed_limit,speed_limit)
                    if stage=='FAULT':velocity=np.zeros(3)
                    action=_action_from(sim,velocity,np.zeros(3),TAU_OPEN if stage in ('APPROACH','DESCEND') else TAU_SECURE)
                    source='scripted_pickup' if not airborne else 'robot_position_hold'
                applied=action.copy()
                if fault_remaining>0:
                    applied[6]=-1.;sim.data.xfrc_applied[sim.ids.object_body,:3]=active_event['force'];fault_remaining-=1
                else:sim.data.xfrc_applied[sim.ids.object_body,:3]=0.
                actions.append(dict(t=t,stage=stage,source=source,requested=action.tolist(),applied=applied.tolist()))
                previous=action.copy();step_legal(sim,applied)
                if writer is not None:
                    from PIL import Image,ImageDraw
                    renderer.update_scene(sim.data,camera=camera)
                    canvas=Image.new('RGB',(960,540),(20,26,35));canvas.paste(Image.fromarray(renderer.render()),(0,0));draw=ImageDraw.Draw(canvas)
                    draw.rectangle((0,0,720,50),fill=(20,26,35));draw.text((12,10),f'{float(sim.data.time)-start:05.2f} 秒  |  '+labels.get(stage,stage),font=font,fill='white')
                    draw.text((736,18),f'随机松脱 {release_index}/{count}',font=font,fill='white')
                    done=sum(e['success_12s'] for e in events)
                    draw.text((736,52),f'保持12秒 {done}/{count}',font=font,fill='white')
                    draw.text((736,86),f'末端 {rows[-1]["speed_m_s"]:.2f} 米/秒',font=font,fill='white')
                    draw.text((736,124),'模型看到的局部图',font=font,fill='white')
                    crop=Image.fromarray(sensor.frames[-1][:,128:]).resize((224,224))
                    canvas.paste(crop,(728,160))
                    draw.text((736,405),'图片 + 机械臂状态',font=font,fill='white')
                    draw.text((736,440),'单次连续物理仿真',font=font,fill='white')
                    writer.append_data(np.asarray(canvas));frames+=1
                if ground_failure:failure='object touched ground or support after lift';break
                if not np.isfinite(sim.data.qpos).all():failure='nonfinite physics';break
            else:failure='overall timeout'
    finally:
        sensor.close()
        if renderer is not None:renderer.close()
        if writer is not None:writer.close()
        if rows:
            with (out/'trace.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        (out/'actions.json').write_text(json.dumps(actions),encoding='utf-8')
    speeds={s:[r['speed_m_s'] for r in rows if r['stage']==s] for s in sorted({r['stage'] for r in rows})}
    report=dict(seed=seed,requested_releases=count,success=success,failure=failure,duration_s=float(sim.data.time)-start,
        physical_pickup=bool(first_table_contact and pickup_s is not None and airborne),initial_table_contact=first_table_contact,
        pickup_s=pickup_s,airborne=airborne,ground_failure=ground_failure,events=events,video_frames=frames,video_fps=50,
        max_speed_m_s=max((r['speed_m_s'] for r in rows),default=0.),
        speed_by_stage={s:dict(p50=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(max(v))) for s,v in speeds.items()},
        controller='known-placement scripted pickup; frozen learned fusion rescue; robot-position anchor for hold/return. No object GT in rescue input; no object state edits after initialization.')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)
    return report
