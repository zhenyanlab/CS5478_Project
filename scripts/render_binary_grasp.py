"""Render one independently scored airborne grasp up to its first bilateral contact."""
import argparse
import json
from pathlib import Path

import imageio.v2 as io
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collect_heavy61 import starting_state
from contact_trigger_expert import FULL_ARM_CAMERA, fork, mp, prefix, recovery_opening, st, write
from moving_dataset import carry
from train_binary_grasp import first_event
from visualization.camera import mjv_camera_from_preset


def render(scenes,run):
    report=json.loads((run/"summary.json").read_text())
    name=report["selected"]
    rows=json.loads((run/"independent.json").read_text())
    def reward(record):
        return record["caught"] if isinstance(record,dict) else record
    hits=[]
    for r in rows:
        for m in ("immediate","delayed"):
            if not reward(r["results"][m][name]):
                continue
            with np.load(run/"checks"/f"independent_{r['group']}_{m}_{name}.npz") as z:
                if len(z["actions"]):
                    ticks_after_command=len(z["post"])-(int(z["trigger"])-int(z["release"]))
                    hits.append((reward(r["results"][m]["previous"]),-ticks_after_command,r["group"],m))
    if not hits:return
    _,_,group,mode=min(hits)
    render_verified(scenes,run,group,mode,name,run/"checks"/f"independent_{group}_{mode}_{name}.npz")


def render_verified(scenes,run,group,mode,name,trace_file,*,expected_caught=True,show_retries=False,split="test",full_history=False):
    folder=scenes/split/str(group)
    ends,snaps,observed,_,_,_,spec=prefix(folder)
    release,tick=ends[0],ends[mode=="delayed"]
    initial,_,_=snaps[tick]
    with np.load(trace_file) as z:
        trace,actions=z["post"],z["actions"]
    assert first_event(trace)==(len(trace)-1,expected_caught)
    hit=release+len(trace)
    with np.load(folder/"0.npz") as z:pre=z["pre"]
    lead,warm,_,target=starting_state(folder)
    render_trace(run,group,mode,name,initial,release,tick,observed,spec,trace,actions,pre,
                 lead,warm,target,expected_caught,show_retries,full_history)


def render_trace(run,group,mode,name,initial,release,tick,observed,spec,trace,actions,pre,
                 lead,warm,target,expected_caught=True,show_retries=True,full_history=True):
    assert first_event(trace)==(len(trace)-1,expected_caught)
    hit=release+len(trace)
    lead=fork(lead)
    launch=initial.data.time-.002*tick
    cam=mjv_camera_from_preset(FULL_ARM_CAMERA)
    zoom=mjv_camera_from_preset(FULL_ARM_CAMERA)
    zoom.lookat[:]=initial.data.xpos[initial.ids.object_body]
    zoom.distance=.45
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",19)
    model=initial.model
    model.vis.global_.offwidth=max(512,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(512,model.vis.global_.offheight)
    checked=[]
    count=0
    first_tick=-10*len(warm)+1 if full_history else -40
    dest=run/("grasp.mp4" if expected_caught else "miss.mp4")
    with mujoco.Renderer(model,height=512,width=512) as renderer, io.get_writer(dest,fps=25,codec="libx264",quality=8,macro_block_size=2) as writer:
        def frame(s):
            nonlocal count
            t=round((s.data.time-launch)/.002)
            if t < first_tick or t>hit:return
            if full_history:
                assert t==first_tick+count
            if t>release:
                c=st.contacts(s)
                pads=st.pad_bilateral(s)
                row=[c["robot_contacts"],c["ground_contacts"],c["ball_contacts"],pads["bilateral"]]
                np.testing.assert_array_equal(row,trace[t-release-1])
                checked.append(t)
            sample=fork(s)
            mujoco.mj_forward(sample.model,sample.data)
            image=Image.new("RGB",(1024,560),"#17212d")
            for i,camera in enumerate((cam,zoom)):
                renderer.update_scene(sample.data,camera=camera)
                image.paste(Image.fromarray(renderer.render()),(512*i,0))
            terminal_label="双侧指垫夹住" if expected_caught else "圆柱落地"
            label=terminal_label if t==hit else ("圆柱已脱手" if t>=release else "撞击前" if t<0 else "小球已发射")
            if full_history and t < 0:
                label="机械臂夹持圆柱移动"
            if full_history and 0<t<=release and observed[t-1,2]:
                label="红球撞击 · 圆柱脱手" if t==release else "红球撞击"
            if show_retries and t>release:
                j=(t-release-1)//10
                grip=actions[:j+1,6]
                attempt=int(grip[0]>0)+int(np.sum((grip[:-1]<0)&(grip[1:]>0)))
                phase=f"第{attempt}次合爪" if grip[-1]>0 else "重新张开，追赶"
                label=f"{phase} · {label}"
            draw=ImageDraw.Draw(image)
            draw.text((14,520),f"{t*2:+d} 毫秒     {label}     全景 / 局部 · 20 倍慢放",font=font,fill="white")
            writer.append_data(np.asarray(image))
            count+=1
        for action in warm:st.step_legal(lead,action,after_substep=frame)
        st.launch_ball(lead,**spec)
        j=0
        def pre_frame(s):
            if s.data.time<=initial.data.time+1e-9:frame(s)
        while lead.data.time<initial.data.time-1e-9:
            action=pre[j] if j<len(pre) else carry(lead,target(j))
            st.step_legal(lead,action,after_substep=pre_frame)
            j+=1
        branch=fork(initial)
        with recovery_opening(10):
            for action in actions:st.step_legal(branch,action,after_substep=frame)
    assert checked==list(range(release+1,hit+1))
    if full_history:
        assert count==hit-first_tick+1
    with io.get_reader(dest) as reader:assert reader.count_frames()==count
    event_time="release_to_grasp_ms" if expected_caught else "release_to_ground_ms"
    write(run/"video.json",dict(group=group,mode=mode,policy=name,frames=count,**{event_time:2*len(trace)}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scenes",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    st.init(mp.Lock())
    render(a.scenes,a.run)
