"""Render a verified successful model rollout, including the actual projectile impact."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import imageio.v2 as io
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collect_heavy61 import starting_state
from contact_trigger_expert import FULL_ARM_CAMERA, fork, hold_action, mp, prefix, recovery_opening, st
from moving_dataset import carry, rescue
from train_contact_policy import strict_catch
from visualization.camera import mjv_camera_from_preset


def render(test,out):
    report=json.loads((out/"comparison.json").read_text())
    row=next(r for r in report["records"] if r["results"]["immediate"]["candidate"]["caught"])
    group=row["group"]
    render_trace(test,out,group,"immediate",out/"traces"/f"{group}_immediate_candidate.npz",row["passive_fell"])


def render_trace(test,out,group,mode,trace,passive_fell):
    folder=test/"test"/str(group)
    ends,snaps,_,_,_,_,spec=prefix(folder)
    tick=ends[("immediate","delayed").index(mode)]
    sim=snaps[tick][0]
    with np.load(trace) as z:
        seq,post,prior=z["actions"],z["post"],int(z["prior_free"])
    assert strict_catch(post,prior,passive_fell)
    initial,warm,_,target=starting_state(folder)
    lead=fork(initial)
    with np.load(folder/"0.npz") as z:pre=z["pre"]
    cam=mjv_camera_from_preset(FULL_ARM_CAMERA)
    zoom=mjv_camera_from_preset(FULL_ARM_CAMERA)
    zoom.lookat[:]=sim.data.xpos[sim.ids.object_body]
    zoom.distance=.48
    launch=sim.data.time-.002*tick
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",19)
    sim.model.vis.global_.offwidth=max(512,sim.model.vis.global_.offwidth)
    sim.model.vis.global_.offheight=max(512,sim.model.vis.global_.offheight)
    count=0
    dest=out/"airborne_catch.mp4"
    with mujoco.Renderer(sim.model,height=512,width=512) as renderer, io.get_writer(
            dest,fps=25,codec="libx264",quality=8,macro_block_size=2) as writer:
        def frame(s):
            nonlocal count
            t=round((s.data.time-launch)/.002)
            stride=1 if t<=150 else (10 if t<=500 else 200)
            if t < -40 or t%stride:return
            sample=fork(s)
            mujoco.mj_forward(sample.model,sample.data)
            canvas=Image.new("RGB",(1024,560),"#16222c")
            for side,c in enumerate((cam,zoom)):
                renderer.update_scene(sample.data,camera=c)
                canvas.paste(Image.fromarray(renderer.render()),(side*512,0))
            speed={1:"20 倍慢放",10:"2 倍慢放",200:"10 倍快放"}[stride]
            stamp=f"发射后 {t*.002:+.3f} 秒    {speed}"
            ImageDraw.Draw(canvas).text((14,520),stamp+"     全景 / 局部放大",font=font,fill="white")
            writer.append_data(np.asarray(canvas))
            count+=1
        for a in warm:st.step_legal(lead,a,after_substep=frame)
        st.launch_ball(lead,**spec)
        def before(s):
            if s.data.time<=sim.data.time+1e-9:frame(s)
        for a in pre:
            st.step_legal(lead,a,after_substep=before)
            if lead.data.time>=sim.data.time-1e-9:break
        j=len(pre)
        while lead.data.time < sim.data.time-1e-9:
            st.step_legal(lead,carry(lead,target(j)),after_substep=before)
            j+=1
        step=st.step_legal
        def with_render(s,a):
            return step(s,a,after_substep=frame)
        with patch.object(st,"step_legal",with_render),recovery_opening(10):
            ok,actual,monitor=rescue(fork(sim),lambda s,j:seq[j] if j<len(seq) else hold_action(1))
    assert ok
    np.testing.assert_array_equal(actual,seq)
    np.testing.assert_array_equal(monitor.rows,post)
    with io.get_reader(dest) as reader:
        assert reader.get_meta_data()["fps"]==25 and reader.count_frames()==count
    print(group,count)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("test",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    st.init(mp.Lock())
    render(a.test,a.out)
