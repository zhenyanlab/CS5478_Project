"""Render measured simulation states. Detail camera for viewers only."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,mujoco,imageio.v2 as io
from PIL import Image,ImageDraw,ImageFont
from envs.simulation.sphere_drop_scene import make_cylinder_sim
from visualization.camera import mjv_camera_from_preset

def verify(p):
    z=dict(np.load(p/'trace.npz'));e=json.loads((p/'events.json').read_text());a=np.load(p/'physics.npy')
    assert len(a)==10*len(z['q'])
    np.testing.assert_allclose(np.diff(a[:,0]),.002,atol=1e-9)
    assert len(e)==5 and min(np.linalg.norm(np.diff([x['pose'] for x in e],axis=0),axis=1))>.15
    for j,x in enumerate(e):
        b=a[x['frame']*10:x['end']*10]
        assert np.convolve(((b[:,1]+b[:,2])==0).astype(int),np.ones(10),'valid').max()==10
        if x['held']:assert not b[:,2].any() and len(b)>=6000 and b[-6000:,3].all()
        else:
            assert b[:,2].any() and j+1<len(e)
            k=e[j+1]['frame']-1
            assert z['bil'][k] and z['obj'][k,2]>.35 and 'Lift' in z['stage'][x['end']:k]
    return z,e

def render(p):
    z,e=verify(p);sim,_=make_cylinder_sim();m,d=sim.model,sim.data
    m.vis.global_.offwidth=720;m.vis.global_.offheight=576
    cam=mjv_camera_from_preset(dict(lookat=[.32,0,.33],distance=1.23,azimuth=101,elevation=-18))
    detail=mjv_camera_from_preset(dict(lookat=[.5,0,.4],distance=.43,azimuth=115,elevation=-13))
    font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
    title,body=font(28),font(21)
    names=dict(Approach='地面定位',Align='对准圆柱',Descend='下降',Grip='夹紧',Lift='重新抬起',Move='换到下一个位置',Carry='准备松手',Release='松手',Chase='模型追赶',Hold='接住后保持',Finish='本轮结束')
    timeline=[]
    with mujoco.Renderer(m,height=576,width=720) as r,io.get_writer(p/'retry.mp4',fps=50,codec='libx264',quality=8,macro_block_size=2,ffmpeg_params=['-preset','veryfast']) as w:
        for i,q in enumerate(z['q']):
            d.qpos[:]=q;mujoco.mj_forward(m,d)
            adr=m.jnt_qposadr[sim.ids.object_jnt]
            np.testing.assert_allclose(d.xpos[sim.ids.object_body],q[adr:adr+3],atol=1e-12,rtol=0)
            stage=z['stage'][i];n=int(z['round'][i]);done=sum(x['held'] and i>=x['end']-1 for x in e)
            slow=any(x['frame']-5<=i<x['frame']+24 for x in e)
            canvas=Image.new('RGB',(1152,648),'#121d2a')
            r.update_scene(d,camera=cam);canvas.paste(Image.fromarray(r.render()),(0,72))
            detail.lookat[:]=z['obj'][i]*.67+z['hand'][i]*.33
            r.update_scene(d,camera=detail);canvas.paste(Image.fromarray(r.render()).resize((432,346)),(720,72))
            draw=ImageDraw.Draw(canvas)
            draw.text((24,14),f'第 {n} / 5 次松手     {names[stage]}',font=title,fill='white')
            draw.text((736,18),f'仿真 {(i+1)/50:05.2f} 秒     '+('5 倍慢放' if slow else '正常速度'),font=body,fill='#82e4fc')
            draw.text((744,440),'观察特写     空中接稳 '+str(done)+' 次',font=title,fill='white')
            note='地面捡取使用仿真位置引导' if stage in ('Approach','Align','Descend','Grip','Lift') else '空中追赶使用图像和机械臂状态'
            draw.text((744,510),note,font=body,fill='#a9c4db')
            misses=[j+1 for j,x in enumerate(e) if x['ground'] and i>=x['end']-1]
            if misses:draw.text((744,562),f'第 {misses[-1]} 次落地，捡起后继续尝试',font=body,fill='#ffd47e')
            for _ in range(5 if slow else 1):w.append_data(np.asarray(canvas));timeline.append(i)
    np.save(p/'timeline.npy',timeline)
if __name__=='__main__':render(Path(sys.argv[1]))
