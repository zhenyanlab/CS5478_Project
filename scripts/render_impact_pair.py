"""Compare the second impact with a matched control, sampled every 20 ms."""
from render_impact_retry import verify,Path,sys,np,mujoco,make_cylinder_sim,io,Image,ImageDraw,ImageFont,mjv_camera_from_preset
p=Path(sys.argv[1])
z,e,a,q=verify(p)
x=e[1];k=x['frame'];control=np.load(p/f'control_{k}.npy')
assert x['ground'] and x['hit'] and x['free']
assert np.allclose(control[0],z['q'][k-1])
sim,_=make_cylinder_sim();m,d=sim.model,sim.data
cam=mjv_camera_from_preset(dict(lookat=[.49,.05,.34],distance=1.05,azimuth=155,elevation=-18))
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
with mujoco.Renderer(m,height=480,width=640) as r,io.get_writer(p/'paired.mp4',fps=50,codec='libx264',macro_block_size=2,quality=8) as w:
    for j in range(601):
        slow=j<=25
        c=Image.new('RGB',(1280,600),'#142333');draw=ImageDraw.Draw(c)
        for side in range(2):
            idx=max(0,k*10+j*10-1)
            d.qpos[:]=control[j] if not side else q[idx]
            mujoco.mj_forward(m,d)
            cam.distance=.47 if slow else 1.05
            cam.lookat[:]=[.52,-.115,.57] if slow else [.49,.05,.34]
            r.update_scene(d,camera=cam);c.paste(Image.fromarray(r.render()),(640*side,56))
        draw.text((20,10),'对照组    不发射小球',font=font,fill='white')
        draw.text((660,10),'撞击组    相同初始夹持状态',font=font,fill='#ffca70')
        draw.text((20,552),f'发射后 {j*.02:.2f} 秒     '+('20 倍慢放' if slow else '正常速度'),font=small,fill='white')
        note='小球撞中，圆柱横移' if j<3 else '模型开始追赶' if j<19 else '圆柱落地，随后滚出可达范围'
        draw.text((660,552),note if j else '准备发射',font=small,fill='white')
        if j==1:c.save(p/'pair.jpg')
        for _ in range(20 if slow else 1):w.append_data(np.asarray(c))
with io.get_reader(p/'paired.mp4') as reader:
    assert reader.get_meta_data()['fps']==50
    assert sum(1 for _ in reader)==1095
