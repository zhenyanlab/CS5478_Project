"""Render selected black-screen trials from recorded actions, never re-run a policy."""
import sys
from pathlib import Path
from film116 import trace, render, np, read, write, digest
from check_black119 import check_gate
from PIL import Image, ImageDraw, ImageFont

def run(out,lib):
    sys.path.insert(0,lib)
    import av
    root,=(out/'eval').glob('*/plan.json')
    folder=root.parent
    assert read(root)['model']==digest(out.parent/'catch.pt')
    sim,r,wide=render.create()
    title=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',27)
    reg=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    temp=out/'examples.part.mp4'
    target=out/'examples.mp4'
    clips=[];n=0
    try:
        with av.open(str(temp),'w',options={'movflags':'+faststart'}) as file:
            v=file.add_stream('libx264',rate=50)
            v.width=1280;v.height=640;v.pix_fmt='yuv420p'
            v.thread_count=3;v.options={'crf':'15','preset':'veryfast'}
            for i,label in [(3,'未夹到'),(1,'夹回后失稳'),(29,'空中稳接一秒')]:
                row=read(folder/f'{i}.json')
                assert row['eligible']
                m=row['model']
                with np.load(folder/f'{i}.npz') as z:
                    calls=check_gate(z)
                    peak=int(z['rgb_audit'][:,2].max())
                    assert peak==0
                q,center=trace(folder,row)
                near=render.mjv_camera_from_preset(dict(lookat=center,distance=.33,azimuth=102,elevation=-8))
                event=m['ms'];first=n
                canvas=Image.new('RGB',(1280,640),'#0e1c29')
                draw=ImageDraw.Draw(canvas)
                draw.text((26,10),'V119    /    黑屏推理实验      ·      物理重放',font=title,fill='#edf7ff')
                draw.text((1248,12),f'试验  {i:03d}     /     {label}',anchor='ra',font=title,fill='#63eaca')
                draw.text((1152,92),'模型图像输入',anchor='ma',font=title,fill='white')
                draw.rectangle((1050,155,1253,358),fill='black',outline='#526675',width=2)
                for j,text in enumerate(['连续 8 帧全黑',f'最大像素值  {peak}',f'共 {calls} 次推理']):
                    draw.text((1152,383+j*41),text,anchor='ma',font=reg,fill='#c6d9ea')
                draw.text((22,591),'左侧画面仅供观察    /    模型仍接收机器人状态、触觉与步号',font=reg,fill='#c6d9ea')
                for tick in sorted(q):
                    slow=-50<=tick<=min(event//2+55,200)
                    if not slow and tick%10:continue
                    sim.data.qpos[:]=q[tick]
                    render.mujoco.mj_forward(sim.model,sim.data)
                    obj=sim.data.xpos[sim.ids.object_body]
                    hand=sim.data.xpos[sim.ids.hand_body]+.103*sim.data.xmat[sim.ids.hand_body].reshape(3,3)[:,2]
                    near.lookat[:]=.56*obj+.44*hand+[0,0,.009]
                    near.distance=max(.302,.21+1.6*np.linalg.norm(obj-hand))
                    for x,lens in [(0,wide),(512,near)]:
                        r.update_scene(sim.data,camera=lens)
                        canvas.paste(Image.fromarray(r.render()),(x,60))
                    draw.rectangle((737,575,1279,639),fill='#0e1c29')
                    draw.text((1248,589),f'脱手时刻  {2*tick:+d} ms      '+('5 倍慢放' if slow else '原速'),font=reg,fill='#ffc788',anchor='ra')
                    if i==29 and tick==18:canvas.save(out/'example.png')
                    f=av.VideoFrame.from_ndarray(np.asarray(canvas),format='rgb24');f.pts=n
                    for packet in v.encode(f):file.mux(packet)
                    n+=1
                clips.append(dict(index=i,begin=first/50,end=n/50,peak=peak,forwards=calls))
            for packet in v.encode(None):file.mux(packet)
    finally:r.close()
    with av.open(str(temp)) as file:
        for j,f in enumerate(file.decode(video=0)):
            assert f.pts*f.time_base*50==j
            if j%25==0:
                a=f.to_ndarray(format='rgb24')
                assert a[180:320,1080:1220].max()<6 and a[60:572,:1024].std()>12
        assert j+1==n
    temp.replace(target)
    write(out/'movie.json',dict(sha=digest(target),examples=clips,seconds=n/50))
    print(n/50,clips)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
