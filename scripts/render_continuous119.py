"""Render one time-ordered trace, two synchronized cameras, no overlays or interpolation."""
import sys,csv
from pathlib import Path
import encode109 as render
from encode109 import np,mujoco,Image,read,write,digest

def validate(folder):
    src=read(folder/'source.json')
    assert src['model']==digest(folder.parent/'catch.pt') and src['trace']==digest(folder/'trace.npz')
    events=read(folder/'takes.json')
    with np.load(folder/'trace.npz') as z:
        ts,q,c=z['times'],z['q'],z['ct']
        assert len(ts)==len(q)==len(c)==sum(z['limits'])
        np.testing.assert_allclose(np.diff(ts),.002,rtol=0,atol=1.e-8)
        assert np.isfinite(q).all() and np.isfinite(z['cmds']).all()
        assert (z['cmds'][np.isin(z['modes'],['impact','move']),6]>.999).all()
        for ev in events:
            assert ev['spec']['ball_mass_kg']==.08
            launch,hit,release,event,end=[int(np.argmin(abs(ts-ev[k]))) for k in ('launch','hit','release','event','end')]
            assert launch<hit<release<event<end and c[hit,2] and not c[release,:2].any()
            assert c[launch:hit,3].all()
            if ev['pickup']:
                assert c[event,1] and c[end,3] and not c[end,1]
            else:
                m=ev['model']
                assert m['stable'] and m['active'] and m['gap_mm']>=1 and m['free_ms']>=20
                assert end-event>=500 and c[event:event+501,3].all() and not c[event:event+501,1].any()
    return events,ts,q

def run(folder,lib):
    sys.path.insert(0,lib)
    import av
    events,ts,q=validate(folder)
    s,renderer,wide=render.create()
    close=render.mjv_camera_from_preset(dict(lookat=[.5,0,.45],distance=.60,azimuth=128,elevation=-15))
    class Movie:
        def __init__(self,name):
            self.path=folder/(name+'.mp4');self.n=0
            self.temp=self.path.with_suffix('.part.mp4')
            self.file=av.open(str(self.temp),'w',options={'movflags':'+faststart'})
            self.stream=self.file.add_stream('libx264',rate=50)
            self.stream.width=1024;self.stream.height=512;self.stream.pix_fmt='yuv420p'
            self.stream.thread_count=3;self.stream.options={'crf':'15','preset':'veryfast'}
        def add(self,rgb):
            frame=av.VideoFrame.from_ndarray(rgb,format='rgb24');frame.pts=self.n
            for p in self.stream.encode(frame):self.file.mux(p)
            self.n+=1
        def finish(self):
            for p in self.stream.encode(None):self.file.mux(p)
            self.file.close()
            with av.open(str(self.temp)) as file:
                assert file.streams.video[0].frames==self.n
                for i,frame in enumerate(file.decode(video=0)):
                    assert frame.pts*frame.time_base*50==i and (frame.width,frame.height)==(1024,512)
                    if i%50==0:assert np.ptp(frame.to_ndarray(format='rgb24'))>30
                assert i+1==self.n
            self.temp.replace(self.path)
            return dict(file=self.path.name,sha=digest(self.path),frames=self.n,seconds=self.n/50)
    real=Movie('continuous');slow=Movie('continuous-detail')
    marks=[int(np.argmin(abs(ts-e['hit']))) for e in events]
    indices=[]
    for n in range(9,len(q),10):
        nearby=any(e['launch']-.09<ts[n]<e['event']+.15 for e in events)
        indices.extend(range(n,n+10,2) if nearby else [n])
    indices=[i for i in indices if i<len(q)]
    try:
        for j,i in enumerate(indices):
            s.data.qpos[:]=q[i];mujoco.mj_forward(s.model,s.data)
            obj=s.data.xpos[s.ids.object_body]
            h=s.data.xpos[s.ids.hand_body]+.103*s.data.xmat[s.ids.hand_body].reshape(3,3)[:,2]
            close.lookat[:]=.6*obj+.4*h
            close.distance=max(.56,1.6*np.linalg.norm(obj-h)+.29)
            renderer.update_scene(s.data,camera=wide);left=renderer.render()
            renderer.update_scene(s.data,camera=close);right=renderer.render()
            rgb=np.concatenate([left,right],axis=1)
            if i%10==9:real.add(rgb)
            slow.add(rgb)
            if min(abs(i-k) for k in marks)<=1:
                Image.fromarray(rgb).save(folder/f'hit-{np.argmin(np.abs(np.array(marks)-i))+1}.png')
            if j%250==0:print(j,len(indices),round(ts[i],3),flush=True)
    finally:renderer.close()
    assert real.n==len(q)//10 and slow.n==len(indices)
    report=[real.finish(),slow.finish()]
    write(folder/'movies.json',report)
    with (folder/'timeline.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(['轮次','原速撞击秒','局部慢放撞击秒','脱手秒_仿真','夹回或落地秒_仿真','结果'])
        for i,(m,ev) in enumerate(zip(marks,events),1):
            w.writerow([i,round(ev['hit'],3),np.argmin(abs(np.array(indices)-m))/50,round(ev['release'],3),
                        round(ev['event'],3),'落地再拾取' if ev['pickup'] else '空中稳接一秒'])
    print(report)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
