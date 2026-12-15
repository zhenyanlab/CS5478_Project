"""Unaltered action replay. Only the display cameras differ from the observation stream."""
import sys,csv,hashlib,json
from pathlib import Path
import fresh108 as f
import encode109 as render
from fresh108 import np,st,mp
from pack_position_data import read,write,digest
from PIL import Image

def trace(folder,row):
    i=row['index'];t=row['release']
    ticks=sorted(set(range(t-700,t,10))|set(range(t-60,t,2)))
    snaps,arr,meta=f.transport(row['seed'],ticks)
    b=snaps[t][0]
    assert meta['release']==t and meta['hit']['tick']==row['hit']['tick']
    assert hashlib.sha256(np.r_[b.data.qpos,b.data.qvel].tobytes()).hexdigest()==row['state_sha']
    q={k-t:snaps[k][0].data.qpos.copy() for k in ticks}
    q[0]=b.data.qpos.copy()
    center=b.data.xpos[b.ids.object_body].copy()
    log=[]
    def obs(s):
        log.append(f.fast_contact(s))
        if len(log)%2==0:q[len(log)]=s.data.qpos.copy()
    with np.load(folder/f'{i}.npz') as z:
        for k in ('contacts','pre','approach'):np.testing.assert_array_equal(z[k],arr[k])
        with f.recovery_opening(10):
            for u in z['model_actions']:st.step_legal(b,u,after_substep=obs)
            if row['model']['caught']:
                for u in z['model_extra']:st.step_legal(b,u,after_substep=obs)
        n=len(z['model_post'])
        np.testing.assert_array_equal(log[:n],z['model_post'])
        if row['model']['caught']:
            for u in z['model_fixed']:st.step_legal(b,u,after_substep=obs)
            np.testing.assert_array_equal(log[n-1:n+500],z['model_hold'])
    return q,center

def movie(out,data,name,keys,slow,ctx):
    import av
    src=out/'eval'/data['run']
    path=out/(name+'.mp4');tmp=out/(name+'.part.mp4')
    s,renderer,wide=ctx
    n=0;clips=[]
    with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as c:
        v=c.add_stream('libx264',rate=50);v.width=1024 if slow else 512;v.height=512
        v.pix_fmt='yuv420p';v.options={'crf':'15','preset':'veryfast'};v.thread_count=3
        for i in keys:
            r=data['rows'][i];m=r['model']
            q,center=trace(src,r)
            close=render.mjv_camera_from_preset(dict(lookat=center+np.array([0,0,-.045]),distance=.52,azimuth=122,elevation=-13))
            start=n
            for tick in (range(-60,min(230,max(q))+1,2) if slow else range(-700,max(q)+1,10)):
                s.data.qpos[:]=q[tick]
                render.mujoco.mj_forward(s.model,s.data)
                renderer.update_scene(s.data,camera=wide)
                rgb=renderer.render()
                if slow:
                    renderer.update_scene(s.data,camera=close)
                    rgb=np.concatenate([rgb,renderer.render()],axis=1)
                assert np.ptp(rgb)>30
                frame=av.VideoFrame.from_ndarray(rgb,format='rgb24');frame.pts=n
                for packet in v.encode(frame):c.mux(packet)
                n+=1
            category='稳接一秒' if m['stable'] else '夹回后失稳' if m['active'] else '未满足主动重抓' if m['caught'] else '未夹到'
            clips.append([i,start/50,n/50,(start+(30 if slow else 70))/50,category,int(r['eligible']),m['ms'] if m['caught'] else '',m.get('first_loss_ms')])
            print(name,i,n,flush=True)
        for packet in v.encode(None):c.mux(packet)
    with av.open(str(tmp)) as c:
        assert c.streams.video[0].frames==n
        count=0
        for j,frame in enumerate(c.decode(video=0)):
            assert frame.pts*frame.time_base*50==j and frame.width==(1024 if slow else 512) and frame.height==512
            if j%50==0:assert np.ptp(frame.to_ndarray(format='rgb24'))>30
            if slow and j==50:Image.fromarray(frame.to_ndarray(format='rgb24')).save(out/'preview.png')
            count+=1
        assert count==n
    tmp.replace(path)
    with path.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as h:
        csv.writer(h).writerows([['测试编号','开始秒','结束秒','脱手秒','结果','专家可稳接','夹回毫秒','失稳毫秒'],*clips])
    return dict(name=path.name,sha=digest(path),frames=n,duration=n/50,ids=keys)

def main(out,lib):
    sys.path.insert(0,lib)
    data=read(out/'results.json')
    assert data['model']==digest(out/'catch.pt') and data['summary']==f.summarize(data['rows'])
    assert data['run']=='9b2f00b43a282073c724cd677bb09c52'
    ctx=render.create()
    try:
        movies=[movie(out,data,'replay-real-time',list(range(29,38)),False,ctx),
                movie(out,data,'replay-5x-slower',[29,49,51,31,6],True,ctx)]
    finally:ctx[1].close()
    write(out/'movies.json',movies);print(movies,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
