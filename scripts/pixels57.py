"""Measure the same visible object silhouette at different sampling resolutions."""
from state56 import *
from train_moving import rebuild
from training.whole_frame import WholeHistory
from training.cylinder_fusion import extract_views
from PIL import Image

def measure(mask,n):
    alpha=np.asarray(Image.fromarray(mask.astype(np.float32)).resize((n,n),Image.Resampling.BOX))
    y,x=np.where(alpha>=.5)
    yy,xx=np.indices(alpha.shape)
    if not alpha.sum():return dict(area=0)
    return dict(area=float(alpha.sum()),solid=len(x),w=int(np.ptp(x)+1) if len(x) else 0,h=int(np.ptp(y)+1) if len(y) else 0,
                uv=[float((a*alpha).sum()/alpha.sum()) for a in (xx,yy)])

def group(job):
    root,g=job;test=root/'fresh56';p=test/'test'/str(g);rows=[]
    init,warm=rebuild(p)
    for c in read(test/'frozen.json'):
        if c['group']!=g:continue
        k=c['id'];s=fork(init);r=read(p/'cases.json')[k]
        for a in warm:st.step_legal(s,a)
        st.launch_ball(s,**r['spec'])
        with np.load(p/f'{k}.npz') as z:pre=z['pre']
        for a in pre[:-1]:st.step_legal(s,a)
        sensor=WholeHistory(camera=SPHERE_CAMERA)
        render=mujoco.Renderer.render
        def capture(renderer,*args,**kwargs):
            raw=render(renderer,*args,**kwargs)
            capture.raw=raw.copy()
            return raw
        pair=[]
        try:
            for j in range(2):
                prev=pre[-1] if j else hold_action(1)
                with patch.object(mujoco.Renderer,'render',capture):sensor.capture(s,prev)
                np.testing.assert_array_equal(sensor.frames[-1],extract_views(capture.raw,[0,0])[0][:,:128])
                renderer=sensor.renderer;renderer.enable_segmentation_rendering()
                seg=renderer.render().copy();renderer.disable_segmentation_rendering()
                obj=(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:,:,0],np.flatnonzero(s.model.geom_bodyid==s.ids.object_body))
                pair.append({str(n):measure(obj,n) for n in (128,256)})
                if not j:st.step_legal(s,pre[-1])
            folder=root/'whole57'/'frames';folder.mkdir(exist_ok=True)
            Image.fromarray(sensor.frames[-1]).save(folder/f'{g}_{k}.png')
            Image.fromarray(capture.raw).resize((256,256),Image.Resampling.BILINEAR).save(folder/f'{g}_{k}_256.png')
        finally:sensor.close()
        rows.append(dict(**c,pair=pair))
    return rows

if __name__=='__main__':
    root=Path(sys.argv[1]);rows=[]
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        for batch in pool.imap_unordered(group,[(root,g) for g in read(root/'fresh56/plan.json')['ids']]):rows.extend(batch)
    assert len(rows)==68
    save(root/'whole57'/'pixels.json',rows)
    for n in ('128','256'):
        v=[]
        for r in rows:
            a,b=[p[n] for p in r['pair']]
            if 'uv' in a and 'uv' in b:v.append([b['w'],b['h'],b['area'],b['solid'],np.linalg.norm(np.subtract(b['uv'],a['uv']))])
        print(n,len(v),np.percentile(v,[0,10,50,90,100],axis=0),sum(x[-1]<1 for x in v))
