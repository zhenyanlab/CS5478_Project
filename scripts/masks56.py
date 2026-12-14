"""Use MuJoCo segmentation only to audit the green detector. Never feed masks to the policy."""
from state56 import *
from training.cylinder_fusion import CylinderFusionHistory

def inspect(s):
    sensor=CylinderFusionHistory(camera=SPHERE_CAMERA)
    try:
        sensor.capture(s,hold_action(1))
        mask=sensor.last_debug['mask'];scene=sensor.renderer.scene
        uv=project_point(scene,s.data.xpos[s.ids.object_body])
        sensor.renderer.enable_segmentation_rendering()
        seg=sensor.renderer.render().copy()
        obj=(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:,:,0],np.flatnonzero(s.model.geom_bodyid==s.ids.object_body))
        y,x=np.where(mask)
        return dict(pixels=int(mask.sum()),object_pixels=int(obj.sum()),overlap=int((mask&obj).sum()),
                    error=float(np.linalg.norm([x.mean()-uv[0],y.mean()-uv[1]])) if len(x) else None)
    finally:sensor.close()

def run(job):
    root,src,g,cases=job;test=src=='fresh56';p=root/src/('test' if test else 'train')/str(g)
    table=read(p/'cases.json');rows=[]
    for key,indices in cases.items():
        if test:
            s=restore(p,table[int(key)])
            rows.append(dict(group=g,id=key,**inspect(s)))
        else:
            _,_,k,f=locate(root,key);s=restore(p,table[k])
            with np.load(f) as z:actions=z['actions'];skip=int(z['skip']) if 'skip' in z else 0
            with recovery_opening(10):
                for j,a in enumerate(actions):
                    if j-skip in indices:rows.append(dict(name=key,j=j-skip,**inspect(s)))
                    st.step_legal(s,a)
    return test,rows

if __name__=='__main__':
    root=Path(sys.argv[1]);out=root/'diag56';groups={}
    for c in read(root/'fresh56/frozen.json'):groups.setdefault(('fresh56',str(c['group'])),{})[c['id']]=[]
    for r in read(out/'outliers.json'):
        src,g,_,_=locate(root,r['name']);groups.setdefault((src,g),{}).setdefault(r['name'],[]).append(r['j'])
    data={'initial':[],'outliers':[]}
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        for test,rows in pool.imap_unordered(run,[(root,*k,v) for k,v in groups.items()]):
            data['initial' if test else 'outliers'].extend(rows)
    assert len(data['initial'])==len(read(root/'fresh56/frozen.json'))
    assert len(data['outliers'])==len(read(out/'outliers.json'))
    save(out/'masks.json',data)
    for k,rows in data.items():print(k,len(rows),sum(r['overlap']==0 for r in rows),sum(r['object_pixels']==0 for r in rows))
