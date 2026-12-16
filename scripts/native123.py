"""Replay audited decision states at native 1024; never replace the original corpus."""
from pathlib import Path
import os,sys,math,time,hashlib,json,zipfile,multiprocessing as mp
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
from PIL import Image

def project():
    a,t=map(math.radians,[115,-15])
    forward=np.array([math.cos(t)*math.cos(a),math.cos(t)*math.sin(a),math.sin(t)])
    right=np.array([math.sin(a),-math.cos(a),0.])
    up=np.cross(right,forward)
    # Positive image y points down. The only input to this projection is robot FK.
    axes=np.array([right,-up,forward])
    center=np.array([.24,0.,.42])-1.60*forward
    return center,axes,512/math.tan(math.pi/8)

def xy(obs):
    pos,rot,f=project()
    uvz=(obs[:,48:51].astype(float)-pos)@rot.T
    return np.clip(np.rint(512+f*uvz[:,:2]/uvz[:,2:]).astype(int),48,976)

def init(root,lock):
    global base,p,ctx
    base=Path(root)
    sys.path.insert(0,str(base/'forecast115'))
    import prepare115 as p
    with lock:
        s,renderer,cam=p.encode109.create()
        renderer.close()
        s.model.vis.global_.offwidth=s.model.vis.global_.offheight=1024
        renderer=p.encode109.mujoco.Renderer(s.model,height=1024,width=1024)
        ctx=s,renderer,cam

def render(q):
    s,r,cam=ctx
    s.data.qpos[:]=q
    p.encode109.mujoco.mj_forward(s.model,s.data)
    r.update_scene(s.data,camera=cam)
    return r.render()

def part(k):
    src=base/('wrist114' if k<115001 else 'forecast115')
    dest=base/'native123'/f'{k}.npz'
    if dest.exists():return k
    with np.load(base/'forecast115'/'prepared'/dest.name) as a:
        x=a['obs'];u=a['u'];ids=a['audit'][:,0].astype(int)
    j=pos=0;global_view=[];tiles=[];centers=xy(x)
    with zipfile.ZipFile(src/'chunks'/f'{k}.zip') as z:
        rows=json.loads(z.read('records.json'))['rows']
        assert len(rows)==len(ids)==25
        for row,i in zip(rows,ids):
            assert int(row[0])==i
            with np.load(src/'raw'/f'{i-109000000}.npz') as a:d=dict(a)
            n=len(d['cmd'])
            frames=p.table(z.read(row[21]))[1:]
            co=np.array([v[4:] for v in p.table(z.read(row[22]))[1:]],float)
            q=list(d['hist'][-71:-1:10])+list(d['chase'])
            def grid(t,b,obs):
                if obs is not None:
                    np.testing.assert_allclose(obs,x[pos+len(q)],atol=1e-6)
                    q.append(b.data.qpos.copy())
            history,actions,gap=p.reconstruct(d,co,row,{int(f[2]):f for f in frames},seven=True,grid=grid)
            assert len(q)==n+17 and gap>=1.
            np.testing.assert_array_equal(np.vstack([actions,d['outcome_actions'][:10]]),u[j:j+n+10])
            np.testing.assert_allclose(x[pos:pos+n+7],history,atol=1e-6)
            example=[]
            for t,state in enumerate(q):
                img=render(state)
                assert img.shape==(1024,1024,3) and img.dtype==np.uint8
                cx,cy=centers[pos+t]
                tiles.append(img[cy-48:cy+48,cx-48:cx+48].copy())
                low=np.asarray(Image.fromarray(img).reduce(16))
                global_view.append(low)
                if t==0:
                    s,r,cam=ctx
                    np.testing.assert_allclose(np.mean([c.pos for c in r.scene.camera],0),project()[0],atol=1e-6)
                    np.testing.assert_allclose(s.data.qpos[s.model.jnt_qposadr[s.ids.arm_jnt]],x[pos+t,34:41],atol=1e-6)
                    assert abs(s.model.vis.global_.fovy-45)<1e-5
                if i in [109114001,109114201] and t<8:example.append(img.copy())
            if example:
                np.savez_compressed(dest.parent/'example.npz',rgb=np.stack(example)[None],state=x[None,pos:pos+8],step=np.array([0]))
            pos+=n+17;j+=n+10
    assert pos==len(x) and j==len(u)
    # Temporal differencing is lossless modulo 256. No interpolation or codec.
    ga=np.stack(global_view);gt=np.stack(tiles)
    payload=hashlib.sha256(ga.tobytes()+gt.tobytes()).hexdigest()
    ga[1:]-=ga[:-1];gt[1:]-=gt[:-1]
    with dest.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,low=ga,tile=gt,ids=ids,checksum=payload,centers=centers)
    dest.with_suffix('.part').replace(dest)
    return k

if __name__=='__main__':
    root=Path(sys.argv[1]);side=sys.argv[2]
    (root/'native123').mkdir(exist_ok=True)
    plan=json.loads((root/'forecast115/plan.json').read_bytes())
    todo=[i for i,d,_ in plan['batches'] if (d=='local')==(side=='local') and not (root/'native123'/f'{i}.npz').exists()]
    start=time.time()
    with mp.Pool(int(sys.argv[3]),init,(root,mp.Lock())) as pool:
        for j,k in enumerate(pool.imap_unordered(part,todo),1):
            if j<3 or j%10==0 or j==len(todo):print(k,j,len(todo),round(time.time()-start,2),flush=True)
