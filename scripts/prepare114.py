"""Verify all rotation demonstrations and create causal training tensors without privileged inputs."""
from pathlib import Path
import io,sys,json,zipfile,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prep110 import g,np,mujoco,reconstruct,table,pool,timestamps,digest
from merge109 import chunk,encode
import settle111 as hold
from targets113 import geometry

def init(lock,lib):
    global av
    sys.path.insert(0,lib)
    import av
    hold.init(lock)

def snapshot(b):
    obj,axis,h,v=geometry(b)
    s=g.fork(b);m,d,ids=s.model,s.data,s.ids
    mujoco.mj_forward(m,d)
    R=d.xmat[ids.hand_body].reshape(3,3)
    vel=np.empty(6)
    mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,ids.object_body,vel,0)
    # The cylinder's two ends are interchangeable; canonicalize toward the tool.
    if axis@R[:,2]<0:axis=-axis
    return obj,axis,h,v,R.copy(),vel[:3].copy()

def prepare(job):
    out,i=job
    part=out/'prepared'/f'{i}.npz'
    if part.exists():return i
    src=out/'chunks'/f'{i}.zip'
    doc=chunk(src)
    xy=[];act=[];im=[];truth=[];checks=[]
    with zipfile.ZipFile(src) as z:
        for row in doc['rows']:
            key=int(row[0])-109000000
            with np.load(out/'raw'/f'{key}.npz') as a:d=dict(a)
            video,ff,cmd=[z.read(k) for k in row[20:23]]
            frames=table(ff)[1:];co=np.asarray([x[4:] for x in table(cmd)[1:]],float)
            rec=[]
            x,u,gap=reconstruct(d,co,row,{int(r[2]):r for r in frames},seven=True,inspect=lambda b:rec.append(snapshot(b)))
            assert gap>=1 and len(rec)==len(u)+1 and np.linalg.norm(u[:,3:6],axis=1).max()>=.02
            obj,axis,grip,_,R,_=rec[-1]
            delta=obj-grip;radial=delta-axis*(axis@delta)
            y=np.stack([np.r_[o-h,v,obj-h,delta,radial,(int(row[7])-20*j)*.001,rot.T@a,rot.T@omega]
                        for j,(o,a,h,v,rot,omega) in enumerate(rec[:-1])])
            assert y.shape==(len(u),22) and np.isfinite(y).all() and np.allclose(np.linalg.norm(y[:,16:19],axis=1),1.)
            wanted=set(timestamps(len(u)));seq=[]
            with av.open(io.BytesIO(video)) as v:
                v.streams.video[0].thread_count=1
                for f,r in zip(v.decode(video=0),frames,strict=True):
                    assert f.pts*f.time_base*1000==int(r[1]) and f.width==f.height==256
                    if int(r[2]) in wanted:seq.append(f.to_ndarray(format='rgb24'))
            rgb=np.stack(seq)
            assert len(rgb)==len(u)+7
            hframes,hx,_,_=hold.replay(d,row,cmd)
            xy.append(np.vstack([x,hx]));act.append(np.vstack([u,d['outcome_actions'][:10]]))
            im.append(pool(np.concatenate([rgb,hframes])));truth.append(y.astype(np.float32))
            if key==114001:np.savez(out/'example.npz',rgb=rgb[None,:8],state=x[None,:8],step=np.array([0]))
            movement=np.degrees(np.arccos(np.clip((np.trace(R.T@rec[0][4])-1)/2,-1,1)))
            k=len(d['hist'])-int(d['t'])+int(d['h'])-1
            b=g.restore(d['x'],d['R']);addr=b.model.jnt_qposadr[b.ids.arm_jnt]
            history=hashlib.sha256(co[max(0,len(d['warm'])+(int(d['t'])+9)//10-8):len(d['warm'])+(int(d['t'])+9)//10].tobytes()).hexdigest()
            checks.append([int(row[0]),len(u),gap,movement,np.linalg.norm(u[:,3:6],axis=1).max(),int(key==doc['checked']),history,*d['hist'][k,addr]])
    with part.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,obs=np.concatenate(xy),u=np.concatenate(act),rgb=np.concatenate(im),y=np.concatenate(truth),
                            audit=np.array(checks),sha=[r[23] for r in doc['rows']])
    part.with_suffix('.tmp').replace(part)
    return i

def publish(out):
    base=out.parent/'round110/train-index.csv'
    header,*old=table(base.read_bytes())
    batches=[];rows=[];audit=[];starts=list(range(114001,114501,25))
    for start in starts:
        batch=chunk(out/'chunks'/f'{start}.zip')
        assert len(batch['rows'])==25
        rows.extend(batch['rows'])
        p=out/'prepared'/f'{start}.npz'
        with np.load(p) as z:
            assert z['sha'].tolist()==[r[23] for r in batch['rows']]
            audit.extend(z['audit'].tolist())
        batches.append(p)
    assert len(rows)==500 and sum(int(r[5]) for r in audit)==20
    for k in (0,23,24):
        assert len(set(str(r[k]) for r in old+rows))==len(old)+500
    assert len(set(r[6] for r in audit))==len(set(tuple(r[7:]) for r in audit))==500
    assert all(a[0]==r[0] and int(a[1])==r[8] for a,r in zip(audit,rows,strict=True))
    for r in rows:r[2]='独立随机旋转专家'
    index=encode([header,*rows])
    check=encode([['编号','追抓步数','完全脱离最大间隙mm','追抓手腕净转角度','最大旋转指令范数','随机抽中','最近8条指令哈希',*[f'关节{i+1}' for i in range(7)]],*audit])
    path=out/'rotation500.tmp'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('index.csv',index);z.writestr('audit.csv',check)
        for i in starts:
            with zipfile.ZipFile(out/'chunks'/f'{i}.zip') as src:
                for name in src.namelist():
                    if name!='records.json':z.writestr(name,src.read(name))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())==1502
        assert z.read('index.csv')==index and z.read('audit.csv')==check
        for r in rows:
            assert all(z.getinfo(k).file_size>0 for k in r[20:23]) and hashlib.sha256(z.read(r[20])).hexdigest()==r[24]
    path.replace(out/'rotation500.zip')
    (out/'audit.csv').write_bytes(check);(out/'index.csv').write_bytes(index)
    with zipfile.ZipFile(out/'features.zip','w') as z:
        for p in batches:z.write(p,p.name)
    print('verified',len(rows),'steps',sum(r[8] for r in rows),'median degrees',np.median([float(a[3]) for a in audit]),flush=True)
    for file in ('rotation500.zip','features.zip'):print(file,digest(out/file),flush=True)

def main(out,lib,limit):
    (out/'prepared').mkdir(exist_ok=True)
    starts=list(range(114001,114501,25))
    if limit==-3:return publish(out)
    if limit==-2:starts=starts[8:]
    elif limit==-1:starts=starts[:8]
    elif limit:starts=starts[:limit]
    tm=time.time()
    with g.mp.Pool(3,init,(g.mp.Lock(),lib)) as p:
        for i in p.imap_unordered(prepare,[(out,k) for k in starts]):print('batch',i,round(time.time()-tm,1),flush=True)
    if not limit:publish(out)
    if limit==-2:
        with zipfile.ZipFile(out/'remote-prepared.zip','w') as z:
            for k in starts:z.write(out/'prepared'/f'{k}.npz',f'{k}.npz')
        print(digest(out/'remote-prepared.zip'))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
