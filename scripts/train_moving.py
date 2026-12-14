"""Fine-tune on pursuit corrections. Never label a failed rollout as a catch."""
from moving_dataset import (Path,sys,json,np,mujoco,st,fork,STATE,rescue,sphere_teacher,hold_action)
from impact_retry import CylinderFusionHistory,SPHERE_CAMERA
from models.cylinder_fusion_policy import load_cylinder_fusion_policy,VERSION
import torch,hashlib
BASE=Path('results/cylinder_fusion_20261209')
OLD=BASE/'model/best.pt'

def cases(root,split):
    plan=json.loads((root/'plan.json').read_text())
    for i in range(plan['groups']):
        if (i%4==0)!=(split=='test'):continue
        p=root/split/str(i)
        rows=json.loads((p/'cases.json').read_text())
        assert len(rows)==plan['n']
        for r in rows:
            if r['status'] in ('failed','caught'):yield p,r

from functools import lru_cache
from impact_retry import carry_target
from transport_path import path_for

@lru_cache(maxsize=1)
def rebuild(p):
    seed=json.loads((p.parents[1]/'plan.json').read_text())['seed']
    s=st.prepare(st.plan(seed+int(p.name),1)[0])
    with np.load(p/'start.npz') as f:
        first,target=path_for(f)
        for j in range(first,-10):st.drive(s,target(j))
        actual=np.empty_like(f['state'])
        mujoco.mj_getState(s.model,s.data,actual,STATE)
        np.testing.assert_allclose(actual,f['state'],rtol=0,atol=1e-8)
        return s,f['warm']

def rollout(base,p,r,predict,collect=False,mode='normal',opening=st.TAU_OPEN,record_path=None,extra_state=None,sensor_cls=None,camera_preset=SPHERE_CAMERA):
    initial,warm=rebuild(p)
    s=fork(initial)
    with np.load(p/f"{r['id']}.npz") as f:
        pre,q,c,demo=[f[k] for k in ('pre','q','contacts','actions')]
    assert (pre[:,6]>.999).all() and c[:,2].any() and not c[-10:,:2].any()
    assert not c[:,1].any() and c[:np.argmax(c[:,2]),3].all()
    sensor=(sensor_cls or CylinderFusionHistory)(mode,camera=camera_preset)
    prev=hold_action(1);samples=[];dist=[]
    try:
        for seq in (warm,pre):
            if seq is pre:st.launch_ball(s,**r['spec'])
            for a in seq:
                sensor.capture(s,prev);st.step_legal(s,a);prev=a
        np.testing.assert_allclose(q,s.data.qpos,rtol=0,atol=1e-8)
        def policy(b,j):
            nonlocal prev
            sensor.capture(b,prev);features=sensor.features(record=False)
            if extra_state is not None:features['diagnostic']=extra_state(b)
            a=hold_action(1);a[[0,1,2,6]]=predict(features)
            hand=b.data.xpos[b.ids.hand_body]+b.data.xmat[b.ids.hand_body].reshape(3,3)@[0,0,.103]
            dist.append(float(np.linalg.norm(hand-b.data.xpos[b.ids.object_body])))
            if collect:
                if r['status']=='caught':a=demo[j].copy();label=a
                else:
                    label=sphere_teacher(b,j,gain=45,open_steps=2)
                    label[6]=a[6] # preserve baseline grip target on unsuccessful expert cases
                if j<9:samples.append((features['images'],features['proprio'],label[[0,1,2,6]]))
            prev=a.copy()
            return a
        from post_loss import recovery_opening
        with recovery_opening(opening):ok,actions,m=rescue(s,policy)
        if record_path is not None:
            np.savez_compressed(record_path,actions=actions,post=m.rows,opening=opening)
        if collect and r['status']=='caught':assert ok
        return dict(caught=ok,ground=m.ground,peak_bilateral_ms=int(longest(np.asarray(m.rows)[:,3])*2),
                    distance_mm_early=float(np.mean(dist[:5])*1000)),samples
    finally:sensor.close()

def longest(values):
    edges=np.diff(np.r_[0,values,0])
    return max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0)

def collect(root,base):
    folder=root/'labels';folder.mkdir(exist_ok=True)
    pred=load_cylinder_fusion_policy(OLD,'cuda')[1]
    for p,r in cases(root,'train'):
        dest=folder/f"{p.name}_{r['id']}.npz"
        if dest.exists():continue
        report,samples=rollout(base,p,r,pred,True)
        x,h,y=map(np.stack,zip(*samples))
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,images=x,proprio=h,y=y,source=r['status'])
        tmp.replace(dest);print(dest,len(y),report,flush=True)

def train(root):
    torch.manual_seed(44)
    files=[root/'labels'/f"{p.name}_{r['id']}.npz" for p,r in cases(root,'train')]
    arrays=[]
    for f in files:
        with np.load(f) as z:arrays.append(tuple(z[k] for k in ('images','proprio','y')))
    new=[torch.as_tensor(np.concatenate(v),device='cuda') for v in zip(*arrays)]
    with np.load(BASE/'dataset.npz') as z:
        old=[torch.as_tensor(z['train_'+k],device='cuda') for k in ('images','proprio','y')]
    model=load_cylinder_fusion_policy(OLD,'cuda')[0]
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5)
    out=root/'pilot';out.mkdir()
    curve=[]
    for epoch in range(12):
        model.train();losses=[]
        for idx in torch.randperm(len(new[2]),device='cuda').split(16):
            other=torch.randint(len(old[2]),(len(idx),),device='cuda')
            x,h,y=[torch.cat((a[idx],b[other])) for a,b in zip(new,old)]
            opt.zero_grad();loss=(model(x,h)-y.float()).square().mean()
            if not torch.isfinite(loss):raise ValueError('nonfinite')
            loss.backward();opt.step();losses.append(loss.item())
        curve.append(float(np.mean(losses)));print(epoch,curve[-1],flush=True)
    meta=dict(curve=curve,new_samples=len(new[2]),episodes=len(files),base_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),seed=44)
    torch.save(dict(version=VERSION,model=model.state_dict(),training=meta),out/'candidate.pt')
    (out/'training.json').write_text(json.dumps(meta,indent=2))

def evaluate(root,base):
    out=root/'pilot';rows=[]
    for name,path,mode in [('old',OLD,'normal'),('new',out/'candidate.pt','normal'),('black',out/'candidate.pt','black')]:
        pred=load_cylinder_fusion_policy(path,'cuda')[1]
        for p,r in cases(root,'test'):
            result,_=rollout(base,p,r,pred,mode=mode)
            rows.append(dict(group=p.name,id=r['id'],policy=name,**result))
            (out/'evaluation.partial.json').write_text(json.dumps(rows))
            print(rows[-1],flush=True)
    (out/'evaluation.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    root=Path(sys.argv[1]);torch.set_num_threads(1)
    if sys.argv[2]=='train':train(root)
    else:
        base=st.base=st.make_cylinder_sim()[0]
        {'collect':collect,'evaluate':evaluate}[sys.argv[2]](root,base)
