"""Re-select a demonstrated action at each 20 ms recovery tick using fresh RGB and state."""
from train_moving import (Path,np,torch,json,sys,st,rebuild,fork,hold_action,rescue,longest,
                          CylinderFusionHistory,SPHERE_CAMERA,load_cylinder_fusion_policy)
from post_loss import recovery_opening
from models.cylinder_fusion_policy import CylinderFusionPolicy
import time

SOURCES=('brake48/10/examples','wide49/solutions/examples','heavy51/search/examples')
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2))

def fit(root,out):
    out.mkdir();torch.manual_seed(52)
    bank=[];images=[];state=[];labels=[]
    for source in SOURCES:
        for p in sorted((root/source).iterdir()):
            r=read(p/'solver.json')['expert']
            assert r['hold_ms']>=12000 and not r['ground'] and r['post_loss_opening']==10
            with np.load(p/'expert.npz') as z:
                y=z['y'];assert len(y)==r['examples'] and np.isfinite(y).all()
                images.append(z['images']);state.append(z['proprio']);labels.extend([len(bank)]*len(y))
                bank.append(dict(key=source+'/'+p.name,y=torch.tensor(y)))
    assert (len(bank),len(labels))==(58,834)
    x,h=[torch.as_tensor(np.concatenate(v),device='cuda') for v in (images,state)]
    y=torch.tensor(labels,device='cuda')
    model=load_cylinder_fusion_policy(root/'motion_train44/pilot/candidate.pt','cuda')[0]
    model.out[-1]=torch.nn.Linear(64,len(bank)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00012)
    curve=[]
    for epoch in range(45):
        model.train();losses=[]
        for idx in torch.randperm(len(y),device='cuda').split(32):
            opt.zero_grad();logits=model(x[idx],h[idx])
            loss=torch.nn.functional.cross_entropy(logits,y[idx])
            if not torch.isfinite(loss):raise ValueError('nonfinite loss')
            loss.backward();opt.step();losses.append(float(loss.item()))
        curve.append(float(np.mean(losses)))
        if epoch%5==0:print(epoch,curve[-1],flush=True)
    meta=dict(seed=52,epochs=len(curve),windows=len(labels),episodes=len(bank),curve=curve,keys=[b['key'] for b in bank])
    torch.save(dict(model=model.state_dict(),bank=bank,opening=10,version='feedback52'),out/'feedback.pt')
    save(out/'training.json',meta)

def load(path,device='cuda'):
    f=torch.load(path,map_location='cpu',weights_only=True)
    model=CylinderFusionPolicy();model.out[-1]=torch.nn.Linear(64,len(f['bank']))
    model.load_state_dict(f['model'])
    return model.to(device).eval(),f['bank']

def select(model,features):
    device=next(model.parameters()).device
    with torch.inference_mode():
        return int(model(*[torch.as_tensor(features[k],device=device)[None] for k in ('images','proprio')]).argmax())

def action(bank,idx,j):
    a=hold_action(1);y=bank[idx]['y']
    if j<len(y):a[[0,1,2,6]]=y[j].numpy()
    return a

def run(p,r,model,bank,mode):
    initial,warm=rebuild(p);s=fork(initial)
    with np.load(p/f"{r['id']}.npz") as f:
        pre,q,c=f['pre'],f['q'],f['contacts']
    assert c[:,2].any() and not c[-10:,:2].any() and np.allclose(pre[:,6],1)
    sensor=CylinderFusionHistory('black' if mode=='black' else 'normal',camera=SPHERE_CAMERA)
    prev=hold_action(1);choices=[];latency=[]
    try:
        for seq in (warm,pre):
            if seq is pre:st.launch_ball(s,**r['spec'])
            for a in seq:
                sensor.capture(s,prev);st.step_legal(s,a);prev=a
        np.testing.assert_allclose(q,s.data.qpos,rtol=0,atol=1e-8)
        def policy(b,j):
            nonlocal prev
            if mode in ('feedback','black') or not choices:
                started=time.perf_counter();sensor.capture(b,prev)
                idx=select(model,sensor.features(record=False))
                latency.append(1000*(time.perf_counter()-started))
            else:idx=choices[0]
            choices.append(idx);prev=action(bank,idx,j)
            return prev.copy()
        with recovery_opening(10):ok,actions,m=rescue(s,policy)
        return dict(group=p.name,id=r['id'],mode=mode,grams=round(1000*r['spec'].get('ball_mass_kg',.05)),
                    caught=ok,ground=m.ground,peak_ms=2*int(longest(np.array(m.rows)[:,3])),
                    choices=choices,latency_ms=latency),actions,m
    finally:sensor.close()

def jobs(root):
    cfg=read(root/'plan.json');assert cfg['seed']==52000
    for i in cfg['test_groups']:
        p=root/'test'/str(i)
        assert read(p/'motion.json')['valid']
        rows=read(p/'cases.json');assert len(rows)==cfg['n']
        for heavy in (False,True):
            # First eligible trials in generation order, never ranked by reachability or outcome.
            for r in [r for r in rows if r['status']=='eligible' and ('ball_mass_kg' in r['spec'])==heavy][:4]:
                yield p,r

def evaluate(root,out):
    st.base=st.make_cylinder_sim()[0]
    new=load(out/'feedback.pt');old=load(root/'selector49/selector.pt')
    rows=[]
    for p,r in jobs(root/'fresh52'):
        for mode in ('old','fixed','feedback','black'):
            model,bank=old if mode=='old' else new
            row,actions,m=run(p,r,model,bank,mode)
            if mode=='feedback':
                np.savez_compressed(out/f"{p.name}_{r['id']}.npz",actions=actions,post=m.rows,opening=10)
            rows.append(row);save(out/'partial.json',rows)
        print(p.name,r['id'],[v['caught'] for v in rows[-4:]],flush=True)
    save(out/'evaluation.json',rows)

if __name__=='__main__':
    torch.set_num_threads(1)
    root=Path(sys.argv[1]);out=root/'feedback52'
    {'fit':lambda:fit(root,out),'eval':lambda:evaluate(root,out)}[sys.argv[2]]()
