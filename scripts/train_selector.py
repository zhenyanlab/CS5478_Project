"""Pilot: select a recorded action sequence once, using only the trigger observation."""
from train_moving import *
from post_loss import recovery_opening
from moving_dataset import carry

def load_bank(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    from models.cylinder_fusion_policy import CylinderFusionPolicy
    model=CylinderFusionPolicy()
    model.out[-1]=torch.nn.Linear(64,len(saved['bank']))
    model.load_state_dict(saved['model'])
    return model.cuda().eval(),saved['bank']

def fit(root,out):
    torch.manual_seed(49)
    bank=[];images=[];state=[]
    for p in sorted((root/'brake48/10/examples').iterdir()):
        r=json.loads((p/'solver.json').read_text())['expert']
        assert r['group']%4 and r['hold_ms']>=12000 and not r['ground']
        with np.load(p/'expert.npz') as f:
            assert f['post_loss_opening']==10
            images.append(f['images'][0]);state.append(f['proprio'][0])
            bank.append(dict(key=p.name,y=torch.tensor(f['y'])))
    model=load_cylinder_fusion_policy(root/'motion_train44/pilot/candidate.pt','cuda')[0]
    model.out[-1]=torch.nn.Linear(64,len(bank)).cuda()
    x,h=[torch.as_tensor(np.stack(a),device='cuda') for a in (images,state)]
    opt=torch.optim.AdamW(model.parameters(),lr=.00015)
    model.train();y=torch.arange(len(bank),device='cuda')
    for _ in range(180):
        opt.zero_grad();loss=torch.nn.functional.cross_entropy(model(x,h),y)
        loss.backward();opt.step()
    model.eval()
    print('training classification',int((model(x,h).argmax(1)==y).sum()),len(bank))
    torch.save(dict(model=model.state_dict(),bank=bank,opening=10),out/'selector.pt')

def evaluate(p,r,model,bank):
    initial,warm=rebuild(p);s=fork(initial)
    with np.load(p/f"{r['id']}.npz") as f:pre=f['pre'];q=f['q']
    sensor=CylinderFusionHistory(camera=SPHERE_CAMERA);prev=hold_action(1)
    try:
        for seq in (warm,pre):
            if seq is pre:st.launch_ball(s,**r['spec'])
            for a in seq:
                sensor.capture(s,prev);st.step_legal(s,a);prev=a
        np.testing.assert_allclose(q,s.data.qpos,rtol=0,atol=1e-8)
        sensor.capture(s,prev);f=sensor.features(record=False)
    finally:sensor.close()
    with torch.no_grad():
        idx=int(model(*[torch.as_tensor(f[k],device='cuda')[None] for k in ('images','proprio')]).argmax())
    y=bank[idx]['y'].numpy()
    def act(b,j):
        a=hold_action(1)
        if j<len(y):a[[0,1,2,6]]=y[j]
        return a
    with recovery_opening(10):ok,_,m=rescue(s,act)
    return dict(group=p.name,id=r['id'],selected=bank[idx]['key'],caught=ok,ground=m.ground,peak_ms=2*int(longest(np.array(m.rows)[:,3])))

if __name__=='__main__':
    root=Path(sys.argv[1]);out=root/'selector49';out.mkdir()
    torch.set_num_threads(1);st.base=st.make_cylinder_sim()[0]
    fit(root,out);model,bank=load_bank(out/'selector.pt')
    jobs=[]
    for item in bank:
        g,k=item['key'].split('_');p=root/'more47/train'/g
        jobs.append(('train',p,json.loads((p/'cases.json').read_text())[int(k)]))
    jobs.extend(('held_out',p,r) for p,r in cases(root/'motion_train44','test'))
    for p in sorted((root/'wide49/train').iterdir()):
        ready=sorted((r for r in json.loads((p/'cases.json').read_text()) if r['status']=='eligible'),key=lambda r:r['rank'])
        jobs.extend(('wide',p,r) for r in ready[:3])
    rows=[]
    for split,p,r in jobs:
        row=dict(split=split,**evaluate(p,r,model,bank));rows.append(row)
        print(row,flush=True);(out/'partial.json').write_text(json.dumps(rows))
    (out/'evaluation.json').write_text(json.dumps(rows,indent=2))
