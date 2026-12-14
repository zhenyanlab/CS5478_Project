"""Direct closed-loop velocity regression and binary grip prediction."""
from feedback52 import *
from train_moving import rollout
import torch.nn.functional as F

def load_direct(path,device='cuda'):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['version']!='direct52':raise ValueError('wrong checkpoint')
    model=CylinderFusionPolicy();model.load_state_dict(saved['model']);model.to(device).eval()
    @torch.inference_mode()
    def predict(features):
        a=model(*[torch.as_tensor(features[k],device=device)[None] for k in ('images','proprio')])[0].cpu().numpy()
        a[3]=1 if a[3]>=0 else -1
        return np.clip(a,-1,1)
    return predict

def fit_direct(root,out):
    out.mkdir();torch.manual_seed(53)
    parts=[];keys=[]
    for folder in (*SOURCES,'fresh52/solutions/examples'):
        for p in sorted((root/folder).iterdir()):
            r=read(p/'solver.json')['expert']
            assert r['hold_ms']>=12000 and not r['ground'] and r['post_loss_opening']==10
            if folder.startswith('fresh52'):assert r['group'] not in read(root/'fresh52/plan.json')['test_groups']
            with np.load(p/'expert.npz') as f:
                parts.append(tuple(f[k] for k in ('images','proprio','y')))
            keys.append(folder+'/'+p.name)
    assert len(keys)==58+len(read(root/'fresh52/solutions/replay.summary.json'))
    train_arrays(root,out,parts,keys)

def train_arrays(root,out,parts,keys):
    x,h,y=[torch.as_tensor(np.concatenate(v),device='cuda') for v in zip(*parts)]
    model=load_cylinder_fusion_policy(root/'motion_train44/pilot/candidate.pt','cuda')[0]
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=.0001)
    curve=[]
    for epoch in range(55):
        losses=[]
        for idx in torch.randperm(len(y),device='cuda').split(32):
            opt.zero_grad();pred=model(x[idx],h[idx])
            loss=F.smooth_l1_loss(pred[:,:3],y[idx,:3],beta=.1)+.2*F.binary_cross_entropy_with_logits(pred[:,3],(y[idx,3]>0).float())
            if not torch.isfinite(loss):raise ValueError('nonfinite')
            loss.backward();opt.step();losses.append(loss.item())
        curve.append(float(np.mean(losses)))
        if epoch%10==0:print(epoch,curve[-1],flush=True)
    torch.save(dict(version='direct52',model=model.state_dict(),opening=10),out/'direct.pt')
    save(out/'training.json',dict(episodes=len(keys),windows=len(y),keys=keys,curve=curve))

def evaluate_direct(root,out):
    st.base=st.make_cylinder_sim()[0];pred=load_direct(out/'direct.pt');rows=[]
    for p,r in jobs(root/'fresh52'):
        result,_=rollout(st.base,p,r,pred,opening=10)
        rows.append(dict(group=p.name,id=r['id'],grams=round(1000*r['spec'].get('ball_mass_kg',.05)),**result))
        print(rows[-1],flush=True);save(out/'partial.json',rows)
    save(out/'evaluation.json',rows)
if __name__=='__main__':
    torch.set_num_threads(1);root=Path(sys.argv[1]);out=root/'direct52'
    if 'eval' not in sys.argv:fit_direct(root,out)
    evaluate_direct(root,out)
