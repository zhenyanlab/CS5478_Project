"""Fixed observation action audit. Only training windows, never count them as test draws."""
from pathlib import Path
import json,sys
import numpy as np
from train123 import NativePolicy,torch
from verify119 import sha

root=Path('results/heavy61_delivery')
def model(d):
    n=NativePolicy().eval()
    with (d/'catch.pt').open('rb') as f:
        n.load_state_dict(torch.jit.load(f,map_location='cpu').state_dict())
    return n

def compare(focus=False,step=False):
    torch.set_num_threads(6)
    out=Path('output/rl129' if focus else 'output/rl128')
    names=['branch128','focus129'] if focus else ['native16','reinforce127','branch128']
    if step:out,names=Path('output/rl130'),['branch128','step130']
    nets=[model(root/d) for d in names]
    data=root/'forecast115'
    plan=json.loads((data/'plan.json').read_bytes())
    valid=set(plan['validation'])
    keys=[k for k,d,h in plan['batches'] if d=='local']
    selected=np.random.default_rng(127).choice(keys,32,replace=False)
    paths=set()
    by_name={n:[] for n in names}
    offset=[];actions=[]
    with torch.no_grad():
        for key in selected:
            with np.load(root/'native123'/f'{key}.npz') as z,np.load(data/'prepared'/f'{key}.npz') as a:
                assert np.array_equal(z['ids'],a['audit'][:,0].astype(int))
                lo,hi=[torch.from_numpy(z[k].cumsum(0,dtype=np.uint8)).permute(0,3,1,2).float()/255. for k in ('low','tile')]
                x=torch.from_numpy(a['obs']);u=a['u'];audit=a['audit']
                ix=[];ticks=[];j=f=0
                for row in audit:
                    n=int(row[1])
                    if int(row[0]) not in valid:
                        paths.add(int(row[0]))
                        for step in range(n):
                            ix.append(np.arange(8)+f+step);ticks.append(step)
                            offset.append((step,step-n));actions.append(u[j+step,6])
                    f+=n+17;j+=n+10
                ix=torch.tensor(np.asarray(ix));ticks=torch.tensor(ticks)
                for name,net in zip(names,nets):
                    m,z=net.frames(lo,hi)
                    y,jaw,_=net.decide(m[ix],z[ix],x[ix],ticks)
                    by_name[name].append(np.column_stack([y.numpy(),jaw.numpy()>=0]))
    idx=np.array(offset)
    assert len(paths)==750 and len(idx)==4261
    base=np.concatenate(by_name[names[0]])
    result=dict(trajectories=len(paths),keys=selected.tolist(),source=sha(root/names[0]/'catch.pt'))
    for name in names:
        p=np.concatenate(by_name[name]);d=abs(p-base)
        result[name]=dict(sha=sha(root/name/'catch.pt'))
        for k,mask in [('all',idx[:,0]>=0),('first',idx[:,0]==0),('final3',idx[:,1]>=-3)]:
            result[name][k]=dict(count=int(mask.sum()),switched=int(d[mask,6].sum()),
                motion=float(d[mask,:3].mean()),rotation=float(d[mask,3:6].mean()),
                agreement=int(((p[mask,6]>0)==(np.array(actions)[mask]>0)).sum()))
        print(name,result[name]['all'],flush=True)
    (out/'action-diff.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':compare('--focus' in sys.argv,'--step' in sys.argv)
