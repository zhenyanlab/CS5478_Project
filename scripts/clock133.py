"""Offline intervention at the second expert observation only. No scored rollout."""
import sys
from pathlib import Path
from features131 import torch,np,NativePolicy,read,digest,batch
import csv

@torch.inference_mode()
def main(root):
    folder=root/'sequence133';pt=folder/'catch.pt'
    assert digest(pt)==read(folder/'fit.json')['weights']
    torch.set_num_threads(1)
    net=NativePolicy().eval()
    net.load_state_dict(torch.jit.load(str(pt),map_location='cpu').state_dict(),strict=True)
    net.cuda()
    plan=read(root/'forecast115/plan.json');valid=set(plan['validation'])
    rows=[]
    for job in plan['batches']:
        k=job[0]
        if not any(k+i+109000000 in valid for i in range(25)):continue
        lo,hi,obs,ix,meta,y,u,_=batch(root,job)
        jj=np.flatnonzero(np.isin(meta[:,0],list(valid))&(meta[:,1]==1))
        assert np.all(meta[jj-1,1]==0) and np.all(meta[jj,0]==meta[jj-1,0])
        def image(x):return torch.from_numpy(x).cuda().permute(0,3,1,2).float()/255.
        a,b=net.frames(image(lo),image(hi))
        ix=torch.from_numpy(ix).cuda();obs=torch.from_numpy(obs).cuda()
        def jaw(view,state,t,part=None):
            j=ix[view];x=obs[ix[state]]
            if part is not None:
                x[:,:,part]=obs[ix[jj-1]][:,:,part]
            return net.decide(a[j],b[j],x,torch.full((len(jj),),t,device='cuda'))[1].cpu().numpy()
        scores=[jaw(jj,jj,1),jaw(jj,jj,0),jaw(jj-1,jj,1),jaw(jj,jj-1,1),jaw(jj-1,jj-1,0)]
        for part in (slice(0,27),slice(27,33),slice(33,34),slice(34,48),slice(48,54)):
            scores.append(jaw(jj,jj,1,part))
        for j,logit in zip(jj,zip(*scores)):rows.append([int(meta[j,0]),int(u[j,6]),*logit])
    assert len(rows)==len(valid) and {r[0] for r in rows}==valid
    with (folder/'timing20_groups.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('id expert normal tick_zero previous_images previous_robot at_release observed motion jaw joints hand'.split());w.writerows(rows)
    values=np.asarray(rows)
    for i in range(2,values.shape[1]):
        pred=values[:,i]>=0
        print(i,pred.sum(),'changed',np.sum(pred!=(values[:,2]>=0)),'matched',np.sum(pred==(values[:,1]>0)))
if __name__=='__main__':main(Path(sys.argv[1]))
