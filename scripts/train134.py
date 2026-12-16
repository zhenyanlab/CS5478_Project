"""V133 + conditional delayed closure supervision. Only the causal policy is exported."""
import sys,json,hashlib
from pathlib import Path
from train133 import Sequence,train,SOURCE,digest,read,torch
from train132 import Targets,np,F

def conditional_loss(logits,target):
    mask=target>=0
    loss=F.binary_cross_entropy_with_logits(logits,target.clamp_min(0),reduction='none')
    return (loss*mask).sum()/mask.sum().clamp_min(1)

def aligned(rows,meta):
    order=np.lexsort((rows[:,1],rows[:,0]))
    rows=rows[order]
    np.testing.assert_array_equal(rows[:,:3],meta[:,:3])
    assert len(np.unique(rows[:,:2],axis=0))==len(rows)
    y=rows[:,3:]
    assert np.isin(y,[-1,0,1]).all()
    np.testing.assert_array_equal(y>=0,meta[:,2,None]>[20,40,60])
    return y

class TimingTargets(Targets):
    outputs=30
    def __init__(self,base,labels,prior,meta):
        super().__init__(base.truth,base.valid,base.z,base.fit)
        self.labels=labels;self.prior=prior;self.meta=meta

    def initialize_probe(self,probe):
        super().initialize_probe(probe)
        with torch.no_grad():
            probe.weight[27:].zero_()
            probe.bias[27:].copy_(torch.logit(probe.bias.new_tensor(self.prior)))

    def __call__(self,b,pred,aux,align):
        return super().__call__(b,pred,aux[:,:27],align)+.5*conditional_loss(aux[:,27:],self.labels[b])

    def measure(self,b,pred,aux):
        out=super().measure(b,pred,aux[:,:27])
        target=self.labels[b];logits=aux[:,27:]
        out['lead_bce']=float(conditional_loss(logits,target))
        for j,ms in enumerate((20,40,60)):
            mask=target[:,j]>=0
            out[f'brier{ms}']=float((logits[mask,j].sigmoid()-target[mask,j]).square().mean())
        return out

    def record(self,dest,b,aux):
        keep=self.valid[b,0]
        np.savez(dest/'timing.npz',meta=self.meta[~self.fit],target=self.labels[b][keep].cpu().numpy(),
                 prob=aux[keep,27:].sigmoid().cpu().numpy(),prior=self.prior)

class Lead(Sequence):
    def __init__(self,root):
        super().__init__(root)
        self.metadata.update(run='lead134',aux_outputs=30,lead_ms=[20,40,60],lead_weight=.5)
        self.pilot_plan=root/'mt134/pilot-plan.json'

    def make_objective(self,plan,ns,fit,val,obs,rot,raw,u,tick,phase):
        base=super().make_objective(plan,ns,fit,val,obs,rot,raw,u,tick,phase)
        folder=self.root/'labels134'
        paths=([folder/side/f'{k}.npz' for k,side,_ in plan['batches']] if plan['pilot']
               else [folder/f'{side}.npz' for side in ('local','prepared')])
        sha=hashlib.sha256(Path(__file__).with_name('label134.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        rows=[]
        for path in paths:
            with np.load(path) as f:
                assert str(f['sha'])==sha
                rows.append(f['rows'])
                a=f['audit'];assert np.all(a[a[:,3]==1,4]==1)
        meta=base.meta
        y=aligned(np.vstack(rows),meta)
        positive=[(y[m]==1).sum(0).tolist() for m in (base.fit,~base.fit)]
        prior=(np.asarray(positive[0])/(y[base.fit]>=0).sum(0)).tolist()
        assert 0<min(prior)<=max(prior)<1
        labels=raw.new_full((len(raw),3),-1)
        labels[phase<0]=labels.new_tensor(y)
        assert torch.equal(labels>=0,base.valid[:,1:])
        self.metadata.update(lead_labels=list(map(digest,paths)),lead_source=sha,positive=positive,prior=prior)
        print('conditional positives',positive,'train priors',prior,flush=True)
        return TimingTargets(base,labels,prior,meta)

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    recipe=Lead(root);base=root/'branch128'
    assert digest(base/'catch.pt')==SOURCE
    if pilot:
        plan=read(root/'forecast115/smoke-plan.json')
        held=read(root/'forecast115/plan.json')['validation']
        ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
        plan['validation']=sorted(set(plan['validation'])|(ids&set(held)))
        recipe.pilot_plan.write_text(json.dumps(plan))
    train(root/'lead134',1 if pilot else 4,pilot,model_factory=recipe.model,initial_dir=base,experiment=recipe)
    assert digest(base/'catch.pt')==SOURCE
