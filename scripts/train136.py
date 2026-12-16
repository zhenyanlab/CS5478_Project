"""Balance the extra jaw preference loss and emphasize pre-close relative velocity."""
import sys,json
from pathlib import Path
from train135 import Choice,ChoiceTargets,train,SOURCE,digest,read,torch,np
from train132 import F

def balanced_decision(logits,target,open_weight):
    # Keep the V135 denominator so the positive term is exactly unchanged.
    weight=torch.where(target==1,.65,open_weight)
    term=F.binary_cross_entropy_with_logits(logits,target.clamp_min(0),reduction='none')
    valid=target>=0
    return (valid*weight*term).sum()/valid.sum().clamp_min(1)

def close_window(u,tick,phase):
    # Include the command transition itself and one preceding decision only.
    edge=(phase<0)&(tick>0)&(u[:,6]>0)&(u[:,6].roll(1)<0)
    return edge|((phase<0)&edge.roll(-1)&(tick.roll(-1)==tick+1))

def velocity_loss(pred,target,mask):
    err=F.smooth_l1_loss(pred,target,beta=.5,reduction='none').mean(1)
    return (mask*err).sum()/mask.sum().clamp_min(1)

class BalancedTargets(ChoiceTargets):
    def __init__(self,base,window,open_weight):
        super().__init__(base,base.options,base.priors)
        self.window=window
        self.open_weight=open_weight

    def decision_loss(self,b,jaw):
        return balanced_decision(jaw,self.pref[b],self.open_weight)

    def __call__(self,b,pred,aux,align):
        value=super().__call__(b,pred,aux,align)
        return value+.35*velocity_loss(aux[:,6:9],self.truth[b,6:9],self.window[b])

    def measure(self,b,pred,aux):
        out=super().measure(b,pred,aux)
        dv=(aux[:,6:9]-self.truth[b,6:9])*.5
        out['near_speed_mps']=float(dv[self.window[b]].norm(dim=-1).mean())
        return out

class Balanced(Choice):
    def __init__(self,root):
        super().__init__(root)
        self.metadata.update(run='balance136',velocity_extra=.35,velocity_ms=[-20,0])
        self.pilot_plan=root/'mt136/pilot-plan.json'

    def make_objective(self,plan,ns,fit,val,obs,rot,raw,u,tick,phase):
        base=super().make_objective(plan,ns,fit,val,obs,rot,raw,u,tick,phase)
        n_open,n_close=self.metadata['decisive'][0]
        assert 0<n_close<n_open
        weight=.65*n_close/n_open
        mask=close_window(u,tick,phase)
        assert not mask[phase>=0].any()
        counts=[int(mask[phase<0].cpu().numpy()[m].sum()) for m in (base.fit,~base.fit)]
        self.metadata.update(open_weight=weight,velocity_counts=counts)
        print('jaw weights open/close',weight,.65,'velocity windows',counts,flush=True)
        return BalancedTargets(base,mask,weight)

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    recipe=Balanced(root);base=root/'branch128'
    assert digest(base/'catch.pt')==SOURCE
    if pilot:
        plan=read(root/'forecast115/smoke-plan.json')
        held=read(root/'forecast115/plan.json')['validation']
        ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
        plan['validation']=sorted(set(plan['validation'])|(ids&set(held)))
        recipe.pilot_plan.write_text(json.dumps(plan))
    train(root/'balance136',1 if pilot else 4,pilot,model_factory=recipe.model,initial_dir=base,experiment=recipe)
    assert digest(base/'catch.pt')==SOURCE
