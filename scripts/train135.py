"""Directly supervise the jaw logit using mutually exclusive steady-grasp outcomes."""
import sys,json,hashlib
from pathlib import Path
from train134 import Lead,TimingTargets,conditional_loss,train,SOURCE,digest,read,torch,np
from train132 import Targets

def choices(meta,previous,delay):
    # Last open command followed by an uninterrupted close is the same trajectory
    # as the 20ms delay branch beginning at that open. Never cross an episode.
    tick=meta[:,1]
    assert np.isin(previous,[-1,1]).all() and (previous[tick==0]==1).all()
    assert tick[0]==0 and np.array_equal(np.diff(meta[:,0])!=0,tick[1:]==0)
    assert np.all((tick[1:]==0)|(np.diff(tick)==1))
    anchor=np.maximum.accumulate(np.where((tick==0)|(previous==-1),np.arange(len(tick)),0))
    available=previous[anchor]==-1
    index=anchor[available]-1
    assert (index>=0).all() and np.array_equal(meta[index,0],meta[available,0])
    now=np.full(len(tick),-1,dtype=np.int8)
    now[available]=delay[index,0]
    assert np.isin(now[available],[0,1]).all()
    later=delay.max(1)
    # With no prior opening there is no measured close branch. At the last tick
    # there is no measured delay. Unknowns are omitted, never counted as failures.
    options=np.stack([now,np.where(previous<0,later,-1),np.where(previous>0,later,-1)],1).astype(np.int8)
    return options

def preference(options):
    close=options[:,0];open_=options[:,1:].amax(1)
    return torch.where((close>=0)&(open_>=0)&(close!=open_),close,-1.)

def decision(logits,target):
    return .65*conditional_loss(logits,target)

class ChoiceTargets(TimingTargets):
    outputs=33
    def __init__(self,base,options,priors):
        super().__init__(base,base.labels,base.prior,base.meta)
        self.options=options;self.priors=priors;self.pref=preference(options)

    def initialize_probe(self,probe):
        Targets.initialize_probe(self,probe)
        with torch.no_grad():
            probe.weight[27:].zero_()
            probe.bias[27:].copy_(torch.logit(probe.bias.new_tensor(self.prior+self.priors)))

    def decision_loss(self,b,jaw):
        return decision(jaw,self.pref[b])

    def __call__(self,b,pred,aux,align):
        return super().__call__(b,pred,aux[:,:30],align)+.25*conditional_loss(aux[:,30:],self.options[b])

    def measure(self,b,pred,aux):
        out=super().measure(b,pred,aux[:,:30])
        out['choice_bce']=float(conditional_loss(aux[:,30:],self.options[b]))
        return out

    def record(self,dest,b,aux):
        keep=self.valid[b,0]
        np.savez(dest/'timing.npz',meta=self.meta[~self.fit],target=self.labels[b][keep].cpu().numpy(),
            prob=aux[keep,27:30].sigmoid().cpu().numpy(),prior=self.prior,options=self.options[b][keep].cpu().numpy(),
            estimates=aux[keep,30:].sigmoid().cpu().numpy(),priors=self.priors)

class Choice(Lead):
    def __init__(self,root):
        super().__init__(root)
        self.metadata.update(run='choice135',aux_outputs=33,decision_weight=.65,choice_weight=.25)
        self.pilot_plan=root/'mt135/pilot-plan.json'

    def make_objective(self,plan,ns,fit,val,obs,rot,raw,u,tick,phase):
        base=super().make_objective(plan,ns,fit,val,obs,rot,raw,u,tick,phase)
        chase=phase<0
        prev=obs[chase.cpu().numpy(),33]
        assert torch.equal(u[:,6].roll(1)[chase&(tick>0)],u.new_tensor(obs[:,33])[chase&(tick>0)])
        values=choices(base.meta,prev,base.labels[chase].cpu().numpy())
        options=raw.new_full((len(raw),3),-1)
        options[chase]=options.new_tensor(values)
        counts=[(values[m]>=0).sum(0).tolist() for m in (base.fit,~base.fit)]
        priors=((values[base.fit]==1).sum(0)/counts[0]).tolist()
        assert 0<min(priors)<=max(priors)<1
        pref=preference(options)[chase].cpu().numpy()
        decisive=[[int((pref[m]==k).sum()) for k in (0,1)] for m in (base.fit,~base.fit)]
        self.metadata.update(choice_counts=counts,decisive=decisive,choice_priors=priors,
                             choice_digest=hashlib.sha256(values.tobytes()).hexdigest())
        print('options',counts,'open/close decisive',decisive,flush=True)
        return ChoiceTargets(base,options,priors)

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    recipe=Choice(root);base=root/'branch128'
    assert digest(base/'catch.pt')==SOURCE
    if pilot:
        plan=read(root/'forecast115/smoke-plan.json')
        held=read(root/'forecast115/plan.json')['validation']
        ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
        plan['validation']=sorted(set(plan['validation'])|(ids&set(held)))
        recipe.pilot_plan.write_text(json.dumps(plan))
    train(root/'choice135',1 if pilot else 4,pilot,model_factory=recipe.model,initial_dir=base,experiment=recipe)
    assert digest(base/'catch.pt')==SOURCE
