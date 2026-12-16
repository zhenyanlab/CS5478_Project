"""V132 controlled ablation: only change the motion loss used for backpropagation."""
import sys,json
from pathlib import Path
from train132 import Recipe,train,SOURCE,digest,read,torch

def vector_cost(delta):
    # Pseudo-Huber on RMS of each three-vector, expressed in actuator range units.
    # Return a mean across translation and rotation, not across batch or time.
    group=delta.reshape(-1,2,3).square().mean(-1)
    return ((group+.2**2).sqrt()-.2).mean(-1)

def recent_error(delta,tick):
    # Batches contain complete trajectories in arbitrary order. Stop at each reset.
    total=delta
    for lag in (1,2):
        total=total+torch.where((tick>=lag)[:,None],delta.roll(lag,0),0.)
    return total/(tick+1).clamp_max(3).to(delta.dtype).sqrt()[:,None]

def motion_loss(pred,u,weight,tick,phase):
    delta=pred-u[:,:6]
    delta=torch.cat([delta[:,:3],delta[:,3:]/.55],dim=1)
    point=vector_cost(delta)
    near=(phase>=-3)&(phase<=1)
    tail=vector_cost(recent_error(delta,tick))
    def mean(v,w):return (v*w).sum()/w.sum().clamp_min(1e-8)
    return .65*mean(point,weight)+.35*mean(tail,weight*near)

class Sequence(Recipe):
    motion_loss=staticmethod(motion_loss)
    def __init__(self,root):
        super().__init__(root)
        self.metadata.update(run='sequence133',motion_loss=dict(kind='vector_pseudo_huber',beta=.2,
            axis_scale=[1.,.55],point=.65,window=.35,steps=3,phase=[-3,1],normalizer='sqrt_length'),
            selection='V132 action')
        self.pilot_plan=root/'mt133/pilot-plan.json'

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    recipe=Sequence(root);base=root/'branch128'
    assert digest(base/'catch.pt')==SOURCE
    if pilot:
        plan=read(root/'forecast115/smoke-plan.json')
        held=read(root/'forecast115/plan.json')['validation']
        ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
        plan['validation']=sorted(set(plan['validation'])|(ids&set(held)))
        recipe.pilot_plan.write_text(json.dumps(plan))
    train(root/'sequence133',1 if pilot else 4,pilot,model_factory=recipe.model,initial_dir=base,experiment=recipe)
    assert digest(base/'catch.pt')==SOURCE
