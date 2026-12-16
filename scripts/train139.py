"""V139. Train toward the contact orientation and track the approach every step."""
from train138 import Joint,JointTargets,geometry,weighted,cost,torch,np,train,read,EPOCHS,restrict_inputs,Path,sys,json
import torch.nn.functional as F

def approach_labels(c,rot,tick,phase):
    # For each of the last five actions, use the first valid contact from the
    # SAME demonstration. Relative contact geometry rotates with the wrist.
    mask=(phase<0)&(phase>=-5)
    i=torch.arange(len(c),device=c.device)
    last=torch.where(mask,i-phase-1,i)
    assert torch.all((last[mask]-i[mask])==(tick[last[mask]]-tick[mask]))
    assert (phase[last[mask]]==-1).all() and (c[last[mask],0]>0).all()
    rel=rot.transpose(1,2)@rot[last]
    direction=(rel@c[last,7:10,None]).squeeze(-1)
    axis=(rel@c[last,4:7,None]).squeeze(-1)
    radius=(rel@geometry(c[last])[0][:,:,None]).squeeze(-1)
    dt=(c[last,0]+.020*(last-i))*mask
    # The first three time bands also have direct, independently stored labels.
    ref=c[:,0]>0
    for x,y in [(direction,c[:,7:10]),(axis,c[:,4:7]),(radius,geometry(c)[0]),(dt,c[:,0])]:
        torch.testing.assert_close(x[ref],y[ref],atol=2e-6,rtol=0)
    return dt,axis,direction,radius

def future_sum(inc,phase):
    # The final substep is already fractionally weighted. A trajectory never
    # contributes changes to another episode, even when batches are shuffled.
    total=inc
    for k in range(1,5):
        total=total+inc.roll(-k,0)*(phase < -k)[:,None]
    return total

def tracking(delta,mat,rot,phase,labels):
    dt,axis,jaw,r=labels
    active=dt>0
    inc=(delta@mat).reshape(-1,2,3)
    world=inc@rot.transpose(1,2)
    world=world.flatten(1)*(dt/.020).clamp(0.,1.)[:,None]
    dp,dr=(future_sum(world,phase).view(-1,2,3)@rot).unbind(1)
    # Linearized position and rotation response, calibrated on training only.
    err=dp-(dp*axis).sum(1,keepdim=True)*axis
    moved=F.normalize(jaw+torch.linalg.cross(dr,jaw),dim=1)
    side=(r-err).norm(dim=1)
    tilt=(moved*axis).sum(1).abs()
    # Measure increase over each successful contact, not a universal target.
    radial=(side-r.norm(dim=1)).relu()/.006
    skew=(tilt-(jaw*axis).sum(1).abs()).relu()/.08
    # Supervise wrist direction even when the cylinder is nearly vertical.
    early=(dt>.040)
    direction=cost((moved-jaw)/.025,early)
    # Stop error cancellation between successive steps by matching each
    # intermediate TCP increment while the jaws are closing.
    step_pos=cost(inc[:,0]/.003,active&(dt<=.040))
    coupled=cost(torch.stack([radial,skew],1).norm(dim=1,keepdim=True),active)
    return direction,step_pos,coupled

class TrackTargets(JointTargets):
    outputs=43
    def __init__(self,base,tick,phase):
        super().__init__(base,base.c,base.rot,base.u,base.mat)
        self.phase=phase
        self.track_labels=approach_labels(self.c,self.rot,tick,phase)

    def extra(self,b,pred,aux):
        lab=tuple(x[b] for x in self.track_labels)
        # Predict contact jaw x/z relative to the current tool's y direction.
        # These two training-only values are not inputs to any action.
        orientation=cost(aux[:,41:]-lab[2][:,[0,2]]/.06,lab[0]>0)
        turn,pos,joint=tracking(pred-self.u[b,:6],self.mat,self.rot[b],self.phase[b],lab)
        return orientation,turn,pos,joint

    def __call__(self,b,pred,aux,align):
        old=super().__call__(b,pred,aux[:,:41],align)
        orientation,turn,pos,joint=self.extra(b,pred,aux)
        return old+.25*orientation+.45*turn+.25*pos+.35*joint

    def measure(self,b,pred,aux):
        out=super().measure(b,pred,aux[:,:41])
        out.update({k:float(v) for k,v in zip(('direction_target','early_turn','track_position','track_joint'),
                                                self.extra(b,pred,aux),strict=True)})
        return out

class Track(Joint):
    def __init__(self,root):
        super().__init__(root)
        self.metadata.update(run='track139',aux_outputs=43,tracking_steps=5,
            tracking_weights=[.25,.45,.25,.35])
        self.pilot_plan=root/'mt139/pilot-plan.json'

    def make_objective(self,plan,ns,fit,val,obs,rot,raw,u,tick,phase):
        base=super().make_objective(plan,ns,fit,val,obs,rot,raw,u,tick,phase)
        result=TrackTargets(base,tick,phase)
        dt=result.track_labels[0]
        self.metadata.update(tracking_counts=[int(x.sum()) for x in [dt>0,dt>.04,(dt>0)&(dt<=.04)]])
        print('verified tracking labels',self.metadata['tracking_counts'],flush=True)
        return result

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    out=root/'track139'
    restrict_inputs(out/'pilot' if pilot else out)
    recipe=Track(root)
    if pilot:
        plan=read(root/'forecast115/smoke-plan.json')
        held=read(root/'forecast115/plan.json')['validation']
        ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
        plan['validation']=sorted(set(plan['validation'])|(ids&set(held)))
        recipe.pilot_plan.write_text(json.dumps(plan))
    train(out,1 if pilot else EPOCHS,pilot,model_factory=recipe.model,experiment=recipe)
