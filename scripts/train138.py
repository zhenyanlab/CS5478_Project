"""V138. Joint pre-contact supervision, removed entirely at export."""
from pathlib import Path
import sys, hashlib, json
from train137 import Fresh, FreshTargets, EPOCHS, train, restrict_inputs, read, torch, np, F
from train124 import labels, calibrate

def geometry(c):
    # Actual first grip, expressed in the decision's gripper frame.
    axis=c[:,4:7]
    jaw=c[:,7:10]
    radial=c[:,1:4]-axis*(axis*c[:,1:4]).sum(1,keepdim=True)
    angle=(axis*jaw).sum(1,keepdim=True)
    return radial,c[:,10:13],angle

def accumulate(delta,mat,rot,c):
    # Every minibatch consists of complete trajectories. Sum in world coordinates
    # only up to the contact substep, then return to each decision's local frame.
    inc=(delta@mat).reshape(-1,2,3)
    world=inc@rot.transpose(1,2)
    dt=c[:,:1]
    total=0.
    for k in range(3):
        scale=((dt-.020*k)/.020).clamp(0,1)
        total=total+world.roll(-k,0)*scale[:,:,None]
    return (total@rot).unbind(1)

def projected(delta,mat,rot,c):
    dp,dr=accumulate(delta,mat,rot,c)
    axis=c[:,4:7];jaw=c[:,7:10]
    r,v,s=geometry(c)
    d=dp-axis*(axis*dp).sum(1,keepdim=True)
    moved=F.normalize(jaw+torch.linalg.cross(dr,jaw),dim=1)
    return r-d,v-dp/c[:,:1].clamp_min(.002),(axis*moved).sum(1,keepdim=True)

def weighted(x,mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)

def cost(x,mask):
    v=F.smooth_l1_loss(x,torch.zeros_like(x),beta=.5,reduction='none')
    return weighted(v.mean(1),mask)

def normalized(c):
    r,v,s=geometry(c)
    return torch.cat([c[:,:1]/.04,r/.01,v/.5,s.abs()/.25],1)

def action_term(delta,mat,rot,c):
    # Match the successful trajectory. Penalize excess drift, without assuming
    # every nonzero expert velocity or nonzero axis offset is an error.
    mask=c[:,0]>0
    r,v,s=projected(delta,mat,rot,c)
    a,b,d=geometry(c)
    excess=(r.norm(dim=1)-a.norm(dim=1)).relu()[:,None]
    return (cost((r-a)/.008,mask)+.5*cost(excess/.008,mask)
            +.35*cost((v-b)/.3,mask)+.25*cost((s-d)/.15,mask))

class JointTargets(FreshTargets):
    outputs=41
    def __init__(self,obj,c,rot,u,mat):
        super().__init__(obj,obj.window,obj.open_weight)
        self.c=c; self.rot=rot; self.u=u; self.mat=mat
        self.target=normalized(c)

    def initialize_probe(self,probe):
        assert self.z is None and probe.out_features==self.outputs

    def __call__(self,b,pred,aux,align):
        old=super().__call__(b,pred,aux[:,:33],align)
        c=self.c[b]
        aux_loss=cost(aux[:,33:]-self.target[b],c[:,0]>0)
        policy=action_term(pred-self.u[b,:6],self.mat,self.rot[b],c)
        return old+.5*aux_loss+.4*policy

    def decision_loss(self,b,jaw):
        # Supervise the complete final sequence of open/close commands, including
        # corrections. Do not hard-code a delay or override the deployed action.
        mask=self.c[b,0]>0
        return super().decision_loss(b,jaw)+.15*weighted(F.softplus(-self.u[b,6]*jaw),mask)

    def measure(self,b,pred,aux):
        out=super().measure(b,pred,aux[:,:33])
        c=self.c[b]; mask=c[:,0]>0
        err=aux[mask,33:]-self.target[b][mask]
        r,v,s=projected(pred-self.u[b,:6],self.mat,self.rot[b],c)
        out.update(time_mae_ms=float(err[:,0].abs().mean()*40),
            radial_mae_mm=float(err[:,1:4].norm(dim=1).mean()*10),
            speed_mae_mps=float(err[:,4:7].norm(dim=1).mean()*.5),
            skew_mae=float(err[:,7].abs().mean()*.25),
            proxy_mm=float(r[mask].norm(dim=1).mean()*1000),
            proxy_mps=float(v[mask].norm(dim=1).mean()),
            proxy_deg=float(s[mask].abs().clamp_max(1).asin().mean()*57.29578))
        return out

    def record(self,dest,b,aux):
        super().record(dest,b,aux[:,:33])

class Joint(Fresh):
    def __init__(self,root):
        super().__init__(root)
        self.metadata.update(run='joint138',aux_outputs=41,contact_steps=3,
            contact_loss=dict(aux=.5,action=.4,jaw=.15))
        self.pilot_plan=root/'mt138/pilot-plan.json'

    def make_objective(self,plan,ns,fit,val,obs,rot,raw,u,tick,phase):
        base=super().make_objective(plan,ns,fit,val,obs,rot,raw,u,tick,phase)
        actual=labels(self.root,plan,ns)
        p=phase.cpu().numpy()
        np.testing.assert_array_equal(actual[:,0]>0,(p>=-3)&(p<0))
        ms=actual[p<0,0]*1000
        np.testing.assert_allclose(ms[ms>0],base.meta[ms>0,2],atol=.0001)
        assert np.isfinite(actual).all()
        mat,stats=calibrate(obs,rot,u.cpu().numpy(),p,fit,val,ns)
        self.metadata.update(contact_count=int((actual[:,0]>0).sum()),calibration=stats,
            contact_sha=hashlib.sha256(actual.tobytes()).hexdigest(),response=mat.tolist())
        return JointTargets(base,raw.new_tensor(actual),raw.new_tensor(rot),u,raw.new_tensor(mat))

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    out=root/'joint138'
    restrict_inputs(out/'pilot' if pilot else out)
    recipe=Joint(root)
    if pilot:
        plan=read(root/'forecast115/smoke-plan.json')
        held=read(root/'forecast115/plan.json')['validation']
        ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
        plan['validation']=sorted(set(plan['validation'])|(ids&set(held)))
        recipe.pilot_plan.write_text(json.dumps(plan))
    train(out,1 if pilot else EPOCHS,pilot,model_factory=recipe.model,experiment=recipe)
