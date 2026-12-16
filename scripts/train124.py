"""Offline losses for the native single policy. Targets and local response never enter inference."""
from pathlib import Path
import sys,hashlib
from train123 import NativeExperiment,np,torch,train,F,FROZEN,digest
from train118 import H

RUNS={'pos124':(1.,0.,0.),'speed125':(1.,.5,0.),'angle126':(1.,.5,.5)}

def labels(root,plan,ns):
    lookup={}
    for side in ['local','remote']:
        with np.load(root/'contact124'/f'{side}.npz') as f:
            rows=f['rows']
            assert hashlib.sha256(rows.tobytes()).hexdigest()==str(f['digest'])
        for row in rows:
            key=(int(row[0]),int(row[1]))
            assert key not in lookup
            lookup[key]=row[2:]
    ids=[109000000+k+i for k,_,_ in plan['batches'] for i in range(25)]
    assert len(set(ids))==len(ns)==len(ids)
    result=np.zeros((sum(ns+H),13),np.float32)
    at=0
    for k,n in zip(ids,ns):
        for t in range(max(0,n-3),n):
            result[at+t]=lookup[(k,t)]
            assert 0<20*(n-t)-result[at+t,0]*1000+.0001<20
        at+=n+H
    return result

def calibrate(obs,rot,cmd,phase,fit,val,ns):
    # Estimate a single-command response on the training partition. Control for
    # existing velocities, joint motion and previous commands. Use the measured
    # expert trajectory as the origin, not a free-running dynamics predictor.
    ids=np.repeat(np.arange(len(ns)),ns+H)
    j=np.flatnonzero(phase<0)
    def local(v):return np.einsum('nji,nj->ni',rot[j],v)
    dp=local(obs[j+1,48:51]-obs[j,48:51])
    rot_delta=rot[j].transpose(0,2,1)@rot[j+1]
    skew=(rot_delta-rot_delta.transpose(0,2,1))*.5
    dr=skew[:,[2,0,1],[1,2,0]]
    targets=np.c_[dp,dr]
    features=np.c_[np.ones(len(j)),local(obs[j,51:54]),obs[j,41:48],obs[j,27:33],cmd[j,:6]]
    tr=np.isin(ids[j],fit);va=np.isin(ids[j],val)
    assert (tr^va).all()
    def solve(x):
        z=x[tr]
        return np.linalg.solve(z.T@z+.01*np.eye(z.shape[1]),z.T@targets[tr])
    coef=solve(features)
    def rms(x):return [float(np.sqrt((x[:,i:i+3]**2).sum(1).mean())) for i in (0,3)]
    base=features[:,:-6]
    report=dict(samples=int(tr.sum()),validation=int(va.sum()),
                rmse=rms(features[va]@coef-targets[va]),
                no_command=rms(base[va]@solve(base)-targets[va]))
    assert np.isfinite(coef).all() and all(a<b for a,b in zip(report['rmse'],report['no_command']))
    print('response calibration (m, rad)',report,flush=True)
    return coef[-6:].astype(np.float32),report

def residuals(delta,contact,matrix):
    # First-order single-action change to hand position and closing direction.
    # Limit influence for a partial 20ms command; no extrapolation beyond one step.
    dt=contact[:,:1].clamp_min(.002)
    change=(delta@matrix)*(dt/.020).clamp_max(1.)
    axis=contact[:,4:7];jaw=contact[:,7:10]
    rel=contact[:,1:4]-change[:,:3]
    radial=rel-axis*(axis*rel).sum(1,keepdim=True)
    speed=contact[:,10:13]-change[:,:3]/dt
    moved=F.normalize(jaw+torch.linalg.cross(change[:,3:],jaw),dim=1)
    skew=(moved*axis).sum(1,keepdim=True)
    return radial,speed,skew

class Contact:
    outputs=24
    def __init__(self,contact,raw,phase,u,matrix,weights):
        self.contact=contact;self.raw=raw;self.phase=phase
        self.u=u;self.matrix=matrix;self.weights=weights

    def errors(self,b,pred):
        return residuals(pred-self.u[b,:6],self.contact[b],self.matrix)

    def __call__(self,b,pred,aux,align):
        r,v,s=self.errors(b,pred)
        focus=(self.contact[b,0]>0).float()
        chase=(self.phase[b]<0).float()
        y=self.raw[b]
        def penalty(x,w):
            h=F.smooth_l1_loss(x,torch.zeros_like(x),beta=.5,reduction='none').mean(1)
            return (h*w).sum()/w.sum().clamp_min(1.)
        # Auxiliary outputs predict 20/40/60ms positions, relative velocity and axes.
        # Only the training decoder sees their labels. No teacher input to policy.
        pos=penalty(r/.020,focus)+.10*penalty(aux[:,3:12]-y[:,:9]/.05,chase)+.10*align
        vel=penalty(v/.50,focus)+.10*penalty(aux[:,12:15]-y[:,18:21]/.50,chase)
        ang=penalty(s/.35,focus)+.10*penalty(aux[:,15:24]-y[:,9:18],chase)
        return sum(w*t for w,t in zip(self.weights,(pos,vel,ang)))

    def measure(self,b,pred,aux):
        r,v,s=self.errors(b,pred)
        focus=self.contact[b,0]>0
        chase=self.phase[b]<0
        pos=(aux[:,3:12]*.05-self.raw[b,:9]).reshape(-1,3,3).norm(dim=2)
        return dict(proxy_mm=float(r[focus].norm(dim=1).mean()*1000),
            proxy_mps=float(v[focus].norm(dim=1).mean()),
            proxy_deg=float(s[focus].abs().clamp_max(1).asin().mean()*57.29578),
            future_mm=float(pos[chase].mean()*1000))

class Experiment(NativeExperiment):
    def __init__(self,root,name):
        super().__init__(root)
        self.root=root;self.name=name
        self.metadata.update(run=name,contact_weights=list(RUNS[name]))
    def make_objective(self,plan,ns,fit,val,obs,rot,raw,u,tick,phase):
        truth=labels(self.root,plan,ns)
        p=phase.cpu().numpy()
        np.testing.assert_array_equal(truth[:,0]>0,(p>=-3)&(p<0))
        matrix,report=calibrate(obs,rot,u.cpu().numpy(),p,fit,val,ns)
        self.metadata.update(calibration=report,response=matrix.tolist(),
            label_digest=hashlib.sha256(truth.tobytes()).hexdigest(),focus=int((truth[:,0]>0).sum()))
        return Contact(torch.from_numpy(truth).to(raw.device),raw,phase,u,
                       torch.from_numpy(matrix).to(raw.device),RUNS[self.name])

if __name__=='__main__':
    root=Path(sys.argv[1]);name=sys.argv[2];pilot='--pilot' in sys.argv
    stable=root/'temporal119'
    assert digest(stable/'catch.pt')==FROZEN
    recipe=Experiment(root,name)
    train(root/name,1 if pilot else 4,pilot,model_factory=recipe.model,initial_dir=stable,experiment=recipe)
    assert digest(stable/'catch.pt')==FROZEN
