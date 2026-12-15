"""Wrist-aware successful demonstrations with physical settling corrections."""
import os,sys,shutil
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(Path.cwd()),str(Path.cwd()/'scripts')]
import grasp_outcome
import wrist114 as w
from wrist114 import g,np,st
assert g.record_outcome is grasp_outcome.record_outcome

def physical(start,ct,t,cmd):
    a,p=g.rollout(start,lambda s,j:cmd[j],len(cmd))
    if not p[-1,3]:return
    s=g.fork(start);seen=[]
    def hook(b):seen.append(g.fast_contact(b))
    def ok():return all(row[3] and not row[1] for row in seen[len(p)-1:])
    with g.recovery_opening(10):
        for u in a:st.step_legal(s,u,after_substep=hook)
    if not ok():return
    stat=g.score(start,a,p,ct,t)
    if not stat['active']:return
    # Compare short continuation of the last pursuit with the nominal hold.
    # Retain the first complete physical success only.
    anchor=s.data.xpos[s.ids.hand_body].copy()
    for factor in (.32,0.,.65):
        b=g.fork(s);del seen[len(a)*10:]
        settling=[]
        for k in range(3):
            if not ok():break
            if factor and k<2:
                u=a[-1].copy()
                u[:6]*=factor*(1 if k==0 else .32)
                u[6]=1.
                settling.append(u)
            else:
                if factor and k==2:anchor=b.data.xpos[b.ids.hand_body].copy()
                u=g.carry(b,anchor)
            st.step_legal(b,u,after_substep=hook)
        anchor=s.data.xpos[s.ids.hand_body].copy()
        if not ok():continue
        q=[]
        rec=grasp_outcome.record_outcome(g.fork(start),a,p,g.fast_contact,
            before=lambda b,j:q.append(b.data.qpos.copy()),settling=settling)
        c=rec['outcome_contacts']
        if c[:,3].all() and not c[:,1].any():
            rec.update(correction_steps=len(settling),gain=factor)
            return a,p,stat,np.asarray(q),rec

def validate(*args):return w.validated(*args,physical=physical)

def one(job):
    if shutil.disk_usage(job[0]).free<12*1024**3:raise RuntimeError('low disk space')
    return g.one(job,propose=w.trial,validate=validate)
if __name__=='__main__':g.run(Path(sys.argv[1]),*map(int,sys.argv[2:]),worker=one)
