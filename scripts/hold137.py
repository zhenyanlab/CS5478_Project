"""Retrospective paired intervention on archived V137 actions. Never score a policy."""
import csv,sys,time,hashlib,json
from pathlib import Path
from diagnose112 import st,mp,fork,transport,read,digest,fast_contact,recovery_opening,carry,np,mujoco,width
from collect_random_positions import FN_PAD_MIN
ROOT=Path('results/heavy61_delivery/scratch137')
OUT=Path('output/mt137/hold')
MODES=('original','lock','anchor','both')

def forces(s):
    # Per-finger maximum normal contact force matches the original acceptance threshold.
    bodies=s.model.geom_bodyid;ids=s.ids
    sides={ids.left_body:0,ids.right_body:1}
    a=[0.,0.];f=np.empty(6)
    for j,c in enumerate(s.data.contact):
        l,r=bodies[c.geom1],bodies[c.geom2]
        if l!=ids.object_body and r!=ids.object_body:continue
        other=r if l==ids.object_body else l
        if other in sides:
            mujoco.mj_contactForce(s.model,s.data,j,f)
            side=sides[other];a[side]=max(a[side],abs(float(f[0])))
    return a

def observe(s):
    c=fast_contact(s)
    a=forces(s)
    assert bool(c[3])==(min(a)>=FN_PAD_MIN)
    return [*c,*a,width(s)]

def outcome(seq):
    assert seq.shape==(501,7) and np.isfinite(seq).all()
    valid=(seq[:,3]>0)&(seq[:,1]==0)
    assert valid[0]
    bad=np.flatnonzero(~valid)
    first=int(bad[0]) if len(bad) else None
    return dict(stable=not len(bad),loss_ms=None if not len(bad) else 2*first,
        ground=bool(seq[:,1].any()),end_grip=bool(valid[-1]),bad_samples=len(bad),
        detached=bool(((seq[:,0]==0)&(seq[:,1]==0)).any()))

def command(mode,b,anchor,original):
    assert mode in MODES
    a=original.copy()
    if mode in ('anchor','both'):a[:6]=carry(b,anchor)[:6]
    if mode in ('lock','both'):a[6]=1
    return a

def intervene(start,head,extra,mode):
    b=fork(start);rows=head.copy();actions=[]
    def watch(s):
        if len(rows)<501:rows.append(observe(s))
    anchor=b.data.xpos[b.ids.hand_body].copy()
    with recovery_opening(10):
        for old in extra:
            a=command(mode,b,anchor,old)
            actions.append(a)
            st.step_legal(b,a,after_substep=watch)
    target=b.data.xpos[b.ids.hand_body].copy()
    for _ in range(40):
        a=carry(b,target);actions.append(a)
        st.step_legal(b,a,after_substep=watch)
    return np.array(rows),np.asarray(actions)

def case(job):
    src,r=job
    i=r['index'];t=r['release'];m=r['model']
    assert r['eligible'] and m['active'] and m['free_ms']>=20 and m['gap_mm']>=1
    snaps,arr,meta=transport(r['seed'],range(t-30,t))
    s=snaps[t][0]
    assert meta['release']==t and meta['hit']['tick']==r['hit']['tick'] and r['strike']['ball_mass_kg']==.08
    assert hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()==r['state_sha']
    with np.load(src/f'{i}.npz') as f:z=dict(f)
    for name in ('contacts','pre','approach'):np.testing.assert_array_equal(arr[name],z[name])
    rows=[]
    with recovery_opening(10):
        for a in z['model_actions']:st.step_legal(s,a,after_substep=lambda b:rows.append(observe(b)))
    n=len(z['model_post'])
    np.testing.assert_array_equal(np.asarray(rows)[:n,:4],z['model_post'])
    head=rows[n-1:]
    wait=2*(len(head)-1)
    assert wait==m['wait'] and 0<=wait<20 and n*2==m['ms']
    extra=z['model_extra']
    assert extra.shape==(10,7)
    opened=np.flatnonzero(extra[:,6]<0)
    detail=dict(index=i,contact_ms=m['ms'],next_ms=wait,
                open_ms=wait+20*int(opened[0]) if len(opened) else None)
    series=[];control=[]
    for mode in MODES:
        seq,commands=intervene(s,head,extra,mode)
        result=outcome(seq)
        if mode=='original':
            np.testing.assert_array_equal(seq[:,:4],z['model_hold'])
            np.testing.assert_array_equal(commands,np.vstack([extra,z['model_fixed']]))
            assert result['stable']==m['stable'] and result['loss_ms']==m['first_loss_ms'] and result['ground']==m['ground']
        else:
            np.testing.assert_array_equal(seq[:len(head)],series[0][:len(head)])
            if m['first_loss_ms'] is not None and m['first_loss_ms']<=wait:
                assert result['loss_ms']==m['first_loss_ms']
        series.append(seq);control.append(commands)
        detail[mode]=result
    if not len(opened):
        np.testing.assert_array_equal(series[0],series[1])
        np.testing.assert_array_equal(series[2],series[3])
    return detail,np.stack(series),np.stack(control)

def main():
    d=read(ROOT/'results.json')
    assert d['model']==digest(ROOT/'catch.pt') and digest(ROOT/'results.json')==read(ROOT/'checked.json')['source']
    src=ROOT/'eval'/d['run']
    selected=[r for r in d['rows'] if r['eligible'] and r['model']['active']]
    assert len(selected)==60
    OUT.mkdir(exist_ok=True,parents=True)
    cases=[];traces=[];actions=[]
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        for j,(row,seq,cmd) in enumerate(pool.imap(case,[(src,r) for r in selected]),1):
            cases.append(row);traces.append(seq);actions.append(cmd)
            if j%10==0:print('replayed',j,flush=True)
    details=dict(source=digest(ROOT/'results.json'),threshold=float(FN_PAD_MIN),modes=MODES,cases=cases)
    np.savez_compressed(OUT/'signals.npz',traces=np.stack(traces),actions=np.stack(actions),
                        ids=[x['index'] for x in cases],modes=MODES)
    (OUT/'data.json').write_text(json.dumps(details,indent=2,allow_nan=False),encoding='utf8')
    for mode in MODES:
        print(mode,'stable',sum(x[mode]['stable'] for x in cases),
            'rescued',sum(x[mode]['stable'] and not x['original']['stable'] for x in cases),
            'lost',sum(not x[mode]['stable'] and x['original']['stable'] for x in cases))
if __name__=='__main__':main()
