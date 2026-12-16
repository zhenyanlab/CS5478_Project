"""Audit later recoveries in archived invalid-contact cases. No rescoring or model calls."""
from failures137 import ROOT,OUT,read,digest,transport,hashlib,st,mp,e,geometry,recovery_opening,np,json
from diagnose112 import mujoco,width
from search_corrective_grasps import measure

def first_clear(rows,gaps,apertures,u,first):
    candidates=[]
    free=(rows[:,0]==0)&(rows[:,1]==0)
    assert free[0]
    for j in np.flatnonzero((rows[1:,3]>0)&(rows[:-1,3]==0))+1:
        if j<=first:continue
        if j>len(u)*10 or rows[:j+1,1].any():break
        cuts=np.diff(np.r_[False,free[:j],False].astype(int))
        runs=[(int(lo),int(hi),float(max(gaps[lo:hi]))) for lo,hi in
              zip(np.flatnonzero(cuts>0),np.flatnonzero(cuts<0))]
        qualifying=[(lo,hi,g) for lo,hi,g in runs if hi-lo>=10 and g>=1.]
        ctrl=u[:(j+9)//10]
        active=measure(ctrl,apertures[:j+1])
        event=dict(ms=int(2*j),active=bool(active),clear=bool(qualifying))
        candidates.append(event)
        if not qualifying or not active:continue
        # Never skip an earlier valid pinch just because a later one lasted longer.
        lo,hi,g=qualifying[-1]
        interval=rows[j:j+501]
        assert len(interval)==501
        ok=(interval[:,3]>0)&(interval[:,1]==0)
        close=int(active['close_ms'][-1])
        event.update(free_ms=2*(hi-lo),gap=g,close=close,free_start=2*lo,
                     after_first=bool(lo>first and close>=2*first),
                     stable=bool(ok.all()),loss=None if ok.all() else int(2*np.flatnonzero(~ok)[0]))
        return candidates,event
    return candidates,None

def case(job):
    src,r=job;i=r['index'];tick=r['release']
    snaps,arr,meta=transport(r['seed'],range(tick-30,tick))
    b=snaps[tick][0]
    assert meta['release']==tick and meta['hit']['tick']==r['hit']['tick']
    assert hashlib.sha256(np.r_[b.data.qpos,b.data.qvel].tobytes()).hexdigest()==r['state_sha']
    with np.load(src/f'{i}.npz') as f:z=dict(f)
    for name in ('contacts','approach','pre'):np.testing.assert_array_equal(arr[name],z[name])
    m=b.model;ids=b.ids
    pads=np.flatnonzero(np.isin(m.geom_bodyid,[ids.left_body,ids.right_body]) & (m.geom_contype!=0) & (m.geom_type==mujoco.mjtGeom.mjGEOM_BOX))
    assert len(pads)>=2
    tmp=mujoco.MjData(m);c=[];gaps=[];ap=[]
    u=np.vstack([z['model_actions'],z['model_extra']])
    def record(s):
        row=e.fast_contact(s);gap=0.
        if len(c)<=len(u)*10 and not row[0] and not row[1]:
            tmp.qpos[:]=s.data.qpos
            mujoco.mj_kinematics(m,tmp)
            gap=1000*max(0.,min(mujoco.mj_geomDistance(m,tmp,int(k),ids.object_geom,1.,None) for k in pads))
        c.append(row);ap.append(width(s));gaps.append(gap)
    record(b)
    with recovery_opening(10):
        for cmd in u:st.step_legal(b,cmd,after_substep=record)
    anchor=b.data.xpos[b.ids.hand_body].copy()
    for j in range(50):
        cmd=e.carry(b,anchor)
        if j<40:np.testing.assert_array_equal(cmd,z['model_fixed'][j])
        st.step_legal(b,cmd,after_substep=record)
    first=len(z['model_post']);c=np.array(c)
    np.testing.assert_array_equal(c[1:first+1],z['model_post'])
    np.testing.assert_array_equal(c[first:first+501],z['model_hold'])
    ev,found=first_clear(c,gaps,np.asarray(ap),u,first)
    return dict(index=i,first_ms=2*first,events=ev,found=found)

def main():
    raw=read(ROOT/'results.json')
    assert digest(ROOT/'results.json')==read(ROOT/'checked.json')['source']
    jobs=[(ROOT/'eval'/raw['run'],r) for r in raw['rows'] if r['eligible'] and r['model']['caught'] and not r['model']['active']]
    assert len(jobs)==27
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:results=pool.map(case,jobs)
    (OUT/'retry.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
    for row in results:
        if row['found']:print(row['index'],row['first_ms'],row['found'])
if __name__=='__main__':main()
