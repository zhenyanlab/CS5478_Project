from train_moving import rebuild,cases
from moving_dataset import *
from data_generation.oracles.plan_c.future_trajectory import sample_kin

def restore(p,r):
    initial,warm=rebuild(p);s=fork(initial)
    for a in warm:st.step_legal(s,a)
    st.launch_ball(s,**r['spec'])
    with np.load(p/f"{r['id']}.npz") as f:
        for a in f['pre']:st.step_legal(s,a)
        np.testing.assert_allclose(s.data.qpos,f['q'],rtol=0,atol=1e-8)
        assert (f['pre'][:,6]>.999).all() and not f['contacts'][-10:,:2].any()
    return s

def kin(s):
    k=sample_kin(s)
    return k['p_obj']-k['p_hand']-k['R_hand'][:,2]*.103,k['v_obj'],k['v_hand'],k['u_obj'],k['opening']

def inspect(root):
    st.base=st.make_cylinder_sim()[0];rows=[]
    for p,r in cases(root,'train'):
        e,v,h,u,g=kin(restore(p,r))
        score=np.linalg.norm((e+.09*(v-h))[:2])+.4*abs(e[2]+.09*v[2])
        rows.append(dict(group=p.name,id=r['id'],score=score,e=e.tolist(),v=v.tolist(),h=h.tolist(),axis=u.tolist(),gap=g))
    print(json.dumps(sorted(rows,key=lambda r:r['score'])))
if __name__=='__main__':inspect(Path(sys.argv[1]))
