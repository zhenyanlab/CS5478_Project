"""Measure pre-command grasp-relative geometry without changing the running simulation."""
from impact_intercept import restore
from moving_dataset import *
from post_loss import recovery_opening
from training.cylinder_fusion import project_point
from training.sphere_rescue import SPHERE_CAMERA

def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2))
def points(d,h,o):
    return d.xpos[h]+.103*d.xmat[h].reshape(3,3)[:,2],d.xpos[o]

def truth(s):
    m=s.model;d=copy.copy(s.data);h=s.ids.hand_body;o=s.ids.object_body
    # mj_step may leave derived positions at the last substep. Refresh a private copy.
    mujoco.mj_fwdPosition(m,d)
    hand,obj=points(d,h,o)
    def velocity(body,x):
        j=np.empty((3,m.nv));mujoco.mj_jac(m,d,j,None,x,body)
        return j@d.qvel
    return np.r_[obj-hand,velocity(o,obj)-velocity(h,hand)]

def locate(root,name):
    f=root/name
    if f.name=='expert.npz':
        src=name.split('/')[0];g,k=f.parent.name.split('_')
        return ('more47' if src=='brake48' else src),g,int(k),f.parents[2]/(f.parent.name+'.npz')
    src,g,k=f.stem.split('_')[:3]
    return src,g,int(k),f

def camera(s, preset=SPHERE_CAMERA):
    cam=mujoco.MjvCamera()
    for k,v in preset.items():setattr(cam,k,v)
    scene=mujoco.MjvScene(s.model,maxgeom=1000)
    mujoco.mjv_updateScene(s.model,s.data,mujoco.MjvOption(),None,cam,mujoco.mjtCatBit.mjCAT_ALL,scene)
    return scene

def process(job):
    root,src,g,files=job;p=root/src/'train'/g
    assert int(g) not in read(root/src/'plan.json').get('test_groups',[])
    cases=read(p/'cases.json')
    for i,name in files:
        dest=root/'diag56'/f'{i}.npz'
        if dest.exists():continue
        _,_,k,solution=locate(root,name);s=restore(p,cases[k]);scene=camera(s)
        with np.load(solution) as z:a=z['actions'];skip=int(z['skip']) if 'skip' in z else 0
        with np.load(root/name) as z:h=z['proprio'];y=z['y']
        np.testing.assert_array_equal(y,a[skip:][:,[0,1,2,6]])
        np.testing.assert_array_equal(h[1:,:-1],h[:-1,1:])
        with np.load(p/f'{k}.npz') as z:prev=z['pre'][-1]
        rows=[]
        with recovery_opening(10):
            for j,action in enumerate(a):
                if j>=skip:
                    obs=h[j-skip,-1];d=s.data
                    np.testing.assert_allclose(obs[27:34],prev,atol=1e-6)
                    q=d.qpos[s.model.jnt_qposadr[s.ids.arm_jnt]]
                    np.testing.assert_allclose(obs[34:48],np.r_[q,d.qvel[s.ids.arm_dof]],atol=1e-6)
                    hand,obj=points(d,s.ids.hand_body,s.ids.object_body)
                    uv=project_point(scene,obj);huv=project_point(scene,hand)
                    np.testing.assert_allclose(obs[54:56]*512-.5,huv,atol=.001)
                    gt=truth(s)
                    rows.append(np.r_[gt,uv,np.linalg.norm(gt[:3]-(obj-hand)),d.time])
                st.step_legal(s,action);prev=action
        rows=np.asarray(rows);np.testing.assert_allclose(np.diff(rows[:,-1]),.02,atol=1e-9)
        np.savez(dest,rows=rows,name=name)
    return src,g,len(files)

if __name__=='__main__':
    root=Path(sys.argv[1]);out=root/'diag56';out.mkdir(exist_ok=True);groups={}
    for i,name in enumerate(read(root/'policy55/training.json')['keys']):
        src,g,_,_=locate(root,name);groups.setdefault((src,g),[]).append((i,name))
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
        for row in pool.imap_unordered(process,[(root,*key,files) for key,files in groups.items()]):print(row,flush=True)
