"""Re-render original trajectories at 512 and independently downsample to 256 and 128."""
from state56 import *
from train_moving import rebuild
from visualization.camera import mjv_camera_from_preset
from PIL import Image
from whole_frame_data import data_directory

def group(job):
    root,src,g,files=job;p=root/src/'train'/g;cases=read(p/'cases.json')
    initial,warm=rebuild(p);cam=mjv_camera_from_preset(SPHERE_CAMERA)
    for i,name in files:
        dest=data_directory(root)/f'{i}.npz'
        if dest.exists():continue
        _,_,k,f=locate(root,name);s=fork(initial)
        with np.load(f) as z:a=z['actions'];skip=int(z['skip']) if 'skip' in z else 0
        with np.load(p/f'{k}.npz') as z:pre=z['pre'];q=z['q']
        with np.load(root/name) as z:
            h=z['proprio'][:,:,:48];y=z['y'];im=z['images'][:,:,:,:128]
        np.testing.assert_array_equal(y,a[skip:][:,[0,1,2,6]])
        target=np.concatenate([im[0,:7],im[:,-1]])
        robot=np.concatenate([h[0,:7],h[:,-1]])
        frames=[];errors=[];times=[]
        s.model.vis.global_.offwidth=max(512,s.model.vis.global_.offwidth)
        s.model.vis.global_.offheight=max(512,s.model.vis.global_.offheight)
        with mujoco.Renderer(s.model,height=512,width=512) as render:
            def capture():
                j=len(frames);d=s.data
                np.testing.assert_allclose(robot[j,34:],np.r_[d.qpos[s.model.jnt_qposadr[s.ids.arm_jnt]],d.qvel[s.ids.arm_dof]],atol=1e-6)
                render.update_scene(d,camera=cam);raw=Image.fromarray(render.render())
                small=np.asarray(raw.resize((128,128),Image.Resampling.BILINEAR))
                diff=np.abs(small.astype(np.int16)-target[j])
                errors.append([diff.mean(),diff.max(),np.count_nonzero(diff)])
                frames.append(np.asarray(raw.resize((256,256),Image.Resampling.BILINEAR)))
                times.append(float(d.time))
            for j,b in enumerate(warm):
                if j-len(warm)-len(pre)>=skip-7:capture()
                st.step_legal(s,b)
            st.launch_ball(s,**cases[k]['spec'])
            for j,b in enumerate(pre):
                if j-len(pre)>=skip-7:capture()
                st.step_legal(s,b)
            np.testing.assert_allclose(s.data.qpos,q,atol=1e-8,rtol=0)
            with recovery_opening(10):
                for b in a:capture();st.step_legal(s,b)
        assert len(frames)==len(y)+7
        np.testing.assert_allclose(np.diff(times),.02,atol=1e-9)
        tmp=dest.with_suffix('.partial.npz')
        np.savez_compressed(tmp,name=name,frames=frames,proprio=h,y=y,errors=errors,times=times)
        tmp.replace(dest)
    return src,g,len(files)

if __name__=='__main__':
    root=Path(sys.argv[1]);data_directory(root).mkdir(parents=True,exist_ok=True);groups={}
    for i,name in enumerate(read(root/'whole57/training.json')['keys']):
        src,g,_,_=locate(root,name);groups.setdefault((src,g),[]).append((i,name))
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        for row in pool.imap_unordered(group,[(root,*k,v) for k,v in groups.items()]):print(row,flush=True)
