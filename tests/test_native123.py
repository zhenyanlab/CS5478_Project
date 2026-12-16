"""Real 1024 frame cache, control timing, and single-policy export regression."""
from tests.experiment_inputs import requires_panda
import sys
from pathlib import Path
import pytest
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
from train123 import NativeExperiment,torch,nn,np,FROZEN,digest
from predict123 import Catch
from native123 import xy
base=root/'results/heavy61_delivery'

@pytest.fixture(scope='module')
def example():
    torch.set_num_threads(1)
    if not (base/'native123/example.npz').exists():pytest.skip('Needs external native replay cache')
    with np.load(base/'native123/example.npz') as z:
        return tuple(torch.from_numpy(z[k]) for k in ('rgb','state','step'))

def test_cache_exact(example):
    exp=NativeExperiment(base)
    model=exp.model().eval()
    low,tile=model.extract(*example[:2])
    with np.load(base/'native123/114001.npz') as z:
        np.testing.assert_array_equal(z['centers'][:8],xy(example[1][0].numpy()))
        for name,v in (('low',low),('tile',tile)):
            data=z[name][:8].cumsum(0,dtype=np.uint8)
            np.testing.assert_array_equal(v.permute(0,2,3,1).numpy()*255,data)
    assert tuple(example[0].shape)==(1,8,1024,1024,3)
    assert np.all(np.any(np.diff(example[0][0].numpy(),axis=0)!=0,axis=(1,2,3)))
    assert tile.shape==(8,3,96,96)

def test_new_depth_and_training_path(example):
    exp=NativeExperiment(base)
    n=exp.model().eval()
    assert len(n.fuse.blocks)==16 and n.fuse.position.shape==(1,8,512)
    source=base/'temporal119/catch.pt'
    assert digest(source)==FROZEN
    with source.open('rb') as f:initial=torch.jit.load(f,map_location='cpu')
    n.load_state_dict(exp.initialize(n,initial.state_dict()),strict=True)
    st=torch.randn(1,8,40)
    crop=torch.randn(1,8,40)
    seq=n.fuse.sequence(st,crop)
    crop[:,4:]+=5.
    changed=n.fuse.sequence(st,crop)
    torch.testing.assert_close(seq[:,:4],changed[:,:4])
    assert not torch.allclose(seq[:,-1],changed[:,-1])
    n(*example)[:,:6].sum().backward()
    assert n.native[-1].weight.grad.abs().sum()>0
    assert n.vision.detector[0].weight.grad.abs().sum()>0
    assert all(b.out.weight.grad.abs().sum()>0 for b in n.fuse.blocks)

@requires_panda
def test_native_camera():
    import eval123
    from unittest.mock import patch
    import multiprocessing as mp
    import secrets
    e=eval123.e
    e.sim.init(mp.Lock())
    for _ in range(120):
        value=e.f.transport(secrets.randbits(64))
        if not isinstance(value,str):break
    assert not isinstance(value,str)
    hist,_,meta=value
    sensor=eval123.NativeSensor(camera=e.sim.FULL_ARM_CAMERA)
    try:
        frames=[]
        render=eval123.mujoco.Renderer.render
        def capture_raw(renderer,*args,**kwargs):
            raw=render(renderer,*args,**kwargs)
            frames.append(raw.copy())
            return raw
        # Compare the pixels from the actual capture, without rendering a second time.
        with patch.object(eval123.mujoco.Renderer,'render',capture_raw):
            for k in range(meta['release']-70,meta['release']+1,10):
                s,u=hist[k]
                e.mujoco.mj_forward(s.model,s.data)
                sensor.capture(s,u)
        result=sensor.features(record=False)
        assert result['images'].shape==(8,1024,1024,3)
        assert result['proprio'].shape==(8,54)
        np.testing.assert_allclose(np.diff(result['times']),.02,atol=1e-8)
        np.testing.assert_array_equal(np.stack(frames),result['images'])
    finally:sensor.close()

def test_deployed_native(example):
    d=base/'native16'
    if not (d/'fit.json').is_file():pytest.skip('Run after full training')
    from accept120 import verify,verify_model
    info=verify_model(d)
    assert info['cached_frames']==238190 and info['layers']==16 and info['source_rgb']==1024
    assert info['grad']['native']>0
    c=Catch(d/'catch.pt')
    net=NativeExperiment(base).model().eval()
    net.load_state_dict(c.model.state_dict(),strict=True)
    rgb,obs,step=example
    y=c(rgb[0].numpy(),obs[0].numpy(),int(step[0]))
    np.testing.assert_allclose(y,net(*example)[0].detach().numpy(),rtol=0,atol=3e-5)
    with pytest.raises(ValueError):c(rgb[0, :,::4,::4].numpy(),obs[0].numpy(),0)
    with pytest.raises(ValueError):c(rgb[0].numpy(),obs[0,:,:53].numpy(),0)
    with pytest.raises(ValueError):c(rgb[0,:7].numpy(),obs[0].numpy(),0)
    with pytest.raises(ValueError):c(rgb[0].numpy(),obs[0].numpy(),-1)
    broken=obs[0].numpy().copy()
    broken[-1,0]=np.nan
    with pytest.raises(ValueError):c(rgb[0].numpy(),broken,0)
    with torch.no_grad():
        low,tile=net.extract(rgb,obs)
        a,b=net.frames(low,tile);_,z=net.frames(low,tile*0)
        assert not torch.allclose(z,b)
    verify(d)

def test_streaming_window(example):
    from stream123 import RollingFrames,StreamingSensor
    ring=RollingFrames('cpu')
    sensor=StreamingSensor()
    raw=tuple(example[0][0].numpy())
    for x in raw:x.flags.writeable=False
    with pytest.raises(ValueError):ring.stage(raw[1],1)
    for i,x in enumerate(raw[:7]):ring.stage(x,i)
    for i in range(25):
        sensor.frames.append(raw[i%8])
        sensor.times.append(i*.02)
        sensor.proprio.append(example[1][0,i%8].numpy())
        if i<7:
            with pytest.raises(ValueError):sensor.features(record=False)
            continue
        frames=sensor.features(record=False)['images']
        np.testing.assert_array_equal(ring(frames)[0].numpy(),np.stack(frames))
        assert ring.start==(i-7)%8
    sensor.times.append(.75)
    with pytest.raises(ValueError):sensor.features(record=False)
    # No stale image can survive an episode reset or a mutable external input.
    mutable=tuple(x.copy() for x in raw)
    np.testing.assert_array_equal(ring(mutable)[0].numpy(),np.stack(mutable))
    mutable[2].fill(0)
    moved=mutable[1:]+mutable[:1]
    np.testing.assert_array_equal(ring(moved)[0].numpy(),np.stack(moved))
    with pytest.raises(ValueError):ring(moved[:-1])
