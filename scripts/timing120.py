"""Isolated, unscored latency probe with real rendering and rolling observations."""
import sys,time,csv,secrets,json,hashlib
from pathlib import Path
from time import perf_counter_ns as clock

def benchmark(path,count,gpu=False,stream=False,stage=False):
    stream=stream or stage
    import eval114 as rt
    from eval114 import e
    import numpy as np,torch
    from verify119 import sha,read
    pt=path/'catch.pt'
    assert sha(pt)==read(path/'fit.json')['weights']
    native=read(path/'fit.json').get('source_rgb')==1024
    if native:import eval123 as rt
    rt.setup(e.f.mp.Lock(),pt)
    base=e.sim.model
    if stream:
        if not (gpu and native):raise ValueError('Native GPU inference required')
        from stream123 import StreamingSensor,RollingFrames
        e.sim.Sensor=StreamingSensor
        ring=RollingFrames('cuda')
        if stage:
            class Preloaded(StreamingSensor):
                prefetch=ring
            e.sim.Sensor=Preloaded
    if gpu:
        base.model.cuda()
        def cuda_action(rgb,state,k):
            with torch.inference_mode():
                images=ring(rgb) if stream else torch.from_numpy(np.ascontiguousarray(rgb))[None].cuda()
                robot=torch.from_numpy(np.ascontiguousarray(state,dtype=np.float32))[None].cuda()
                action=base.model(images,robot,torch.tensor([int(k)],device='cuda'))[0].cpu().numpy()
                assert action.shape==(7,) and np.isfinite(action).all() and np.abs(action).max()<=1 and abs(action[6])==1
                return action.copy()
        policy=cuda_action
    else:policy=base
    assert torch.get_num_threads()==1
    with np.load(path.parent/('native123/example.npz' if native else 'temporal119/example.npz')) as v:
        for _ in range(15):policy(v['rgb'][0],v['state'][0],0)
        if stream:
            raw=tuple(v['rgb'][0])
            for x in raw:x.flags.writeable=False
            if stage:
                for i,x in enumerate(raw[:7]):ring.stage(x,i)
            with torch.inference_mode():
                for k in range(17):
                    rgb=raw[k%8:]+raw[:k%8]
                    act=policy(rgb,v['state'][0],k)
                    inputs=torch.from_numpy(np.stack(rgb))[None].cuda()
                    assert torch.equal(inputs,ring.buffer[ring.start:ring.start+8][None])
                    ref=base.model(inputs,torch.from_numpy(v['state']).cuda(),torch.tensor([k],device='cuda'))
                    np.testing.assert_array_equal(act,ref[0].cpu().numpy())
            print('Verified 17 rolling windows and actions',flush=True)
    original_fork=e.fork
    original_expand=e.expand_action
    rows=[];start=t1=t2=idx=None
    def fork(b):
        nonlocal start
        start=clock()
        return original_fork(b)
    def infer(rgb,state,k):
        nonlocal t1,t2,idx
        t1=clock()
        y=policy(rgb,state,k)
        t2=clock()
        idx=k
        return y
    def finish(y):
        u=original_expand(y)
        now=clock()
        rows.append([i,seed,idx,(t1-start)/1e6,(t2-t1)/1e6,(now-start)/1e6])
        return u
    e.fork=fork;e.expand_action=finish;e.sim.model=infer
    try:
        for i in range(count):
            for _ in range(180):
                seed=secrets.randbits(64)
                d=e.f.transport(seed)
                if not isinstance(d,str):break
            else:raise RuntimeError('no impact')
            snapshots,arr,meta=d
            n=len(rows)
            e.closed_loop(snapshots,meta['release'],arr)
            assert [r[2] for r in rows[n:]]==list(range(len(arr['model_times'])))
        times=np.array([r[3:] for r in rows])
        assert np.all(times>0) and np.all(times[:,0]+times[:,1]<=times[:,2]+1e-6)
        if stream:assert ring.previous
        with (path/('preload123.csv' if stage else 'stream123.csv' if stream else 'gpu-timing120.csv' if gpu else 'timing.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['trial','seed','tick','input_ms','gpu_ms' if gpu else 'cpu_ms','action_ms']);w.writerows(rows)
        print(path,len(rows),np.percentile(times,[50,95],axis=0),int((times[:,2]>20).sum()),flush=True)
    finally:
        e.sim.model=base;e.fork=original_fork;e.expand_action=original_expand
        if e.sim.collector._renderer is not None:e.sim.collector._renderer.close()
if __name__=='__main__':
    # Keep latency measurements isolated from offline replay workers.
    until=time.monotonic()+900
    while Path('output/replay120.busy').is_file():
        if time.monotonic()>until:raise TimeoutError('Offline replay still active')
        time.sleep(3)
    benchmark(Path(sys.argv[1]),int(sys.argv[2]),'--gpu' in sys.argv,'--stream' in sys.argv,'--preload' in sys.argv)
