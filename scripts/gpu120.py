"""Standalone GPU latency incl. input/output transfers on one real calibration window."""
from pathlib import Path
import sys,time,json,hashlib,numpy as np,torch
torch.set_num_threads(1)
@torch.inference_mode()
def measure(d):
    pt=d/'catch.pt';sha=hashlib.sha256(pt.read_bytes()).hexdigest()
    assert sha==json.loads((d/'fit.json').read_bytes())['weights']
    with pt.open('rb') as f:net=torch.jit.load(f,map_location='cpu').eval()
    sample='native123/example.npz' if json.loads((d/'fit.json').read_bytes()).get('source_rgb')==1024 else 'temporal119/example.npz'
    with np.load(d.parent/sample) as v:
        example=[torch.from_numpy(v[k]) for k in ('rgb','state','step')]
    cpu=net(*example).numpy()
    net.cuda()
    samples=[]
    for i in range(175):
        t=time.perf_counter_ns()
        y=net(*(x.cuda() for x in example)).cpu().numpy()
        ms=(time.perf_counter_ns()-t)/1e6
        assert y.shape==(1,7) and np.isfinite(y).all()
        if i>=25:samples.append(ms)
    np.testing.assert_allclose(y,cpu,rtol=0,atol=1e-3)
    print(json.dumps(dict(name=d.name,gpu=torch.cuda.get_device_name(0),sha=sha,median=float(np.median(samples)),
                          p95=float(np.percentile(samples,95)),max=max(samples),calls=len(samples),diff=float(np.abs(cpu-y).max()))))
if __name__=='__main__':measure(Path(sys.argv[1]))
