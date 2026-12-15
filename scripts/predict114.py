"""Runtime for a single exported policy. No training imports, weight sidecars or expert."""
import sys
import numpy as np
import torch

class Catch:
    def __init__(self,path):
        with open(path,'rb') as f:
            self.model=torch.jit.load(f,map_location='cpu').eval()

    @torch.inference_mode()
    def __call__(self,images,robot,step):
        if images.shape!=(8,256,256,3) or images.dtype!=np.uint8:
            raise ValueError('Expected eight RGB8 256x256 images')
        if robot.shape!=(8,54) or not np.isfinite(robot).all():
            raise ValueError('Expected eight finite 54-D observations')
        if not isinstance(step,(int,np.integer)) or step<0:
            raise ValueError('Expected zero-based control index')
        x=torch.from_numpy(np.ascontiguousarray(images))[None]
        s=torch.from_numpy(np.ascontiguousarray(robot,dtype=np.float32))[None]
        a=self.model(x,s,torch.tensor([int(step)]))[0].numpy()
        if a.shape!=(7,) or not np.isfinite(a).all() or np.abs(a).max()>1 or abs(a[6])!=1 or np.linalg.norm(a[3:6])>.550001:
            raise ValueError('Invalid action')
        return a.copy()

if __name__=='__main__':
    torch.set_num_threads(1)
    model=Catch(sys.argv[1])
    with np.load(sys.argv[2],allow_pickle=False) as d:
        print(model(d['rgb'][0],d['state'][0],int(d['step'][0])).tolist())
