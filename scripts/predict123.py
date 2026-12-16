"""Stand-alone real 1024x1024 RGB inference. No MuJoCo or training imports."""
from pathlib import Path
import sys
import numpy as np
import torch

class Catch:
    def __init__(self,path):
        with open(path,'rb') as f:self.model=torch.jit.load(f,map_location='cpu').eval()
    @torch.inference_mode()
    def __call__(self,images,robot,step):
        if images.shape!=(8,1024,1024,3) or images.dtype!=np.uint8:raise ValueError('8 native RGB8 1024 square frames required')
        if robot.shape!=(8,54) or not np.isfinite(robot).all():raise ValueError('8 x 54 finite state values required')
        if not isinstance(step,(int,np.integer)) or step<0:raise ValueError('non-negative tick required')
        rgb=torch.from_numpy(np.ascontiguousarray(images))[None]
        state=torch.from_numpy(np.ascontiguousarray(robot,dtype=np.float32))[None]
        y=self.model(rgb,state,torch.tensor([int(step)]))[0].numpy()
        if y.shape!=(7,) or not np.isfinite(y).all() or np.abs(y).max()>1 or abs(y[6])!=1 or np.linalg.norm(y[3:6])>.550001:
            raise ValueError('invalid action')
        return y.copy()

if __name__=='__main__':
    torch.set_num_threads(1)
    fn=Catch(sys.argv[1])
    with np.load(sys.argv[2],allow_pickle=False) as x:
        print(fn(x['rgb'][0],x['state'][0],int(x['step'][0])).tolist())
