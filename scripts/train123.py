"""16x512 V119 continuation with native 1024 global + camera-calibrated hand detail."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train120 import Policy,Experiment,FROZEN,nn,torch,train,digest,np,F
from native123 import project,xy

def split_rgb(rgb,state,center,rot,focal,axis):
    # Vectorized 16x16 integer mean. Keep RGB8 to transfer a single 8-frame window.
    x=rgb.reshape(-1,1024,1024,3)
    low=F.avg_pool2d(x.permute(0,3,1,2).float(),16)
    low=(low+.5).floor()/255.
    uvz=(state.reshape(-1,54)[:,48:51].double()-center)@rot.T
    pos=(512+focal*uvz[:,:2]/uvz[:,2:3].clamp_min(.01)).round().long().clamp(48,976)
    rows=pos[:,1,None]+axis
    cols=pos[:,0,None]+axis
    idx=(rows[:,:,None]*1024+cols[:,None,:]).reshape(-1,96*96,1)
    tile=x.reshape(-1,1024*1024,3).gather(1,idx.expand(-1,-1,3))
    return low,tile.reshape(-1,96,96,3).permute(0,3,1,2).float()/255.

class NativePolicy(Policy):
    def __init__(self):
        super().__init__(16,512,False)
        with torch.random.fork_rng(devices=[]):
            self.native=nn.Sequential(nn.Conv2d(3,16,4,4),nn.SiLU(),
                   nn.Conv2d(16,24,3,2,1),nn.SiLU(),nn.Conv2d(24,24,3,2,1),nn.SiLU(),
                   nn.Flatten(),nn.Linear(24*6*6,40),nn.LayerNorm(40),nn.SiLU(),nn.Linear(40,40))
            nn.init.zeros_(self.native[-1].weight);nn.init.zeros_(self.native[-1].bias)
        center,rot,self.focal=project()
        self.register_buffer('camera_center',torch.from_numpy(center))
        self.register_buffer('camera_rot',torch.from_numpy(rot))
        self.register_buffer('pixel_axis',torch.arange(-48,48))
    def extract(self,rgb,state):
        return split_rgb(rgb,state,self.camera_center,self.camera_rot,self.focal,self.pixel_axis)
    def frames(self,pooled,tile):
        marks,coarse=super().frames(pooled)
        return marks,coarse+self.native((tile-.5)*2.)
    def forward(self,rgb,state,step):
        marks,feat=self.frames(*self.extract(rgb,state))
        y,jaw,_=self.decide(marks.reshape(-1,8,8),feat.reshape(-1,8,40),state,step)
        return torch.cat([y,torch.where(jaw[:,None]>=0,1.,-1.)],1)

class NativeExperiment(Experiment):
    def __init__(self,root):
        self.layers=16;self.width=512;self.high=True
        self.example=root/'native123'/'example.npz'
        self.metadata=dict(run='native16',layers=16,width=512,heads=8,detail_grid=1024,tile=96,source_rgb=1024)
    def model(self):return NativePolicy()
    def initialize(self,net,initial):
        # These weights have no counterpart in the lower-resolution policy.
        extra={k:v for k,v in net.state_dict().items() if k.startswith(('native.','camera_','pixel_axis'))}
        return super().initialize(net,{**initial,**extra})
    def prepare(self,src,plan,ns,rgb):
        from concurrent.futures import ThreadPoolExecutor
        self.bank=torch.empty((len(rgb),96,96,3),dtype=torch.uint8)
        lengths=(np.array(ns)+17).reshape(-1,25)
        offsets=np.cumsum([0,*lengths.sum(1)])
        assert offsets[-1]==len(rgb)
        files=src.parent/'native123'
        def load_batch(job):
            b,(key,folder,_)=job
            with np.load(files/f'{key}.npz') as z,np.load(src/folder/f'{key}.npz') as ref:
                np.testing.assert_array_equal(z['ids'],ref['audit'][:,0].astype(int))
                np.testing.assert_array_equal(z['centers'],xy(ref['obs']))
                lo=z['low'].cumsum(0,dtype=np.uint8);hi=z['tile'].cumsum(0,dtype=np.uint8)
                h=hashlib.sha256(lo.tobytes()+hi.tobytes()).hexdigest()
                assert h==str(z['checksum']) and len(lo)==len(hi)==offsets[b+1]-offsets[b]
            self.bank[offsets[b]:offsets[b+1]].numpy()[:]=hi
            return h,torch.from_numpy(lo).permute(0,3,1,2).short()*16
        checks=[]
        with ThreadPoolExecutor(5) as pool:
            for b,(h,lo) in enumerate(pool.map(load_batch,enumerate(plan['batches']))):
                checks.append(h)
                rgb[offsets[b]:offsets[b+1]].copy_(lo)
                if b%80==0:print('checked native batches',b+1,flush=True)
        self.metadata['cached_frames']=len(rgb)
        self.metadata['cache_digest']=hashlib.sha256(''.join(checks).encode()).hexdigest()
        print('verified native inputs',len(rgb),len(checks),flush=True)
    def fetch(self,idx):
        return self.bank.index_select(0,idx.cpu()).cuda().permute(0,3,1,2).float()/255.

if __name__=='__main__':
    root=Path(sys.argv[1])
    stable=root/'temporal119'
    assert digest(stable/'catch.pt')==FROZEN
    recipe=NativeExperiment(root)
    train(root/'native16',int(sys.argv[2]),False,model_factory=recipe.model,initial_dir=stable,experiment=recipe)
    assert digest(stable/'catch.pt')==FROZEN
