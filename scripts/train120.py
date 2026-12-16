"""Matched V119 continuations. The frozen checkpoint is read only."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train119 import Temporal,Block,train,nn,torch,F
from train118 import np,read,digest

FROZEN='263af78ba685bff92f9f5400e3c275e38416027aacfb1131f2d4f8515b0b1501'
RUNS={'control120':(4,256,False),'depth120':(8,256,False),
      'wide121':(8,512,False),'vision122':(8,256,True)}

class WideBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(512)
        self.qkv=nn.Linear(512,1536)
        self.out=nn.Linear(512,512)
        self.ffn=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512))
    def forward(self,x):
        q,k,v=self.qkv(self.norm(x)).reshape(-1,8,3,8,64).permute(2,0,3,1,4).unbind(0)
        x=x+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(-1,8,512))
        return x+self.ffn(x)

class Policy(Temporal):
    def __init__(self,layers,width,high):
        super().__init__()
        self.high=high
        with torch.random.fork_rng(devices=[]):
            m=self.fuse
            if width==512:
                m.input=nn.Linear(80,512)
                m.position=nn.Parameter(torch.zeros(1,8,512))
                m.readout=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,256))
                m.blocks=nn.Sequential(*(WideBlock() for _ in range(layers)))
            else:
                for _ in range(layers-4):m.blocks.append(Block())
            for block in list(m.blocks)[4:]:
                for layer in (block.out,block.ffn[-1]):
                    nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        if high:
            y,x=torch.meshgrid(torch.arange(24)-11.5,torch.arange(24)-11.5,indexing='ij')
            self.register_buffer('fine_mesh',torch.stack([x,y],dim=-1)[None]/64.)
    def frames(self,pooled,fine=None):
        if not self.high:return super().frames(pooled)
        marks=self.vision.marks(pooled)
        # Keep the exact same low frequencies as the 64-grid controls. This
        # cancels tiny rasterizer differences in re-rendered post-contact frames;
        # unmodified live images already have this mean by construction.
        fine=fine+F.interpolate(pooled-F.avg_pool2d(fine,2),scale_factor=2.,mode='nearest')
        grid=marks[:,None,None,:2]*.5+self.fine_mesh
        local=F.grid_sample(fine,grid,mode='bilinear',padding_mode='border',align_corners=False)
        feat=self.detail[1](self.detail[0]((local-.5)*2.))
        return marks,self.detail[2:](F.avg_pool2d(feat,2))
    def forward(self,rgb,state,step):
        if not self.high:return super().forward(rgb,state,step)
        raw=rgb.reshape(-1,256,256,3).permute(0,3,1,2).float()
        fine=F.avg_pool2d(raw,2)
        marks,crop=self.frames(F.avg_pool2d(fine,2)/255.,fine/255.)
        y,jaw,_=self.decide(marks.reshape(-1,8,8),crop.reshape(-1,8,40),state,step)
        return torch.cat([y,torch.where(jaw[:,None]>=0,1.,-1.)],1)

class Experiment:
    def __init__(self,name):
        self.layers,self.width,self.high=RUNS[name]
        self.metadata=dict(run=name,layers=self.layers,width=self.width,heads=8,detail_grid=128 if self.high else 64)
    def model(self):
        return Policy(self.layers,self.width,self.high)
    def initialize(self,net,initial):
        # Duplicate each channel and split its outgoing weights. Opposite
        # perturbations break gradient symmetry while leaving the function intact.
        state=net.state_dict()
        with torch.random.fork_rng(devices=[]):
            for k,v in initial.items():
                shape=state[k].shape
                if v.shape!=shape:
                    assert self.width==512 and k.startswith('fuse.')
                    for axis,n in enumerate(shape):
                        if v.shape[axis]==n:continue
                        assert n==2*v.shape[axis]
                        if v.ndim==2 and axis==1:
                            noise=torch.randn_like(v)*.003
                            v=torch.stack([v*.5+noise,v*.5-noise],dim=-1).flatten(1)
                        else:v=v.repeat_interleave(2,dim=axis)
                    if '.qkv.' in k:
                        v[:1024]*=2**(-.25)
                state[k]=v
        assert all(k=='fine_mesh' or (k.startswith('fuse.blocks.') and int(k.split('.')[2])>=4) for k in set(state)-set(initial))
        return state
    def prepare(self,src,plan,ns,rgb):
        if not self.high:return
        from concurrent.futures import ThreadPoolExecutor
        self.bank=torch.empty((len(rgb),3,128,128),dtype=torch.int16)
        total=np.zeros(3,dtype=np.int64)
        lengths=(np.array(ns)+17).reshape(-1,25)
        offsets=np.cumsum([0,*lengths.sum(1)])
        assert offsets[-1]==len(rgb)
        def unpack(job):
            b,(key,_,_)=job
            with np.load(src.parent/'detail120'/f'{key}.npz') as z:
                np.testing.assert_array_equal(z['ids'],109000000+key+np.arange(25))
                if 'delta' in z:
                    a=z['delta'].cumsum(axis=0,dtype=np.int16)
                    assert hashlib.sha256(a.tobytes()).hexdigest()==str(z['checksum'])
                else:a=z['rgb']
                assert 0<=a.min() and a.max()<=1020
                self.bank[offsets[b]:offsets[b+1]].numpy()[:]=a
                return z['post_diff']
        with ThreadPoolExecutor(6) as pool:
            for b,err in enumerate(pool.map(unpack,enumerate(plan['batches']))):
                total[0]+=err[:,0].sum();total[1]=max(total[1],err[:,1].max());total[2]+=err[:,2].sum()
                if b%60==0:print('verified detail shards',b+1,flush=True)
        self.metadata['post_diff']=total.tolist()
        print('post component differences',total,flush=True)
    def fetch(self,idx):
        return self.bank.index_select(0,idx.cpu()).cuda().float()/1020.

def run(root,name,epochs):
    stable=root/'temporal119'
    assert digest(stable/'catch.pt')==FROZEN and epochs>0
    recipe=Experiment(name)
    train(root/name,epochs,False,model_factory=recipe.model,initial_dir=stable,experiment=recipe)
    assert digest(stable/'catch.pt')==FROZEN
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
