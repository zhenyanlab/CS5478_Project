"""Eight frame-level tokens, causal self attention, one exported policy."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train118 import Aligned,train,nn,torch,F

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(256)
        self.qkv=nn.Linear(256,3*256)
        self.out=nn.Linear(256,256)
        self.ffn=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,512),nn.GELU(),nn.Linear(512,256))

    def forward(self,x):
        q,k,v=self.qkv(self.norm(x)).reshape(-1,8,3,8,32).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(z.transpose(1,2).reshape(-1,8,256))
        return x+self.ffn(x)

class TemporalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(80,256)
        self.position=nn.Parameter(torch.randn(1,8,256)*.10)
        self.blocks=nn.Sequential(*(Block() for _ in range(4)))
        self.readout=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256))
        self.context=nn.Linear(128,256)
        self.mix=nn.Sequential(nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128),nn.LayerNorm(128),nn.SiLU())

    def sequence(self,s,crop):
        return self.blocks(self.input(torch.cat([s,crop],-1))+self.position)

    def forward(self,h,s,crop):
        last=self.sequence(s,crop)[:,-1]
        return self.mix(self.readout(last)+self.context(h))

class Temporal(Aligned):
    def __init__(self):
        super().__init__()
        # Preserve the reference initialization and RNG state for the shared modules.
        with torch.random.fork_rng(devices=[]):
            self.fuse=TemporalFusion()
    def combine(self,h,s,crop):
        return self.fuse(h,s,crop)

def continue_from_release(out,epochs,pilot=False):
    stable=out.parent/'temporal119'
    if out.resolve()==stable.resolve():
        raise FileExistsError('V119 is frozen. Supply a new sibling directory.')
    train(out,epochs,pilot,model_factory=Temporal,initial_dir=stable)

if __name__=='__main__':
    continue_from_release(Path(sys.argv[1]),int(sys.argv[2]),'--pilot' in sys.argv)
