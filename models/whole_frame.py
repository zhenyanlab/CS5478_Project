"""One complete RGB image per time token. No patch extraction or convolution."""
import torch
from torch import nn

class WholeFrame(nn.Module):
    def __init__(self,size=128):
        super().__init__()
        if size not in (128,256):raise ValueError('Expected 128 or 256')
        self.size=size
        self.rgb=nn.Linear(size*size*3,128)
        self.robot=nn.Linear(48,128)
        self.time=nn.Parameter(torch.randn(1,8,128)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(
            128,4,512,dropout=0.,batch_first=True),4,enable_nested_tensor=False)
        self.out=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,4))
        self.register_buffer('background',torch.zeros(size,size,3))
        self.register_buffer('mean',torch.zeros(48))
        self.register_buffer('scale',torch.ones(48))

    def tokens(self,images,robot):
        if images.shape!=(len(robot),8,self.size,self.size,3) or robot.shape!=(len(images),8,48):
            raise ValueError('Expected eight complete RGB images and eight 48-D robot states')
        pixels=(images.float()/255.-self.background).flatten(2)
        return self.rgb(pixels)+self.robot(((robot-self.mean)/self.scale).clamp(-10,10))+self.time

    def forward(self,images,robot):
        return self.out(self.encoder(self.tokens(images,robot))[:,-1])
