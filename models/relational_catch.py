"""Whole-frame temporal perception with explicit object relations and a five-command output."""
import torch
from torch import nn
import torch.nn.functional as F


class RelationalCatch(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        if width not in (128,256):
            raise ValueError("Supported widths are 128 and 256")
        self.width=width
        self.image=nn.Linear(256*256*3,width)
        self.robot=nn.Linear(54,width)
        self.position=nn.Parameter(torch.randn(1,8,width)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(
            width,width//32,width*4,dropout=0.,batch_first=True),4 if width==128 else 6,
            enable_nested_tensor=False)
        self.geometry=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,16))
        self.policy=nn.Sequential(nn.Linear(width+54+16,width),nn.GELU(),nn.Linear(width,20))
        self.register_buffer("background",torch.zeros(256,256,3))
        self.register_buffer("robot_mean",torch.zeros(54))
        self.register_buffer("robot_scale",torch.ones(54))

    def encode(self, images, robot):
        if tuple(images.shape[1:])!=(8,256,256,3) or tuple(robot.shape[1:])!=(8,54):
            raise ValueError("Expected eight whole frames and synchronized robot measurements")
        numeric=((robot-self.robot_mean)/self.robot_scale).clamp(-10,10)
        pixels=(images.float()/255.-self.background).flatten(2)
        hidden=self.encoder(self.image(pixels)+self.robot(numeric)+self.position)[:,-1]
        return hidden,numeric[:,-1]

    def from_features(self, hidden, numeric, geometry):
        confidence=geometry[:,15:16].sigmoid()
        relation=torch.cat([geometry[:,:6],geometry[:,6:12]*confidence,
                            F.normalize(geometry[:,12:15],dim=1),confidence],dim=1)
        plan=self.policy(torch.cat([hidden,numeric,relation],dim=1)).reshape(-1,5,4)
        return plan,geometry

    def forward(self, images, robot):
        hidden,numeric=self.encode(images,robot)
        return self.from_features(hidden,numeric,self.geometry(hidden))


class MotionCatch(RelationalCatch):
    """Locate the cylinder in each frame and expose its measured motion to both heads."""
    def __init__(self,width=256):
        super().__init__(width)
        self.detector=nn.Sequential(nn.Conv2d(3,16,1),nn.GELU(),nn.Conv2d(16,1,1))
        axis=torch.arange(64,dtype=torch.float32)*4+1.5
        yy,xx=torch.meshgrid(axis,axis,indexing="ij")
        self.register_buffer("grid",torch.stack((xx,yy),-1).reshape(-1,2))
        self.motion_geometry=nn.Linear(6,16,bias=False)
        self.motion_action=nn.Linear(6,20,bias=False)
        nn.init.zeros_(self.motion_geometry.weight)
        nn.init.zeros_(self.motion_action.weight)

    def locate(self,images):
        b,t,h,w,c=images.shape
        x=images.reshape(b*t,h,w,c).permute(0,3,1,2).float()/255.
        logits=self.detector(F.avg_pool2d(x,4)).reshape(b,t,-1).float()
        with torch.autocast(device_type=images.device.type,enabled=False):
            uv=logits.softmax(-1)@self.grid
        return logits,uv

    def with_motion(self,images,robot):
        logits,uv=self.locate(images)
        last=uv[:,-1]
        motion=torch.cat([(last-127.5)/64,(last-uv[:,-2])/4,(last-uv[:,-3])/8],dim=-1)
        hidden,numeric=self.encode(images,robot)
        geom=self.geometry(hidden)+self.motion_geometry(motion)
        plan,_=self.from_features(hidden,numeric,geom)
        return plan+self.motion_action(motion).reshape(-1,5,4),geom,logits,uv

    def forward(self,images,robot):
        plan,geom,_,_=self.with_motion(images,robot)
        return plan,geom


def geometry_target(physical):
    grip,grip_velocity=physical[:,:3],physical[:,3:6]
    return torch.cat([(physical[:,6:9]-grip)/.10,(physical[:,9:12]-grip_velocity)/1.,
                      (physical[:,12:15]-grip)/.40,(physical[:,15:18]-grip_velocity)/5.,
                      physical[:,18:21]],dim=1)


def perception_loss(prediction,physical,red_in_view):
    truth=geometry_target(physical)
    cylinder=F.smooth_l1_loss(prediction[:,:6],truth[:,:6],beta=.25)
    red_loss=F.smooth_l1_loss(prediction[:,6:12],truth[:,6:12],beta=.25,reduction="none").mean(1)
    red=(red_loss*red_in_view).sum()/red_in_view.sum().clamp_min(1)
    alignment=(F.normalize(prediction[:,12:15],dim=1)*truth[:,12:15]).sum(1).abs().clamp(max=1)
    extent=F.binary_cross_entropy_with_logits(prediction[:,15],red_in_view.float())
    return cylinder+.25*red+.2*(1-alignment).mean()+.1*extent
