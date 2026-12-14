import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np,pytest,torch
from whole57 import WholeFrame,inputs
from pixels57 import measure

def test_entire_image_one_token():
    m=WholeFrame().eval()
    assert not any(isinstance(layer,torch.nn.Conv2d) for layer in m.modules())
    x=torch.zeros(1,8,128,128,3,dtype=torch.uint8);h=torch.zeros(1,8,48)
    a=m.tokens(x,h);x[0,2,-1,-1,-1]=255;b=m.tokens(x,h)
    assert a.shape==(1,8,128)
    torch.testing.assert_close((b-a)[0,2],m.rgb.weight[:,-1])
    assert torch.equal(a[:,3:],b[:,3:])
    assert m(x,h).shape==(1,4)
    with pytest.raises(ValueError):m(x,h.new_zeros(1,8,60))

def test_discard_crop_and_color():
    z=dict(images=np.zeros((1,8,128,256,3),np.uint8),proprio=np.zeros((1,8,60)),y=np.ones((1,4)))
    z['images'][:,:,:,128:]=255;z['proprio'][:,:,48:]=1
    x,h,_=inputs(z)
    assert x.shape==(1,8,128,128,3) and h.shape==(1,8,48)
    assert not x.any() and not h.any()

def test_projected_size():
    mask=np.zeros((512,512),bool);mask[40:80,80:100]=True
    a,b=[measure(mask,n) for n in (128,256)]
    assert (a['w'],a['h'],a['area'])==(5,10,50)
    assert b['area']==4*a['area']
