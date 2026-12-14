import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pytest,torch,numpy as np
from whole58 import WholeFrame,WholeHistory256,load256

def test_one_token_256_and_checkpoint(tmp_path):
    torch.manual_seed(3);m=WholeFrame(256).eval()
    assert WholeHistory256.size==256 and m.rgb.in_features==196608
    x=torch.zeros(1,8,256,256,3,dtype=torch.uint8);h=torch.zeros(1,8,48)
    with torch.no_grad():
        a=m.tokens(x,h);x[0,5,-1,-1,-1]=255;b=m.tokens(x,h)
        assert b.shape==(1,8,128)
        torch.testing.assert_close((b-a)[0,5],m.rgb.weight[:,-1])
        assert torch.equal(a[:,:5],b[:,:5])
        with pytest.raises(ValueError):m(x[:,:,:128,:128],h)
        expected=m(x,h)[0].numpy().clip(-1,1);expected[3]=1 if expected[3]>=0 else -1
    path=tmp_path/'model.pt';torch.save(dict(version='whole58',model=m.state_dict()),path)
    actual=load256(path)(dict(images=x[0].numpy(),proprio=h[0].numpy()))
    np.testing.assert_allclose(actual,expected,atol=1e-6)
    load256.cache_clear()

