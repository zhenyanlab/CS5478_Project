from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose56 import mask
from state56 import truth,points
import numpy as np,torch,mujoco,pytest
from types import SimpleNamespace

def test_no_privileged_leak():
    x=torch.randn(3,614)
    y=x.clone();y[:,-6:]+=100
    assert torch.equal(mask(x,'vision'),mask(y,'vision'))
    y=x.clone();y[:,:128]+=50;y[:,128:-6].reshape(3,8,60)[:,:,48:]+=100
    assert torch.equal(mask(x,'state'),mask(y,'state'))
    assert torch.equal(mask(x,'plus'),x) and torch.equal(mask(x,'wide'),x)
    assert not torch.equal(mask(x,'vision'),x)
    with pytest.raises(ValueError):mask(x,'unknown')

def test_grasp_rotation_and_no_mutation():
    m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".02"/></body><body pos=".2 .1 .5"><freejoint/><geom type="sphere" size=".02"/></body></worldbody></mujoco>')
    d=mujoco.MjData(m);d.qvel[:]=[.1,.2,.3,0,2,0,.3,.1,-.2,0,0,0]
    before=d.xpos.copy()
    s=SimpleNamespace(model=m,data=d,ids=SimpleNamespace(hand_body=1,object_body=2))
    a=truth(s)
    np.testing.assert_array_equal(d.xpos,before)
    np.testing.assert_allclose(a[:3],[.2,.1,.397])
    np.testing.assert_allclose(a[3:],[.2-.206,-.1,-.5],atol=1e-10)
    mujoco.mj_integratePos(m,d.qpos,d.qvel,1e-6)
    mujoco.mj_fwdPosition(m,d)
    h,o=points(d,1,2)
    np.testing.assert_allclose((o-h-a[:3])/1e-6,a[3:],atol=1e-6)
