import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pytest,numpy as np
from moving_dataset import st,fork

def test_stronger_ball_isolated_and_direction_preserved():
    s=st.make_cylinder_sim()[0];a=fork(s);b=fork(s)
    spec=dict(speed=12.,approach='lateral',offset=.004,z_off=-.02)
    old=st.launch_ball(a,**spec)
    new=st.launch_ball(b,**spec,ball_mass_kg=.08,velocity_scale=1.15)
    np.testing.assert_allclose(new['v0'],np.array(old['v0'])*1.15)
    np.testing.assert_allclose(new['p_launch'],old['p_launch'])
    assert s.model.body_mass[s.ball_body]==pytest.approx(.05)
    assert b.model.body_mass[b.ball_body]==pytest.approx(.08)
    np.testing.assert_allclose(b.model.body_inertia[b.ball_body],1.6*s.model.body_inertia[s.ball_body])
    np.testing.assert_allclose(a.data.qpos,b.data.qpos)
    for args in [dict(ball_mass_kg=-1),dict(velocity_scale=np.nan)]:
        with pytest.raises(ValueError):st.launch_ball(s,**spec,**args)
