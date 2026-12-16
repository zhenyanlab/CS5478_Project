"""Angle sign, coordinate frame, original timestamps and action channel isolation."""
from tests.experiment_inputs import requires_archive, requires_panda
from pathlib import Path
import csv,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from turn137 import ROOT,OUT,PLANS,read,np,digest,steer,compensate,study,mp,st,summarize,W_MAX,_integrate_rot

def test_direction_and_sign():
    axis=np.array([0.,.3,np.sqrt(.91)])
    R=np.eye(3)
    u=steer(axis,np.zeros(3),R,np.zeros(3),.06)
    np.testing.assert_allclose(u,steer(-axis,np.zeros(3),R,np.zeros(3),.06))
    assert np.linalg.norm(u)<=.25+1e-8
    turned=_integrate_rot(R,u*W_MAX,.06)
    assert abs(turned[:,1]@axis)<abs(axis[1])

def test_tcp_compensation():
    old=np.zeros(7);old[-1]=-1
    new=old.copy();new[3]=.15
    out=compensate(np.eye(3),np.eye(3),old,new)
    np.testing.assert_allclose(out[:3]+np.cross(W_MAX*new[3:6],[0,0,.103]),0.,atol=1.e-8)
    np.testing.assert_array_equal(out[3:],new[3:])

@requires_archive("scratch137")
def test_control_records():
    d=read(OUT/'turn.json');raw=read(ROOT/'results.json')
    assert d['source']==digest(ROOT/'results.json')
    assert d['summary']==summarize(d['cases'])
    assert len(d['cases'])==60 and d['summary'][0]['stable']==23
    for x in d['cases']:
        i=x['index']
        with np.load(ROOT/'eval'/raw['run']/f'{i}.npz') as f:old=f['model_actions']
        np.testing.assert_array_equal(old,x['rows'][0]['commands'])
        assert x['rows'][0]['loss']==raw['rows'][i]['model']['first_loss_ms']
        for (ms,adjust),v in zip(PLANS,x['rows'],strict=True):
            u=np.array(v['commands'])
            assert np.max(abs(u))<=1 and np.max(np.linalg.norm(u[:,3:6],axis=1))<.55001
            np.testing.assert_array_equal(old[:,6],u[:,6])
            np.testing.assert_array_equal(old[old[:,6]>0],u[old[:,6]>0])
            if not adjust:np.testing.assert_array_equal(old[:,:3],u[:,:3])
    with (OUT/'turn.csv').open(encoding='utf-8-sig') as f:assert len(list(csv.reader(f)))==301

@requires_archive("scratch137")
@requires_panda
def test_real_physics():
    d=read(OUT/'turn.json');raw=read(ROOT/'results.json')
    st.init(mp.Lock())
    x=d['cases'][0]
    assert study((ROOT/'eval'/raw['run'],raw['rows'][x['index']]))==x
