"""Unit masking, real checkpoint, and recorded 512-trial ablation regression tests."""
import sys
from pathlib import Path
import pytest

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
from eval_black119 import NoPixels, Catch, torch, np
from check_black119 import run,check_gate,read,sha

src=root/'results/heavy61_delivery/temporal119'
out=src/'black-screen'


def test_mask_at_model_boundary():
    raw=torch.full((1,8,256,256,3),123,dtype=torch.uint8)
    state=torch.arange(8*54).reshape(1,8,54).float()
    tick=torch.tensor([0])
    def spy(rgb,robot,step):
        assert not rgb.numpy().any() and state is robot and step is tick
        return 'ok'
    wrapper=NoPixels(spy)
    assert wrapper(raw,state,tick)=='ok' and raw.numpy().min()==123
    assert wrapper.log==[(0,123,0)]
    with pytest.raises(ValueError):wrapper(raw,state,tick)
    with pytest.raises(RuntimeError):wrapper(torch.zeros_like(raw),state,tick+1)


def test_real_policy_does_not_see_image_changes():
    torch.set_num_threads(1)
    net=Catch(src/'catch.pt')
    with np.load(src/'example.npz') as z:
        im=z['rgb'][0];state=z['state'][0]
    expected=net(np.zeros_like(im),state,0)
    full=net(im,state,0)
    net.model=NoPixels(net.model)
    for inp in [im,255-im]:
        net.model.log.clear();net.model.states.clear()
        np.testing.assert_allclose(net(inp,state,0),expected,rtol=0,atol=2e-5)
    assert not np.allclose(full,expected,atol=1e-3)


@pytest.mark.skipif(not (out/'audit/replay.json').is_file(),reason='Requires local blind evaluation')
def test_live_trials():
    data=run(out)
    assert data['normal']['won']==63 and data['normal']['eligible']==205
    assert data['black']['n']==512 and data['black']['forwards']>=512
    assert data['black']['zero_frames']==8*data['black']['forwards']
    assert data['black']['counts'].get('stable',0)==data['black']['won']
    batch=read(out/'results.json')
    with np.load(out/'eval'/batch['run']/'0.npz') as z:
        broken=dict(z);broken['rgb_audit'][0,2]=1
        with pytest.raises(AssertionError):check_gate(broken)
    if (out/'movie.json').exists():
        film=read(out/'movie.json')
        assert film['sha']==sha(out/'examples.mp4')
        examples=[batch['rows'][item['index']] for item in film['examples']]
        assert all(r['eligible'] for r in examples)
        miss,lost,win=[r['model'] for r in examples]
        assert not miss['caught'] and lost['active'] and not lost['stable'] and win['stable']
