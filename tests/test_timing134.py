"""Reproduce the delayed-close counterfactual, masking and selected auxiliary output."""
from tests.experiment_inputs import requires_archive, requires_panda
from pathlib import Path
import sys,pytest,multiprocessing as mp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train134 import aligned,conditional_loss,torch,np
from label134 import init,label,schedule,stable
from check134 import ROOT,read,load_labels,audit_labels

def test_schedule_keeps_previous_attempt_and_masks_contact():
    jaw=(1,-1,1,-1,-1,1)
    assert schedule(jaw,3,2)==jaw
    assert schedule(jaw,2,3)==(1,-1,-1,-1,-1,1)
    assert schedule(jaw,3,1)==(1,-1,1,-1,1,1)
    assert schedule(jaw,3,3) is None
    assert schedule(jaw,5,1) is None
    with pytest.raises(AssertionError):schedule(jaw,0,0)

def test_masked_lead_gradient():
    y=torch.tensor([[1.,0.,-1.],[-1.,-1.,-1.]])
    z=torch.zeros_like(y,requires_grad=True)
    loss=conditional_loss(z,y)
    assert loss.item()==pytest.approx(np.log(2))
    loss.backward()
    torch.testing.assert_close(z.grad,torch.tensor([[-.25,.25,0.],[0.,0.,0.]]))
    assert conditional_loss(z[1:],y[1:]).item()==0
    # Backpropagation through the new head independently of the existing alignment loss.
    x=torch.ones(2,128,requires_grad=True)
    w=torch.arange(384.).view(3,128)*1.e-5
    conditional_loss(x@w.T,y).backward()
    assert x.grad[0].abs().sum()>0 and not x.grad[1].any()

def test_contact_boundary_and_corrupted_rows():
    meta=np.array([[1,0,60],[1,1,40],[1,2,20]])
    y=np.array([[0,1,-1],[1,-1,-1],[-1,-1,-1]])
    rows=np.c_[meta,y]
    np.testing.assert_array_equal(aligned(rows[::-1],meta),y)
    for bad in (rows[:-1],rows[[0,0,2]],rows.copy()):
        if np.array_equal(bad,rows):bad[0,-1]=0
        with pytest.raises(AssertionError):aligned(bad,meta)

def test_last_2ms_are_required():
    held=np.tile([1,0,0,1],(502,1))
    held[501,3]=0
    assert stable(held)
    held[500,1]=1
    assert not stable(held)
    held[500,1]=held[500,3]=0
    assert not stable(held)

@requires_archive("labels134")
@requires_panda
def test_real_mujoco_replay_and_multiple_correct_delays():
    init(mp.Lock())
    for i,expected in [(114001,[0,0,0]),(114028,[1,1,1])]:
        ident=109000000+i
        with np.load(ROOT/'wrist114/raw'/f'{i}.npz') as f:rows,audit=label(dict(f),ident)
        assert rows[0][3:]==expected
        if i==114001:assert rows[1][3:]==[0,0,1]
        k=i-(i-1)%25
        with np.load(ROOT/'labels134/local'/f'{k}.npz') as f:
            for name,truth in [('rows',rows),('audit',audit)]:
                a=f[name]
                np.testing.assert_array_equal(a[a[:,0]==ident],truth)

@requires_archive("labels134")
def test_all_training_labels():
    stats=audit_labels(*load_labels())
    assert stats['original']==10500 and stats['successful']>10500
    assert stats['train']['counts']==[46916,36916,27031]
    assert stats['validation']['counts']==[2274,1774,1281]
    assert (stats['train']['expert20'],stats['train']['failed_if_held'])==(3863,2285)
    assert stats['validation']['start20']==103
    assert min(stats['train']['full_hist'])>0

@requires_archive("labels134")
def test_selected_epoch_and_no_validation_leak():
    meta,jaw,valid,y,a=load_labels()
    info=read(ROOT/'lead134/fit.json')
    with np.load(ROOT/'lead134/timing.npz') as f:
        np.testing.assert_array_equal(f['meta'],meta[valid])
        np.testing.assert_array_equal(f['target'],y[valid])
        np.testing.assert_allclose(f['prior'],(y[~valid]==1).sum(0)/(y[~valid]>=0).sum(0))
        assert f['prob'].shape==(2774,3) and np.isfinite(f['prob']).all()
        for j,h in enumerate((20,40,60)):
            ok=f['target'][:,j]>=0
            actual=((f['prob'][ok,j]-f['target'][ok,j])**2).mean()
            assert actual==pytest.approx(info['history'][info['best']][f'brier{h}'],abs=1.e-6)
