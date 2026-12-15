"""Causal fusion, shared initialization, standalone export and novel MuJoCo trials."""
from tests.test_alignment118 import check_loaded_policy,out as reference,read,torch,Aligned
from train119 import Temporal,TemporalFusion
from verify119 import closed,standalone

out=reference.parent/'temporal119'

def test_causal_and_ordered():
    torch.manual_seed(17)
    fusion=TemporalFusion().eval()
    assert len(fusion.blocks)==4 and fusion.position.shape==(1,8,256)
    s=torch.randn(2,8,40,requires_grad=True)
    crop=torch.randn(2,8,40,requires_grad=True)
    h=torch.randn(2,128)
    seq=fusion.sequence(s,crop)
    later=s.detach().clone()
    later[:,4:]+=3.
    changed=fusion.sequence(later,crop)
    torch.testing.assert_close(seq[:,:4],changed[:,:4],atol=1e-6,rtol=0)
    assert not torch.allclose(seq[:,-1],changed[:,-1])
    order=[6,5,4,3,2,1,0,7]
    y=fusion(h,s,crop)
    assert not torch.allclose(y,fusion(h,s[:,order],crop[:,order]))
    y[:,0].sum().backward()
    for t in (s,crop):
        assert (t.grad.abs().amax(-1)>0).all()
    for block in fusion.blocks:
        assert (block.qkv.weight.grad.view(3,8,32,256).abs().sum((2,3))>0).all()

def test_matching_initialization():
    torch.manual_seed(1181215)
    old=Aligned().state_dict()
    torch.manual_seed(1181215)
    new=Temporal().state_dict()
    shared=lambda st:{k:v for k,v in st.items() if not k.startswith('fuse.')}
    torch.testing.assert_close(shared(old),shared(new),atol=0,rtol=0)

def test_standalone(tmp_path):
    info=read(out/'fit.json')
    assert (info['train_windows'],info['validation_windows'],info['epochs'],info['seed'])==(156916,7774,12,1181215)
    assert info['architecture']=='Temporal' and info['parameters']==sum(p.numel() for p in Temporal().parameters())
    assert len(info['history'])==13 and abs(info['history'][0]['action']-.371094346)<1e-6
    check_loaded_policy(tmp_path,out,Temporal,'af8f5cd72a458f78814431a69a34888e9572afe0cdabe2408b45d13aeee5a2a1')
    standalone(out)

def test_fresh_closed_loop():
    closed(out)

def test_freeze_and_reload():
    from train119 import continue_from_release
    from predict114 import Catch
    import pytest
    with pytest.raises(FileExistsError):continue_from_release(out,1)
    model=Temporal()
    model.load_state_dict(Catch(out/'catch.pt').model.state_dict(),strict=True)

def test_published_comparison():
    from metrics119 import report
    data=read(out/'metrics.json')
    cpu=read(out/'cpu.json')
    assert (data['old']['wins'],data['old']['eligible'])==(54,194)
    for label,folder in [('new',out)]:
        item=data[label]
        assert report(folder,cpu[folder.name])==item
        counts=read(folder/'results.json')['summary']
        assert item['eligible']==counts['eligible'] and item['wins']==counts['won']
        assert item['unscored']==counts['unscored'] and item['other']==counts['other_success']
        assert item['cpu']['calls']==150 and 0<item['cpu']['median_ms']<=item['cpu']['p95_ms']
    value,low,high=data['difference_pp']
    assert low<value<high and abs(value-(data['new']['rate']-data['old']['rate'])*100)<1e-8

def test_replay_timelines():
    import csv
    from train118 import digest
    rows=read(out/'results.json')['rows']
    live,slow=read(out/'movies.json')
    assert live['ids']==list(range(9))
    assert len(slow['ids'])==5 and len(set(slow['ids']))==5
    for i in slow['ids']:assert rows[i]['eligible']
    for i in slow['ids'][:3]:assert rows[i]['model']['stable']
    lost=rows[slow['ids'][3]]['model']
    assert lost['active'] and not lost['stable'] and not rows[slow['ids'][4]]['model']['caught']
    for movie,lead in [(live,70),(slow,30)]:
        path=out/movie['name']
        assert digest(path)==movie['sha']
        with path.with_suffix('.csv').open(encoding='utf-8-sig',newline='') as f:
            table=list(csv.reader(f))[1:]
        assert [int(line[0]) for line in table]==movie['ids']
        cursor=0
        for line in table:
            assert round(float(line[1])*50)==cursor and round(float(line[3])*50)==cursor+lead
            assert bool(int(line[5]))==rows[int(line[0])]['eligible']
            cursor=round(float(line[2])*50)
        assert movie['frames']==cursor and movie['duration']==cursor/50
