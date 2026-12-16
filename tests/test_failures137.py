"""All V137 trial counts and diagnostic-only replay assertions."""
from tests.experiment_inputs import requires_archive, requires_panda
import sys,csv,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from failures137 import ROOT,OUT,read,digest,mp,st,np,case,mix
from retry_audit137 import first_clear,case as retry
from report_failures137 import classify
from collections import Counter

@requires_archive("scratch137")
def test_summary_and_evidence():
    raw=read(ROOT/'results.json')
    assert read(ROOT/'checked.json')['source']==digest(ROOT/'results.json')
    totals=[Counter(),Counter(),Counter()]
    for r in raw['rows']:
        with np.load(ROOT/'eval'/raw['run']/f"{r['index']}.npz") as z:
            kind,duration=classify(r,z['model_hold'] if r['model']['active'] else None)
            if kind=='detached':assert duration=={47:12,247:22}[r['index']]
            if kind=='ground':assert duration>=2
            for k in (0,1 if r['eligible'] else 2):totals[k][kind]+=1
    assert totals==read(OUT/'counts.json')
    assert totals[1]==dict(stable=23,miss=16,invalid=27,interrupted=14,ground=23)
    assert sum(totals[0].values())==256 and totals[0]['ground']==34
    for file,n in [('all256',256),('diagnosis',103),('replacement',103)]:
        with (OUT/f'{file}.csv').open(encoding='utf-8-sig') as f:rows=list(csv.reader(f))[1:]
        assert len({r[0] for r in rows})==len(rows)==n
    links=re.findall(r'\]\(([^)]+)\)',(OUT/'report.md').read_text('utf8'))
    # This run's own log is only flushed after pytest completes.
    assert len(links)==7 and all((OUT/path).is_file() for path in links if path!='tests.log')

def test_action_isolation():
    x=np.zeros((12,7));y=np.ones((60,7))
    assert (mix(x,y,'move_jaw')==[1,1,1,0,0,0,1]).all()
    assert (mix(x,y,'turn')==[0,0,0,1,1,1,0]).all()
    assert mix(x,y,'first20').sum()==7 and mix(x,y,'first40').sum()==14
    assert not x.any() and y.all()

def test_no_cherry_picking_later_pinch():
    # Bilateral contact at 2 ms is invalid. A clear 20 ms interval follows.
    a=np.zeros((550,4),int);a[1,0]=a[1,3]=1
    a[12:,0]=a[12:,3]=1;a[14,3]=0
    u=np.zeros((4,7));u[:,6]=[-1,1,1,1]
    width=np.arange(550,dtype=float);gaps=np.zeros(550);gaps[5]=1.
    _,f=first_clear(a,gaps,width,u,1)
    assert f['ms']==24 and f['loss']==4 and not f['stable']
    assert first_clear(a,gaps*.99,width,u,1)[1] is None
    a[2,0]=1
    assert first_clear(a,gaps,width,u,1)[1] is None
    a[2,0]=0;a[14,3]=1;a[512,3]=0
    assert first_clear(a,gaps,width,u,1)[1]['loss']==1000

@requires_archive("scratch137")
def test_paired_results():
    d=read(OUT/'replay.json')
    assert d['source']==digest(ROOT/'results.json')
    rows=[r['branches'] for r in d['cases']]
    assert len(rows)==103 and all(r['expert']['kind']=='stable' for r in rows)
    wins=lambda r,k:r[k]['kind']=='stable'
    assert sum(wins(r,'original') for r in rows)==23
    rescued=[r for r in rows if wins(r,'move_jaw') and not wins(r,'original')]
    assert len(rescued)==26 and sum(wins(r,'original') and not wins(r,'move_jaw') for r in rows)==12
    assert sum(not wins(r,'move') and not wins(r,'jaw') for r in rescued)==18
    later=read(OUT/'retry.json')
    assert len(later)==27 and sum(bool(x['found']) for x in later)==11
    assert [x['index'] for x in later if x['found'] and x['found']['stable']]==[7,79,111,119,126,148,175]

@requires_archive("scratch137")
@requires_panda
def test_actual_mujoco_replay():
    raw=read(ROOT/'results.json')
    src=ROOT/'eval'/raw['run']
    st.init(mp.Lock())
    for i in (0,4,7,11,15):
        assert case((src,raw['rows'][i]))==next(r for r in read(OUT/'replay.json')['cases'] if r['index']==i)
    for i in (7,22,111):
        assert retry((src,raw['rows'][i]))==next(r for r in read(OUT/'retry.json') if r['index']==i)
