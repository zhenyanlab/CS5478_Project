"""Verify continuous transport, ball contact and the decoded recording."""
import json,sys
from pathlib import Path
import numpy as np
import imageio.v2 as io
from PIL import Image
from render_impact_retry import verify
from impact_evidence import separation_ms

p=Path(sys.argv[1])
z,events,a,q=verify(p)
cfg=json.loads((p/'solver.json').read_text())
assert not cfg['stationary']
if cfg.get('stress'):
    controls=json.loads((p/'replay.json').read_text())['no_launch_12s_at_50Hz']
    assert len(controls)==len(events)==cfg['count']
    assert all(not c['ground'] and not c['lost_bilateral_at_control_sample'] for c in controls)
t=np.load(p/'timeline.npy')
assert np.all(np.diff(t)>=0) and np.all(np.isin(np.arange(9,len(q),10),t))
speed=np.linalg.norm(np.diff(a[:,5:8],axis=0),axis=1)/.002
marks=[];rows=[]
for j,x in enumerate(events):
    start=x['frame']*10
    k=start+int(np.flatnonzero(a[start:x['end']*10,4])[0])
    pre=speed[k-251:k-1]
    assert len(pre)==250 and pre.min()>.02 and speed[k-1]>.02
    frame=int(np.searchsorted(t,k));marks.append(frame)
    end=events[j+1]['frame'] if j+1<len(events) else len(z['q'])
    picked=bool('Lift' in z['stage'][x['end']:end] and z['bil'][end-1] and z['obj'][end-1,2]>.25)
    if cfg.get('stress'):
        trigger=x['trigger']*10
        delay=separation_ms(a,z['action'],start,k,trigger,controls[j])
        assert x['free'] and (picked if x['ground'] else x['held'])
    rows.append(dict(video_s=frame/50,hit_m_s=float(speed[k-1]),min_prior_500ms=float(pre.min()),
        after_100ms=float(speed[k+49]),detached=x['free'],ground=x['ground'],picked_again=picked))
    if cfg.get('stress'):
        rows[-1]['impact_to_policy_ms']=2*(trigger-k)
        rows[-1]['impact_to_separation_ms']=delay
sheet=Image.new('RGB',(768,216*((len(rows)+1)//2)))
with io.get_reader(p/'impact.mp4') as reader:
    assert reader.get_meta_data()['fps']==50
    for i,f in enumerate(reader):
        if i in marks:
            j=marks.index(i);sheet.paste(Image.fromarray(f).resize((384,216)),(j%2*384,j//2*216))
assert i+1==len(t)
sheet.save(p/'contacts.jpg')
result=dict(planned=cfg['count'],seconds=len(t)/50,frames=len(t),events=rows)
(p/'motion.json').write_text(json.dumps(result,indent=2))
print(result)
