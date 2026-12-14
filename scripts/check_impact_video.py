"""Check physical outcomes, actual contact frames and complete video decoding."""
import sys,json
from pathlib import Path
import numpy as np
import imageio.v2 as io
from PIL import Image
from render_impact_retry import verify

p=Path(sys.argv[1])
z,events,a,q=verify(p)
t=np.load(p/'timeline.npy')
assert len(events)==5 and np.all(np.diff(t)>=0) and t[-1]==len(q)-1
assert np.all(np.isin(np.arange(9,len(q),10),t))
marks=[];outcomes=[]
for j,x in enumerate(events):
    start=x['frame']*10
    hits=np.flatnonzero(a[start:x['end']*10,4])
    k=start+(int(hits[0]) if len(hits) else 0)
    frame=int(np.searchsorted(t,k))
    marks.append(frame)
    end=events[j+1]['frame'] if j+1<len(events) else len(z['q'])
    if x['ground']:
        assert 'Lift' in z['stage'][x['end']:end] and z['bil'][end-1] and z['obj'][end-1,2]>.3
    outcomes.append(dict(seconds=frame/50,hit=x['hit'],free=x['free'],ground=x['ground'],held=x['held']))
    if a.shape[1]>=8:
        assert len(hits) and k>=251
        speed=np.linalg.norm(np.diff(a[:,5:8],axis=0),axis=1)/.002
        pre=speed[k-251:k-1]
        assert pre.min()>.02 and speed[k-1]>.02
        outcomes[-1].update(hit_speed=float(speed[k-1]),min_previous_half_second=float(pre.min()),
                            speed_100ms_after=float(speed[k+49]))
sheet=Image.new('RGB',(768,648))
with io.get_reader(p/'impact.mp4') as reader:
    assert reader.get_meta_data()['fps']==50
    for i,f in enumerate(reader):
        if i in marks:
            j=marks.index(i)
            sheet.paste(Image.fromarray(f).resize((384,216)),(j%2*384,j//2*216))
assert i+1==len(t)
sheet.save(p/'contacts.jpg')
result=dict(seconds=len(t)/50,frames=len(t),physics_steps=len(a),events=outcomes)
(p/'verified.json').write_text(json.dumps(result,indent=2))
print(result)
