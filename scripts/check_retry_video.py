"""Replay acceptance for the recorded five-release demonstration."""
from pathlib import Path
import sys,json,hashlib
from render_retry import verify
import numpy as np,imageio.v2 as io
from PIL import Image
p=Path(sys.argv[1]);z,e=verify(p)
t=np.load(p/'timeline.npy')
assert np.array_equal(np.unique(t),np.arange(len(z['q']))) and np.all(np.diff(t)>=0)
assert [x['held'] for x in e]==[True,True,True,False,True]
assert np.any(z['ground'][:100])
times=[float(np.searchsorted(t,x['frame'])/50) for x in e]
wanted=[0]+[int(v*50)+35 for v in times]+[int(np.searchsorted(t,3000)),len(t)-1]
sheet=Image.new('RGB',(1152,648))
with io.get_reader(p/'retry.mp4') as reader:
    assert reader.get_meta_data()['fps']==50
    for i,f in enumerate(reader):
        assert f.shape==(648,1152,3)
        if i in wanted:
            k=wanted.index(i);sheet.paste(Image.fromarray(f).resize((384,216)),(k%3*384,k//3*216))
assert i+1==len(t)
sheet.save(p/'preview.jpg')
r=dict(duration=len(t)/50,release_video_seconds=times,frames=len(t),physics_samples=len(t)*0+len(z['q'])*10,sha256=hashlib.sha256((p/'retry.mp4').read_bytes()).hexdigest())
(p/'verified.json').write_text(json.dumps(r,indent=2));print(r)
