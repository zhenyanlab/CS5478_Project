"""End-to-end audit of the searched catch and decoded video."""
import json,sys
from pathlib import Path
import imageio.v2 as io
import numpy as np
from PIL import Image

def check(a,actions,r):
    hit,free,t,caught=[r[k] for k in ('hit','free','trigger','caught')]
    assert hit<free<=t-10<caught
    assert a[hit,4] and a[hit-250:hit,3].all() and not a[free:t,1:3].any()
    assert np.allclose(actions[:t//10,6],1)
    assert not a[:,2].any() and a[:,8].min()>.036
    assert len(a)-caught>=6000 and a[caught:,3].all()
    assert r['no_ball_bilateral_steps']>=6000

def audit(p):
    cfg=json.loads((p/'solver.json').read_text());r=cfg['expert']
    a=np.load(p/'physics.npy');actions=np.load(p/'trace.npz')['action']
    check(a,actions,r)
    with np.load(p/'expert.npz') as z:
        n=r['examples'];j=r['trigger']//10
        whole=cfg.get('selector',{}).get('mode')=='whole256'
        assert z['images'].shape==(n,8,256 if whole else 128,256,3)
        assert z['proprio'].shape==(n,8,48 if whole else 60)
        np.testing.assert_allclose(z['y'],actions[j:j+n][:,[0,1,2,6]])
    t=np.load(p/'timeline.npy')
    assert np.all(np.diff(t)>=0) and t[-1]==len(a)-1
    marks=np.searchsorted(t,[r['hit'],r['free']+50,r['caught'],len(a)-1])
    sheet=Image.new('RGB',(960,540))
    with io.get_reader(p/'impact.mp4') as video:
        assert video.get_meta_data()['fps']==50
        for i,frame in enumerate(video):
            if i in marks:
                k=list(marks).index(i)
                sheet.paste(Image.fromarray(frame).resize((480,270)),(480*(k%2),270*(k//2)))
    assert i+1==len(t)
    sheet.save(p/'preview.jpg')
    result=dict(seconds=len(t)/50,video_marks_s=(marks/50).tolist(),free_to_catch_ms=2*(r['caught']-r['free']),**r)
    (p/'audit.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':audit(Path(sys.argv[1]))
