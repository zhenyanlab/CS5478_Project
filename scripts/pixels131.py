"""Rerender eight contiguous camera frames on each archive's original rendering host."""
import sys,hashlib,csv,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'rl130'),str(here.parent/'forecast115'),str(here.parent/'fine120/probe')]
import native123 as r
import numpy as np
from PIL import Image

def check(root,side,repeat=False):
    r.init(root,r.mp.Lock())
    dest=root/'audit131'/(side+('-repeat.csv' if repeat else '-pixels.csv'))
    plan=json.loads((root/'forecast115/plan.json').read_bytes())
    rows=[]
    try:
        for k,where,_ in plan['batches']:
            if where!=side:continue
            src=root/('wrist114' if k<115001 else 'forecast115')
            i=int(np.random.default_rng([k,131]).integers(25))
            with np.load(src/'raw'/f'{k+i}.npz') as raw:
                q=np.vstack([raw['hist'][-71:-1:10],raw['chase']])[-8:]
                assert len(q)==8 and np.array_equal(raw['chase'][0],raw['hist'][-1])
            with np.load(root/'forecast115/prepared'/f'{k}.npz') as d:
                n=d['audit'][:,1].astype(int)
                start=int(sum(n[:i]+17)+n[i]-1)
                centers=r.xy(d['obs'][start:start+8])
            with np.load(root/'native123'/f'{k}.npz') as z:
                low,hi=[z[key][:start+8].cumsum(0,dtype=np.uint8)[-8:] for key in ('low','tile')]
                assert int(z['ids'][i])==109000000+k+i
                np.testing.assert_array_equal(centers,z['centers'][start:start+8])
                if repeat:
                    # Check the initial render in every original worker batch, separately.
                    with np.load(src/'raw'/f'{k}.npz') as raw:first=raw['hist'][-71]
                    if not rows:
                        for _ in range(2):r.render(q[0])
                    x,y=z['centers'][0]
                    im=r.render(first)
                    diff=compare(im,x,y,z['low'][0],z['tile'][0])
                    rows.append([109000000+k,-140,*diff,'batch_start',-1])
            for j,state in enumerate(q):
                image=r.render(state)
                x,y=centers[j]
                a=np.asarray(Image.fromarray(image).reduce(16));b=image[y-48:y+48,x-48:x+48]
                if repeat:
                    combined=np.concatenate([a.ravel(),b.ravel()]).astype(int)
                    dist=np.abs(combined-np.c_[low.reshape(8,-1),hi.reshape(8,-1)]).sum(1)
                    nearest=int(np.argmin(dist))
                    rows.append([109000000+k+i,20*(n[i]-8+j),*compare(image,x,y,low[j],hi[j]),'window',nearest-j])
                    continue
                rows.append([109000000+k+i,20*(n[i]-8+j),int((a!=low[j]).sum()),int((b!=hi[j]).sum()),
                             hashlib.sha256(state.tobytes()).hexdigest()])
            if len(rows)%320==0:print(side,len(rows),flush=True)
    finally:
        r.ctx[1].close()
    with dest.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id','ms','global_diff','tile_diff']+(['max','sum','kind','nearest_offset'] if repeat else ['state']));writer.writerows(rows)
    print('frames',len(rows),'nonidentical',sum(bool(x[2] or x[3]) for x in rows),flush=True)
def compare(image,x,y,low,hi):
    a=abs(np.asarray(Image.fromarray(image).reduce(16)).astype(int)-low)
    b=abs(image[y-48:y+48,x-48:x+48].astype(int)-hi)
    return np.count_nonzero(a),np.count_nonzero(b),max(a.max(),b.max()),a.sum()+b.sum()
if __name__=='__main__':check(Path(sys.argv[1]),sys.argv[2],'--repeat' in sys.argv)
