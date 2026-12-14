from pathlib import Path
import numpy as np,json
from PIL import Image
root=Path('results');out=root/'diag56';rows=[]
for i in range(231):
    with np.load(out/f'{i}.npz') as z:name=str(z['name']);a=z['rows']
    with np.load(root/name) as z:h=z['proprio'][:,-1]
    for j,(v,t) in enumerate(zip(h,a)):
        uv=v[48:50]*512-.5;gt=t[6:8]
        rows.append(dict(name=name,j=j,visible=bool(v[53]),uv=uv.tolist(),gt=gt.tolist(),err=float(np.linalg.norm(uv-gt)),area=float(v[52]*512**2)))
bad=sorted([r for r in rows if r['visible'] and r['err']>50],key=lambda r:-r['err'])
print(len(bad),sum(r['j']<3 for r in bad),len(set(r['name'] for r in bad)),sum(r['err']>128 for r in bad))
for r in bad[:2]:print(r)
(out/'outliers.json').write_text(json.dumps(bad,indent=2))
with np.load(root/bad[0]['name']) as z:Image.fromarray(z['images'][bad[0]['j'],-1]).resize((768,384)).save(out/'worst.png')
