"""Verify each incoming batch, retain the historical bundle unchanged, then atomically publish."""
import json,io,csv,zipfile,hashlib,time,sys,os
from pathlib import Path

def table(b):
    return list(csv.reader(io.StringIO(b.decode('utf-8-sig'))))
def encode(rows):
    s=io.StringIO(newline='');csv.writer(s).writerows(rows)
    return s.getvalue().encode('utf-8-sig')
def check(v,f,c,r):
    assert len(r)==25 and len(v)>100 and v[4:8]==b'ftyp'
    assert hashlib.sha256(v).hexdigest()==r[24]
    assert float(r[5])>=20 and float(r[6])>=1 and int(r[11])==1000 and int(r[12])==501 and int(r[13])==80
    frames=table(f)[1:];cmds=table(c)[1:]
    assert len(frames)==int(r[3]) and len(frames)>=59
    assert all(len(x)==19 for x in frames) and all(len(y)==11 for y in cmds)
    offset=int(r[10])-int(r[7])
    ts=[int(x[1]) for x in frames];cs=[int(x[1]) for x in cmds]
    assert ts[0]==0 and ts[-1]==int(r[10])+1000
    assert all(0<y-x<=20 for x,y in zip(ts,ts[1:]))
    assert all(0<y-x<=20 for x,y in zip(cs,cs[1:]))
    assert all(int(y[2])==cs[j]-offset and int(y[0])==j+1 for j,y in enumerate(cmds))
    assert all(float(y[-1])>.999 for y in cmds if int(y[2])<0)
    assert [int(x[1]) for x in frames[-51:]]==list(range(int(r[10]),int(r[10])+1001,20))
    assert all(x[17]=='1' and x[15]=='0' for x in frames[-51:])
    for j,x in enumerate(frames):
        i=int(x[4])-1
        assert int(x[0])==j+1 and int(x[2])==ts[j]-offset and i>=0
        assert int(x[5])==cs[i] and x[6:14]==cmds[i][3:]
        assert 0<ts[j]-cs[i]<=20 and (i+1==len(cs) or cs[i+1]>=ts[j])
        if x[-1]:assert cs[int(x[-1])-1]==ts[j]
    if r[2].startswith('独立随机'):
        assert frames[0][17]=='1' and any(int(x[2])==int(r[4]) and int(x[16])>0 for x in frames)
        assert any(x[2]=='0' and x[14]=='0' and x[15]=='0' for x in frames)

def chunk(file,check_rows=True):
    with zipfile.ZipFile(file) as z:
        doc=json.loads(z.read('records.json'))
        assert len(doc['rows'])*3+1==len(z.namelist())
        assert len(set(z.namelist()))==len(z.namelist())
        start=int(file.stem)
        assert start<=doc['checked']<start+len(doc['rows'])
        for i,row in enumerate(doc['rows'],start):
            assert int(row[0])==109000000+i
            if check_rows:check(*[z.read(k) for k in row[20:23]],row)
        return doc

def publish(out,base,kind):
    old=base/'stable-10000.zip'
    if kind=='full':firsts=[10001,10026,*range(10038,20038,25)]
    elif kind in ('fresh','interim'):firsts=[10001,10026]
    elif kind=='base':firsts=[]
    else:raise ValueError(kind)
    include=kind!='fresh'
    count=dict(fresh=37,interim=10037,full=20037,base=10000)[kind]
    header,*hist=table((base/'index.csv').read_bytes())
    assert len(hist)==10000
    rows=hist[:] if include else []
    batches=[]
    for i in firsts:
        file=out/'chunks'/f'{i}.zip'
        data=chunk(file)
        rows.extend(data['rows']);batches.append([i,len(data['rows']),data['checked']])
    assert len(rows)==count
    for k in (0,23,24):assert len(set(r[k] for r in rows))==count
    name=f'caught-{count}'
    dest=out/(name+'.zip')
    tmp=out/(name+'.part')
    index=encode([header,*rows])
    if kind!='base':
        with zipfile.ZipFile(tmp,'w',allowZip64=True) as z:
            z.writestr('index.csv',index)
            sources=([old] if include else [])+[out/'chunks'/f'{i}.zip' for i in firsts]
            for src in sources:
                with zipfile.ZipFile(src) as s:
                    if src==old:assert table(s.read('index.csv'))[1:]==hist
                    for k in s.namelist():
                        if k not in ('index.csv','records.json'):z.writestr(k,s.read(k))
    with zipfile.ZipFile(old if kind=='base' else tmp) as z:
        assert len(z.namelist())==count*3+1==len(set(z.namelist()))
        if kind!='base':assert z.read('index.csv')==index
        for j,r in enumerate(rows,1):
            try:check(*[z.read(k) for k in r[20:23]],r)
            except Exception:
                print('invalid',r[0],flush=True);raise
            if j%2000==0:print('verified',j,flush=True)
    if kind!='base':
        tmp.replace(dest)
        (out/(name+'-index.csv')).write_bytes(index)
        (out/(name+'-checks.csv')).write_bytes(encode([['首条序号','条数','抽查序号'],*batches]))
        with dest.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        (out/(name+'.sha256')).write_text(sha+'  '+dest.name+'\n',encoding='ascii')
    print(kind,'verified',count,'videos',2*count,'tables',flush=True)
if __name__=='__main__':publish(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
