import sys,os,time
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
work=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(work/'avlib')]
import numpy as np, mujoco
from PIL import Image
from visualization.camera import mjv_camera_from_preset
from training.full_arm_camera import FULL_ARM_CAMERA
def create():
    import impact_stability as st, multiprocessing
    st.init(multiprocessing.Lock())
    s=st.configure(st.clone(st.base))
    m=s.model
    m.vis.global_.offwidth=max(512,m.vis.global_.offwidth)
    m.vis.global_.offheight=max(512,m.vis.global_.offheight)
    renderer=mujoco.Renderer(m,height=512,width=512)
    return s,renderer,mjv_camera_from_preset(FULL_ARM_CAMERA)
def render(args,qpos):
    s,renderer,cam=args
    s.data.qpos[:]=qpos
    mujoco.mj_forward(s.model,s.data)
    renderer.update_scene(s.data,camera=cam)
    return np.asarray(Image.fromarray(renderer.render()).resize((256,256),Image.Resampling.BILINEAR))
import io,csv,zipfile,json,hashlib,multiprocessing as mp,secrets
from fractions import Fraction
from pack_position_data import read,write,digest
def encode(images,times):
    buf=io.BytesIO()
    with av.open(buf,mode='w',format='mp4') as c:
        v=c.add_stream('libx264rgb',rate=50)
        v.width=v.height=256
        v.time_base=v.codec_context.time_base=Fraction(1,1000)
        v.pix_fmt='rgb24'
        v.thread_count=1
        v.options={'crf':'0','preset':'veryfast','tune':'zerolatency'}
        for a,t in zip(images,times,strict=True):
            frame=av.VideoFrame.from_ndarray(a,format='rgb24')
            frame.pts=int(t);frame.time_base=Fraction(1,1000)
            for p in v.encode(frame):c.mux(p)
        for p in v.encode(None):c.mux(p)
    blob=buf.getvalue()
    with av.open(io.BytesIO(blob)) as c:
        v=c.streams.video[0]
        v.thread_count=1
        assert v.frames==len(images)
        for i,f in enumerate(c.decode(v)):
            assert f.pts*f.time_base==Fraction(int(times[i]),1000)
            assert np.array_equal(f.to_ndarray(format='rgb24'),images[i])
        assert i+1==len(images)
    return blob

NAMES=['平移X','平移Y','平移Z','旋转X','旋转Y','旋转Z','夹爪指令']
def as_csv(rows):
    buf=io.StringIO(newline='')
    csv.writer(buf).writerows(rows)
    return buf.getvalue().encode('utf-8-sig')

def replay(d,controls):
    import generate109 as g
    t=int(d['t'])
    n=len(d['cmd'])
    u=controls[len(d['warm'])+len(d['ap']):]
    if 'x' in d:
        b,hist,pre=g.prefix(d['x'],d['R'],controls[:len(d['warm'])],controls[len(d['warm']):len(d['warm'])+len(d['ap'])],json.loads(str(d['spec'])),t)
        np.testing.assert_array_equal(hist,d['hist'])
        np.testing.assert_array_equal(pre,d['pre'])
    else:
        from fresh108 import transport
        snaps,arr,_=transport(int(str(d['seed'])),range(-119,t+1))
        b=snaps[t][0]
        np.testing.assert_array_equal(np.array([snaps[j][0].data.qpos for j in range(-119,t+1)]),d['hist'])
        np.testing.assert_array_equal(controls[:12],arr['pre'][-12:])
        np.testing.assert_array_equal(controls[12:12+len(d['ap'])],arr['approach'])
    assert hashlib.sha256(np.r_[b.data.qpos,b.data.qvel].tobytes()).hexdigest()==str(d['state_sha'])
    q=[]
    kwargs={'settling':u[n:n+int(d['correction_steps'])]} if 'correction_steps' in d else {}
    rec=g.record_outcome(g.fork(b),u[:n],d['post'],g.fast_contact,before=lambda s,j:q.append(s.data.qpos.copy()),**kwargs)
    np.testing.assert_array_equal(q,d['chase'])
    np.testing.assert_array_equal(u[n:],rec['outcome_actions'])
    np.testing.assert_array_equal(rec['outcome_qpos'],d['outcome_qpos'])
    np.testing.assert_array_equal(rec['outcome_contacts'],d['outcome_contacts'])
    stat=g.score(b,u[:n],d['post'],d['pre'][-t:],t)
    assert stat['active'] and stat['free_ms']==int(d['free']) and abs(stat['max_gap_mm']-float(d['gap']))<1e-6

def make(d,index,audit):
    key=str(109000000+index)
    name='模型' if str(d.get('source','expert'))=='model' else '专家'
    n=len(d['cmd']);p=d['post'];t=int(d['t']);hit=int(d['h'])
    h=2*len(p);off=2*(hit-t)
    # impact() also records a counterfactual closed grip to check separation.
    # The actual controller takes over at t, including inside a 20 ms command.
    d['ap']=d['ap'][:(t+9)//10]
    c=d['outcome_contacts'];pre=d['pre']
    assert 0<hit<t and len(pre)==len(d['warm'])*10+t
    assert pre[-1,0]==0 and not pre[:,1].any() and pre[off//2-1,2]>0 and pre[:len(pre)+off//2-1,3].all()
    assert int(d['free'])>=20 and float(d['gap'])>=1 and int(d['closes'])>=1
    assert np.linalg.norm(d['velocity'])>=.012
    assert len(p)>0 and not p[:-1,3].any() and p[-1,3] and not p[:,1].any()
    assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any() and np.array_equal(c[0],p[-1])
    assert np.array_equal(d['outcome_ms'],h+np.arange(51)*20)
    assert len(d['chase'])==n==(len(p)+9)//10
    assert np.array_equal(d['hist'][-1],d['chase'][0])
    spec=json.loads(str(d['spec']))
    assert spec['ball_mass_kg']==.08
    start=max(200,20*int(np.ceil((-off+80)/20)))
    # Include a true physical sample at the first hit even between RGB control ticks.
    early=sorted(set(range(-start,0,20))|{off})
    stamps=np.r_[early,np.arange(n)*20,d['outcome_ms']].astype(int)
    assert (np.diff(stamps)>0).all() and stamps[-1]==h+1000
    q=np.vstack([d['hist'][np.array(early)//2-1],d['chase'],d['outcome_qpos']])
    actions=np.concatenate((d['warm'],d['ap'],d['cmd'],d['outcome_actions']))
    ats=np.r_[20*np.arange(-len(d['warm']),len(d['ap']))-2*t,20*np.arange(n+50)]
    assert np.all(actions[ats<0,6]>.999) and np.isfinite(actions).all() and abs(actions).max()<=1
    assert np.all(np.diff(ats)>0) and len(ats)==len(actions)
    def stage(x):
        if 0<=x<20*n and 'takeover' in d:
            return '模型追抓' if x<20*int(d['takeover']) else '专家纠偏'
        return '撞击前' if x< -2*t else '撞击阶段' if x<0 else name+'追抓' if x<20*n else '保持控制'
    def show(a):return [format(float(v),'.17g') for v in a]
    cmdrows=[['指令编号','视频发令_ms','相对脱手_ms','控制阶段',*NAMES]]
    for i,(x,u) in enumerate(zip(ats,actions,strict=True)):cmdrows.append([i+1,x+start,x,stage(x),*show(u)])
    commands=as_csv(cmdrows)
    parsed=list(csv.reader(io.StringIO(commands.decode('utf-8-sig'))))[1:]
    raw=np.asarray([v[4:] for v in parsed],float)
    np.testing.assert_array_equal(raw,actions)
    np.testing.assert_array_equal([int(v[2]) for v in parsed],ats)
    if audit:replay(d,raw)
    frames=[['帧号','视频时间_ms','相对脱手_ms','画面阶段','成帧指令编号','该指令视频发令_ms','控制阶段',*NAMES,'机器人接触数','地面接触数','球接触数','双指夹住','同刻新发指令编号']]
    for j,x in enumerate(stamps):
        ix=int(np.searchsorted(ats,x))-1
        assert ix>=0 and 0<x-ats[ix]<=20
        label='球柱撞击' if x==off else '脱手前' if x<0 else '脱手' if x==0 else '追抓' if x<h else '首次夹住' if x==h else '夹住后观察'
        contacts=pre[x//2-1] if x<=0 else p[x//2-1] if x<h else c[(x-h)//2]
        frames.append([j+1,x+start,x,label,ix+1,ats[ix]+start,stage(ats[ix]),*show(actions[ix]),*contacts,ix+2 if ix+1<len(ats) and ats[ix+1]==x else ''])
    assert frames[1][-2]==1 and all(v[-2]==1 for v in frames[-51:])
    images=[render(ctx,pos) for pos in q]
    assert all(np.ptp(a)>20 for a in images)
    video=encode(images,stamps+start)
    folder='fresh/'+key
    row=[key,key,'独立随机'+name,len(stamps),off,int(d['free']),float(d['gap']),h,n,int(d['closes']),h+start,1000,501,80,
         spec['speed'],np.degrees(spec['heading_rad'])%360,np.degrees(spec['elevation_rad']),*d['xyz'],
         folder+'.mp4',folder+'-frames.csv',folder+'-commands.csv',str(d['state_sha']),hashlib.sha256(video).hexdigest()]
    if 'takeover' in d:row[2]='训练集纠偏重放'
    return row,[video,as_csv(frames),commands]

def init(lock,lib):
    global ctx,av
    sys.path.insert(0,lib)
    import av
    with lock:ctx=create()

def batch(job):
    out,first,size,chosen=job
    path=out/'chunks'/f'{first}.zip'
    if path.exists():return first
    until=time.monotonic()+900
    rows=[]
    with zipfile.ZipFile(path.with_suffix('.tmp'),'w') as z:
        for i in range(first,first+size):
            f=out/'raw'/f'{i}.npz'
            while not f.exists():
                if time.monotonic()>until:raise TimeoutError(str(f))
                time.sleep(2)
            until=time.monotonic()+900
            with np.load(f) as state:row,assets=make(dict(state),i,i==chosen)
            for name,blob in zip(row[20:23],assets,strict=True):z.writestr(name,blob)
            rows.append(row)
        z.writestr('records.json',json.dumps(dict(rows=rows,checked=chosen),ensure_ascii=False))
    with zipfile.ZipFile(path.with_suffix('.tmp')) as z:assert z.testzip() is None and len(z.namelist())==size*3+1
    path.with_suffix('.tmp').replace(path)
    return first

def run(out,lib,first,count,workers):
    (out/'chunks').mkdir(exist_ok=True)
    plan=out/f'checks_{first}.json'
    if not plan.exists():
        values=[]
        for start in range(first,first+count,25):
            n=min(25,first+count-start)
            values.append([start,n,start+secrets.randbelow(n)])
        write(plan,values)
    jobs=[(out,*v) for v in read(plan) if not (out/'chunks'/f'{v[0]}.zip').exists()]
    t=time.time()
    with mp.Pool(workers,init,(mp.Lock(),lib)) as pool:
        for j,i in enumerate(pool.imap_unordered(batch,jobs)):
            print(i,j+1,'of',len(jobs),'ok',round(time.time()-t,1),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
