"""Compare two real replays of the same impact at synchronized physics times."""
from pathlib import Path
import numpy as np,json,sys
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as io

def compare(root,feedback=False,repair=False):
    left=root/('model_14_30' if feedback else '2_53/video')
    right=root/('old_14_30' if feedback else 'teacher_video')
    if repair:left,right=root/'failed',root/'corrected'
    a,b=[json.loads((p/'solver.json').read_text())['expert'] for p in (left,right)]
    assert a['ground'] and not b['ground'] and a['trigger']==b['trigger']
    t=a['trigger']
    for name in ('states.npy','physics.npy'):
        end=t+20 if repair else t
        np.testing.assert_array_equal(np.load(left/name)[:end],np.load(right/name)[:end])
    physics=np.load(left/'physics.npy')
    assert physics[:,2].any() and a['hit']<a['free']<=t-10 and not physics[t-10:t,1:3].any()
    assert np.allclose(np.load(left/'trace.npz')['action'][:t//10,6],1)
    assert b['hold_ms']>=12000
    if not (feedback or repair):assert a['after']['impulse']>a['before']['impulse']
    times=[np.load(p/'timeline.npy') for p in (left,right)]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',26)
    dest=root/'comparison.mp4'
    with io.get_reader(left/'impact.mp4') as l,io.get_reader(right/'impact.mp4') as r,io.get_writer(dest,fps=50,codec='libx264',macro_block_size=2,quality=8) as w:
        last=-1
        for i,frame in enumerate(r):
            k=times[1][i];idx=min(i,len(times[0])-1)
            while last<idx:lf=l.get_next_data();last+=1
            if k<len(physics)-10:assert times[0][idx]==k
            canvas=Image.new('RGB',(1440,720),'#101d2b');draw=ImageDraw.Draw(canvas)
            landed=k>=len(physics)-1
            titles=('新版   每 20 毫秒选动作','旧版   脱手时选一次动作') if feedback else ('视觉模型','仿真搜索示范')
            if repair:titles=('追偏后沿用原动作','仿真搜索示范   追偏后调整方向')
            if repair and (root/'takeover.json').exists():
                titles=('旧模型独立追赶','同样的前两步   专家随后接管')
            for x,f,title in [(0,lf,titles[0]+('   圆柱落地，画面定格' if landed else '')),(720,frame,titles[1])]:
                im=Image.fromarray(f)
                canvas.paste(im.crop((0,72,720,648)),(x,58))
                canvas.paste(im.crop((720,72,1152,418)).resize((238,190)),(x+478,58))
                draw.text((x+20,13),title,font=font,fill='white')
            status='搬运中' if k<a['hit'] else '小球撞中' if k<a['free'] else '圆柱脱手'
            if k>=b['caught']:status=f"右侧已接回 {(k-b['caught']+1)/500:.2f} 秒"
            draw.text((24,657),"两侧撞击条件相同    ·    碰撞阶段慢放",font=font,fill='#a2dfff')
            draw.text((745,657),status,font=font,fill='#ffe08a')
            if landed and k>=b['caught']+6000:canvas.save(root/'comparison.jpg')
            w.append_data(np.asarray(canvas))
        assert i+1==len(times[1])
        assert last+1==len(times[0])
    with io.get_reader(dest) as v:assert sum(1 for _ in v)==len(times[1])
    print(len(times[1])/50)
if __name__=='__main__':compare(Path(sys.argv[1]),'--feedback' in sys.argv,'--repair' in sys.argv)

