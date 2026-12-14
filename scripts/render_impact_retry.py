from render_retry import *

def verify(p):
    z=dict(np.load(p/'trace.npz'));e=json.loads((p/'events.json').read_text())
    a=np.load(p/'physics.npy');q=np.load(p/'states.npy')
    assert len(a)==10*len(z['q'])==len(q)
    np.testing.assert_allclose(np.diff(a[:,0]),.002,atol=1e-9)
    np.testing.assert_allclose(q[9::10],z['q'])
    for x in e:
        b=a[x['frame']*10:x['end']*10]
        assert bool(b[:,4].any())==x['hit']
        assert bool(b[:,2].any())==x['ground']
        assert bool(np.convolve(((b[:,1]+b[:,2])==0).astype(int),np.ones(10),'valid').max()==10)==x['free']
        if x['held']:assert len(b)>=6000 and b[-6000:,3].all() and not b[:,2].any()
        k=x.get('trigger',x['end'])
        assert np.all(z['action'][x['frame']:k,6]>.99)
        if 'trigger' in x:assert not a[k*10-10:k*10,1:3].any()
    return z,e,a,q

def movie(p):
    z,e,a,states=verify(p)
    sim,_=make_cylinder_sim();m,d=sim.model,sim.data
    m.vis.global_.offwidth=720;m.vis.global_.offheight=576
    cam=mjv_camera_from_preset(dict(lookat=[.32,0,.33],distance=1.23,azimuth=101,elevation=-18))
    detail=mjv_camera_from_preset(dict(lookat=[.5,0,.4],distance=.44,azimuth=115,elevation=-13))
    font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
    title,body=font(28),font(21)
    names=dict(Approach='地面定位',Align='对准圆柱',Descend='下降',Grip='夹紧',Lift='抬起',Move='换位',Carry='保持夹持',Chase='模型追赶',Impact='观察撞击后状态',Finish='结束')
    timeline=[]
    expert=json.loads((p/'solver.json').read_text()).get('expert') if (p/'solver.json').exists() else None
    wide=bool(expert and expert.get('span_m',[0,0])[1]>.47)
    selector=json.loads((p/'solver.json').read_text()).get('selector') if expert else None
    if wide:xspan,yspan,zspan=np.ptp(a[1800:expert['hit'],5:8],axis=0)*100
    if wide:
        cam=mjv_camera_from_preset(dict(lookat=[.285,0,.37],distance=1.51,azimuth=148,elevation=-23))
    names.update(Intercept='空中追赶',Hold='持续夹持')
    stress=(p/'solver.json').exists() and json.loads((p/'solver.json').read_text()).get('stress',False)
    moving=not json.loads((p/'solver.json').read_text()).get('stationary',True) if (p/'solver.json').exists() else False
    if moving:
        names.update(Carry='持续搬运',Impact='运动中受撞',Finish='继续搬运')
        speed=np.r_[0,np.linalg.norm(np.diff(a[:,5:8],axis=0),axis=1)/.002]
    with mujoco.Renderer(m,height=576,width=720) as r,io.get_writer(p/'impact.mp4',fps=50,codec='libx264',quality=8,macro_block_size=2,ffmpeg_params=['-preset','veryfast']) as w:
        for step,q in enumerate(states):
            slow=any(-5<=step-x['frame']*10<70 for x in e)
            falling=any('trigger' in x and -35<=step-x['trigger']*10<145 for x in e)
            if not slow and step%(2 if falling else 10)!=(1 if falling else 9):continue
            i=step//10;stage=z['stage'][i];n=int(z['round'][i])
            d.qpos[:]=q;mujoco.mj_forward(m,d)
            canvas=Image.new('RGB',(1152,648),'#121d2a')
            r.update_scene(d,camera=cam);canvas.paste(Image.fromarray(r.render()),(0,72))
            detail.lookat[:]=d.xpos[sim.ids.object_body]+[0,0,.035]
            r.update_scene(d,camera=detail);canvas.paste(Image.fromarray(r.render()).resize((432,346)),(720,72))
            draw=ImageDraw.Draw(canvas)
            heading=f"大幅搬运    第 {expert['group']} 组    {names[stage]}" if wide else f'小球撞击实验    {n} / {len(e)}     {names[stage]}'
            draw.text((24,14),heading,font=title,fill='white')
            draw.text((736,18),f'仿真 {(step+1)/500:05.2f} 秒     '+('20 倍慢放' if slow else '5 倍慢放' if falling else '正常速度'),font=body,fill='#82e4fc')
            status='准备夹取'
            if n:
                x=e[n-1];b=a[x['frame']*10:step+1]
                status='小球飞行' if not b[:,4].any() else '小球已撞中圆柱'
                if b[:,2].any():status='落地后已重新捡起' if stage in ('Finish','Move','Carry') else '本轮落地，重新捡取'
                elif stage=='Chase':status='已脱手，模型追赶'
                elif i>=x['end']-1:status='脱手后接稳' if x['free'] else '未完全脱手'
                if i>=len(z['q'])-50 and stage=='Approach' and b[:,2].any():status='超出可达范围，捡取失败'
            if expert:
                status='夹紧搬运'
                if step>=expert['hit']:status='小球撞中圆柱'
                if step>=expert['free']:status='圆柱已脱离夹爪'
                if step>=expert['trigger']:status='向下追赶，重新夹取'
                if step>=expert['caught']:status=f"空中接回   已夹稳 {(step+1-expert['caught'])/500:.2f} 秒"
                if a[step,2] or (expert['ground'] and step==len(states)-1):status='圆柱触地，本次未接住'
                if 'after' in expert:
                    before,after=expert['before'],expert['after']
                    draw.rounded_rectangle((18,576,694,635),radius=8,fill='#121d2a')
                    draw.text((30,592),f"红球 {after['mass']*1000:.0f} 克    初速 {after['speed']:.1f} 米/秒    冲量 {before['impulse']:.2f} → {after['impulse']:.2f} 牛·秒",font=body,fill='white')
                draw.text((744,482),f'圆柱中心高度   {a[step,8]*100:.1f} 厘米',font=body,fill='white')
            draw.text((744,444),status,font=title,fill='#ffd47e')
            if stress:
                grip='保持夹紧指令' if z['action'][i,6]>.99 else '调节夹爪'
                draw.text((744,482),'筛选撞击样本   ·   '+grip,font=body,fill='white')
            source='地面捡取由仿真位姿引导' if stage in ('Approach','Align','Descend','Grip','Lift') else '空中脱手后由视觉融合模型追赶'
            if expert and expert.get('post_loss_opening',2)>2:
                draw.text((744,546),'确认脱手后启用快速张爪',font=body,fill='#82e4fc')
            if expert:source='仿真搜索示范   ·   使用物体真实状态'
            if selector:source='视觉模型   ·   脱手时选取一段补救动作'
            if selector and selector.get('mode')=='feedback':source='视觉模型   ·   每 20 毫秒重新选择动作'
            if selector and selector.get('mode')=='direct':source='闭环模型   ·   每 20 毫秒预测速度和夹爪动作'
            if selector and selector.get('mode')=='logged_direct':source='旧模型实际动作记录回放'
            if selector and selector.get('mode')=='whole256':source='256 整帧 Transformer   ·   模型动作回放'
            draw.text((744,514),source,font=body,fill='#a9c4db')
            draw.text((744,571),f'末端实测速度   {speed[step]:.3f} 米/秒' if moving else '右侧为观察特写',font=body,fill='white')
            if wide:
                draw.text((744,606),f'搬运跨度   左右 {yspan:.0f}   前后 {xspan:.0f}   上下 {zspan:.0f} 厘米',font=body,fill='#82e4fc')
            for _ in range(2 if slow else 1):w.append_data(np.asarray(canvas));timeline.append(step)
        if expert and expert['ground']:
            for _ in range(60):w.append_data(np.asarray(canvas));timeline.append(step)
    np.save(p/'timeline.npy',timeline)
if __name__=='__main__':movie(Path(sys.argv[1]))
