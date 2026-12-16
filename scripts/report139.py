"""Physical measurements from the last close, never used as inference inputs."""
from report138 import ROOT,read,sha,verify_model,trials,difference,np,csv,Path,metrics,totals,fmt,audit_decisions

OUT=Path('output/mt139')
NAMES={'joint138':'V138','track139':'V139'}

def angle(jaw,axis):
    return float(np.degrees(np.arcsin(np.clip(abs(np.dot(jaw,axis)),0.,1.))))

def delta_deg(a,b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1.,1.))))

def decompose(start,end):
    # Average the two orders of changing vectors. This decomposes the measured
    # angle only. It does not simulate constraining the cylinder or the hand.
    j,k=start['jaw'],end['jaw']
    x,y=start['axis'],end['axis']
    first=angle(j,x)
    final=angle(k,y)
    hand=.5*((angle(k,x)-first)+(final-angle(j,y)))
    obj=.5*((angle(j,y)-first)+(final-angle(k,x)))
    assert np.isclose(first+hand+obj,final,atol=1.e-9)
    return hand,obj

def trajectories(folder,checks):
    data=read(folder/'results.json')['rows']
    audit=read(folder/'audit/replay.json')['rows']
    verified={r['index']:r for r in checks}
    for name,eligible in [('model',lambda x:x['model']['active']),('expert',lambda x:x['eligible'])]:
        subset=[r for r in checks if name in r]
        assert [r['index'] for r in subset]==[r['index'] for r in data if eligible(r)]
        for r in subset:
            assert r[name]['clear'] and any(ms>=20 and g>=1 for _,ms,g in r[name]['intervals'])
    groups=metrics(folder)
    known={r['index']:r for r in audit}
    rows=[]
    for row in groups['active']:
        i=row['index']
        for who in ('model','expert'):
            f=known[i][who]
            samples=verified[i][who+'_geometry']
            ref=[*f['attempts'][-1][-2:],f['contact'][-1]]
            for p,q in zip(samples,ref,strict=True):
                assert p['ms']==q['ms']
                np.testing.assert_allclose([angle(p['jaw'],p['axis']),p['radial']],[q['angle'],q['radial_mm']],atol=1e-6)
            pre,cmd,end=samples
            assert pre['ms']>=0 and pre['ms']+20==cmd['ms']<end['ms']
            jw,ob=decompose(cmd,end)
            record=dict(index=i,kind=row['kind'],who=who,pre_ms=pre['ms'],cmd_ms=cmd['ms'],end_ms=end['ms'],
                before_deg=ref[0]['angle'],command_deg=ref[1]['angle'],contact_deg=ref[2]['angle'],
                before_mm=pre['radial'],command_mm=cmd['radial'],contact_mm=end['radial'],
                early_wrist_deg=delta_deg(pre['jaw'],cmd['jaw']),wrist_deg=delta_deg(cmd['jaw'],end['jaw']),
                cylinder_deg=delta_deg(cmd['axis'],end['axis']),wrist_contribution=jw,cylinder_contribution=ob,
                angle_drift=ref[2]['angle']-ref[1]['angle'],radial_drift=end['radial']-cmd['radial'],
                velocity_mps=ref[2]['speed'])
            rows.append(record)
    return rows

def retry_check(folder,file):
    rows=read(folder/'results.json')['rows']
    invalid=[r['index'] for r in rows if r['eligible'] and r['model']['caught'] and not r['model']['active']]
    table=read(file)
    assert [r['index'] for r in table]==invalid
    late=[r['found'] for r in table if r['found']]
    assert all(r['active'] and r['free_ms']>=20 and r['gap']>=1 for r in late)
    return len(invalid),len(late),sum(r['stable'] for r in late)

def selection(rows,kind,who='model'):
    return [r for r in rows if r['who']==who and (kind=='all' or r['kind']==kind)]

def describe(rows):
    for kind in ('all','stable','ground','interrupted'):
        g=selection(rows,kind)
        keys=('before_deg','command_deg','contact_deg','early_wrist_deg','wrist_deg','cylinder_deg',
            'angle_drift','wrist_contribution','cylinder_contribution','contact_mm')
        print(kind,len(g),*[fmt(g,k) for k in keys])

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    model=ROOT/'track139'
    cfg=verify_model(model)
    val=read(OUT/'validation.json')
    assert cfg['weights']==val['weights']
    agreement,_,_,_=audit_decisions(NAMES,OUT)
    scores,seeds=trials(NAMES,OUT)
    approach={}
    recovery={}
    for (key,name),score in zip(NAMES.items(),scores,strict=True):
        folder=ROOT/key
        prev=name=='V138'
        source=OUT/('separation138.json' if prev else 'separation.json')
        approach[name]=trajectories(folder,read(source))
        recovery[name]=retry_check(folder,(OUT.parent/'mt138' if prev else OUT)/'retry.json')
        assert len(selection(approach[name],'all'))==score['active']
        assert len(selection(approach[name],'stable'))==score['won']
        assert len(selection(approach[name],'ground'))==score['ground']
    write_csv(OUT/'contact.csv',[dict(version=name,**r) for name,rows in approach.items() for r in rows])
    with (OUT/'timing.csv').open() as f:timing=list(csv.DictReader(f))
    timing_seeds={int(r['seed']) for r in timing}
    assert len(timing_seeds)==16 and not seeds.intersection(timing_seeds)
    assert all(0<float(r['input_ms'])+float(r['gpu_ms'])<=float(r['action_ms'])+1e-6 for r in timing)
    elapsed=np.array([float(r['action_ms']) for r in timing])
    old,new=scores
    diff,lo,hi=difference(new['won'],new['eligible'],old['won'],old['eligible'])
    intro=f"V139 在专家有解的 {new['eligible']} 次中有效夹回 {new['active']} 次，连续稳住一秒 {new['won']} 次，稳接率 {new['rate']:.2%}。相对 V138 历史记录变化 {diff:+.2f} 个百分点，独立样本差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"
    intro+=('区间包含零，暂不能确认提升或退步。' if lo<=0<=hi else '建议用全新的独立输入复核。')
    lines=['# V139 提前转腕与闭合期间的位置跟踪','',intro,'',
        '## 按专家能稳接的撞脱计分','',
        '| 模型 | 专家有解 | 漏抓 | 首次接触无效 | 有效夹回 | 夹回后触地 | 失力未触地 | 连续稳接 | 稳接率 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,q in zip(NAMES.values(),scores,strict=True):
        lines.append(f"| {name} | {q['eligible']} | {q['counts'].get('miss',0)} | {q['counts'].get('invalid',0)} | {q['active']} | {q['ground']} | {q['lost']-q['ground']} | {q['won']} | {q['rate']:.2%} |")
    lines+=['','两版各自独立随机撞脱 256 次，V138 只读历史结果。红球质量 80 克，机械臂运动中受撞击脱手。每条单独审核连续脱离至少 20 毫秒及同一段最大间隙达到 1 毫米，主动开合并在触地前抓回。每 2 毫秒核对连续 501 点双指受力和未触地。专家没有找到解的撞脱不计模型失败。','',
        '## 全部撞脱','',
        '| 模型 | 撞脱 | 双指受力 | 有效夹回 | 一秒稳接 | 夹回后触地 | 失力未触地 | 未计分 | 其中独立稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (key,name),q in zip(NAMES.items(),scores,strict=True):
        lines.append('| '+name+' | '+' | '.join(map(str,(*totals(ROOT/key),q['unscored'],q['other_success'])))+' |')
    lines+=['','## 合爪前后的位置和角度','',
        '同次追抓取夹回前最后一次合爪指令。表内为各条的中位数。角度为闭合方向偏离圆柱轴线垂线的度数，横向偏差为夹爪抓取中心至圆柱轴线的距离。变化量按单条相减再取中位数，正值表示偏差增大。结果分项均在计分样本中事后统计。','',
        '| 结果 | 模型 | 次数 | 合爪前 20 ms 角度 | 发令角度 | 夹住角度 | 发令偏差 mm | 夹住偏差 mm | 闭合中偏差变化 mm | 偏差增大次数 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for kind,title in [('all','全部有效夹回'),('ground','夹回后触地'),('stable','连续稳接'),('interrupted','失力未触地')]:
        for name,rows in approach.items():
            g=selection(rows,kind)
            values=[fmt(g,k) for k in ('before_deg','command_deg','contact_deg','command_mm','contact_mm','radial_drift')]
            lines.append(f"| {title} | {name} | {len(g)} | "+' | '.join(values)+f" | {sum(r['radial_drift']>0 for r in g)} |")
    lines+=['','## 接触前夹爪和圆柱各转了多少','',
        '以下只看模型夹回后又触地的记录。专家从相同撞脱状态独立追抓，双方合爪时刻可以不同。手指闭合方向和圆柱轴线均按世界坐标的两时点夹角测量。圆柱的转动还受碰撞和单指接触影响，不能据此断言某一动作是唯一原因。','',
        '| 记录 | 控制方 | 合爪前 20 ms 夹爪转动 ° | 闭合期间夹爪转动 ° | 闭合期间圆柱轴线转动 ° | 夹回角度偏差 ° | 夹回横向偏差 mm |',
        '|---|---|---:|---:|---:|---:|---:|']
    for name,rows in approach.items():
        for who,label in [('model','模型'),('expert','专家')]:
            g=selection(rows,'ground',who)
            values=[fmt(g,k) for k in ('early_wrist_deg','wrist_deg','cylinder_deg','contact_deg','contact_mm')]
            lines.append(f"| {name} | {label} | "+' | '.join(values)+' |')
    lines+=['','## 对照同次撞脱的专家动作','',
        f"计分样本中的有效夹回率由 {old['active']/old['eligible']:.2%} 变为 {new['active']/new['eligible']:.2%}，已经夹回后能持续稳住一秒的比例由 {old['won']/old['active']:.2%} 变为 {new['won']/new['active']:.2%}。结合全部撞脱的稳接总数，尚无充分证据替换原版本。",'',
        '下表逐条比较 V139 和专家各自最后合爪、实际夹回时的物理轨迹。两者可选择不同的时机，不能直接将差异归因于视觉或某一条动作。','',
        '| V139 结果 | 条数 | 发令时位置更偏 | 夹住时位置更偏 | 夹住时角度更偏 | 夹住时相对速度更高 |',
        '|---|---:|---:|---:|---:|---:|']
    for kind,label in [('ground','夹回后触地'),('interrupted','失力未触地'),('stable','连续稳接')]:
        model_rows=selection(approach['V139'],kind)
        expert_rows=selection(approach['V139'],kind,'expert')
        pairs=list(zip(model_rows,expert_rows,strict=True))
        assert all(m['index']==e['index'] for m,e in pairs)
        counts=[sum(m[k]>e[k] for m,e in pairs) for k in ('command_mm','contact_mm','contact_deg','velocity_mps')]
        lines.append(f"| {label} | {len(pairs)} | "+' | '.join(map(str,counts))+' |')
    lines+=['','下一轮建议先在训练数据上让策略自行追赶，再从实际偏离的位置采集专家纠偏动作。对夹回后触地重点检查位置，对失力未触地重点检查旋转和受力。仍只接纳可完整稳住一秒的示范，保留原测试隔离。','',
        '## 首次接触无效后的补救','',
        '主成绩沿用首次双指受力判定。另按已经记录的后续动作重放，首次有效夹回后补足一秒。该诊断无法预测模型再多控制几步会有什么表现，不回写主成绩。','']
    for name,q in zip(NAMES.values(),scores,strict=True):
        count,qualified,held=recovery[name]
        lines.append(f"- {name} 首次无效 {count} 条，后来有效夹回 {qualified} 条，其中稳住一秒 {held} 条。若仅作敏感性检查，将补救计入为 {q['won']+held}/{q['eligible']}。")
    lines+=['','## 训练与部署','',
        f"复用 10,000 条训练和 500 条内部验证记录，从随机参数开始。训练阶段监督最早提前至专家夹回前 100 毫秒，学习接触时两指闭合方向，在最后 40 毫秒跟踪夹爪位置，并同时惩罚预计增大的横向和角度偏差。估计采用训练数据标定的近似响应。没有更改运行时开合规则，也没有引入第二套推理权重。",'',
        f"共训练 {cfg['epochs']} 轮，按内部验证动作损失选择第 {cfg['best']} 轮。RTX 5070 训练用时 {cfg['seconds']:.1f} 秒，峰值显存分配 {cfg['gpu_MB']} MiB。下表中的训练辅助项与真实闭环误差分开统计。",'',
        '| 轮次 | 动作验证损失 | 提前转腕损失 | 位置跟踪损失 | 联合偏差损失 | 到专家接触时间平均绝对误差 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for x in cfg['history']:
        lines.append(f"| {x['epoch']} | {x['action']:.5f} | {x['early_turn']:.4f} | {x['track_position']:.4f} | {x['track_joint']:.4f} | {x['time_mae_ms']:.2f} |")
    lines+=['','| 模型 | 可比较的开合分支中选对 | 应开却夹 | 应夹却开 | 离线提前 20 ms 估计轴向平均误差 |',
        '|---|---:|---:|---:|---:|']
    for name,s in zip(NAMES.values(),agreement,strict=True):
        assert s['correct']+s['premature']+s['missed']==1140
        lines.append(f"| {name} | {s['correct']}/1140 | {s['premature']} | {s['missed']} | {val[name]['air'][0]['axis']:.2f}° |")
    lines+=['','开合分支来自内部验证中有明确成败差异的窗口。轴向估计只用训练分区拟合的线性读出器做离线检查，不随模型部署。','',
        '独立进程只加载一份 catch.pt，输入连续 8 帧间隔 20 毫秒的 1024×1024 全臂图像、同步 8×54 维机器人状态和步号，输出 3 维平移、3 维旋转和 1 维开合。首次接触后模型继续控制 10 步，随后由原位置控制器保持。','',
        f"在 RTX 5070 上另用 16 次独立撞脱测时，预传图像后共 {len(elapsed)} 条动作。取图到发令中位数 {np.median(elapsed):.2f} 毫秒，P95 为 {np.percentile(elapsed,95):.2f} 毫秒，超过 20 毫秒共 {int((elapsed>20).sum())} 次。闭环仿真在推理期间暂停，未测实机。",'',
        f"权重 SHA-256 为 `{cfg['weights']}`。",'',
        '[单份权重](../../results/heavy61_delivery/track139/catch.pt) · [逐条角度与位置](contact.csv) · [闭环结果](trials.csv) · [补救复查](retry.json) · [开合对照](decisions.csv) · [耗时](timing.csv) · [训练代码](../../scripts/train139.py) · [回归结果](tests.log) · [复查说明](run.md)','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
    print('verified',new['won'],new['eligible'],cfg['weights'])
    describe(approach['V139'])

if __name__=='__main__':main()
