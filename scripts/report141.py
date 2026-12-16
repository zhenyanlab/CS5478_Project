"""Rebuild the V141 two-loss comparison without drawing new tests."""
import csv
from pathlib import Path
from verify140 import verify_training,read
from report139 import ROOT,selection,fmt,totals,trials,difference,np,write_csv,retry_check,trajectories

OUT=Path('output/mt141')
NAMES={'repair140':'V140','simple141':'V141'}

def main():
    info=verify_training(ROOT/'simple141')
    scores,seeds=trials(NAMES,OUT)
    old,new=scores
    delta,lo,hi=difference(new['won'],new['eligible'],old['won'],old['eligible'])
    groups={}
    late={}
    for (key,name),q in zip(NAMES.items(),scores,strict=True):
        path=ROOT/key
        logs=OUT.parent/('mt'+name[1:])
        g=trajectories(path,read(logs/'separation.json'))
        assert len(selection(g,'all'))==q['active']
        assert len(selection(g,'stable'))==q['won']
        assert len(selection(g,'ground'))==q['ground']
        groups[name]=g
        late[name]=retry_check(path,logs/'retry.json')
    write_csv(OUT/'contact.csv',[dict(model=name,**r) for name,g in groups.items() for r in g])
    with (OUT/'timing.csv').open() as f:
        timing=list(csv.DictReader(f))
    ts={int(r['seed']) for r in timing}
    assert len(ts)==16 and not ts.intersection(seeds)
    assert all(0<float(r['input_ms'])+float(r['gpu_ms'])<=float(r['action_ms'])+1e-6 for r in timing)
    elapsed=np.array([float(r['action_ms']) for r in timing])
    a,b=[q['won']+late[name][2] for name,q in zip(NAMES.values(),scores,strict=True)]
    change,left,right=difference(b,new['eligible'],a,old['eligible'])
    lines=['# V141 只学机械臂动作和夹爪开合','',
        f"**允许补抓，从首次有效夹回起稳满一秒**。V141 为 {b}/{new['eligible']}（{b/new['eligible']:.2%}），V140 为 {a}/{old['eligible']}（{a/old['eligible']:.2%}）。",
        f"本次相差 {change:+.2f} 个百分点，独立样本差值的 95% 区间为 {left:+.2f} 至 {right:+.2f} 个百分点。"+
        ('无法确认简化使稳接率发生变化。' if left<=0<=right else '需要用新的独立样本复核。'),'',
        '下方对照保留旧评测器的首次双指受力统计，以便和存档逐项核对。','',
        f"专家能稳接的 {new['eligible']} 次撞脱中，V141 有效夹回 {new['active']} 次，稳住一秒 {new['won']} 次，稳接率 **{new['rate']:.2%}**。",
        f"与 V140 历史结果相差 {delta:+.2f} 个百分点。两组独立样本差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+
        ('区间包含零，无法确认简化带来提升或退步。' if lo<=0<=hi else '需要用新的随机样本复核。'),'',
        '## 损失函数','',
        '**总损失 = 运动误差 + 开合误差**','',
        '- 运动误差衡量三个平移和三个旋转指令与专家动作的差距。六个通道取平均，使用 Smooth L1，转折点为 0.2。',
        '- 开合误差用二分类交叉熵，逐个 20 毫秒控制周期学习专家此时开爪还是合爪。',
        '- 保留原样本权重。每条轨迹追抓段占 65%，夹回后 10 步占 35%。追抓中从第二步起，开合切换时该步的开合权重乘 1.4，随后按权重和归一化。','',
        'V141 微调不读取接触几何标签，去掉接触误差、提前转腕、位置跟踪和联合对准四项额外惩罚。转腕角度通过旋转指令学习。稳住一秒用于验收。','',
        '## 独立随机闭环的原始评分','',
        '| 版本 | 专家有解 | 漏抓 | 首次接触无效 | 有效夹回 | 夹回后落地 | 失力未落地 | 稳接 | 稳接率 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,q in zip(NAMES.values(),scores,strict=True):
        lines.append(f"| {name} | {q['eligible']} | {q['counts'].get('miss',0)} | {q['counts'].get('invalid',0)} | {q['active']} | {q['ground']} | {q['lost']-q['ground']} | {q['won']} | {q['rate']:.2%} |")
    lines+=['',f"有效夹回率从 {old['active']/old['eligible']:.2%} 变为 {new['active']/new['eligible']:.2%}。在已夹回的记录中，稳住一秒的比例从 {old['won']/old['active']:.2%} 变为 {new['won']/new['active']:.2%}。两组撞击不同，这些比例只描述本轮观察。",'',
        f"V141 夹回后未稳住的 {new['lost']} 次中，{new['early']} 次在接触后 40 毫秒内就失去有效夹持，约为两个控制周期。V140 对应为 {old['early']}/{old['lost']}。这一统计说明失稳发生的时间，无法单凭它区分夹角、位置或速度的影响。",'',
        '两版各 256 次独立随机撞脱，种子和脱手状态均不重复。V140 使用历史记录。机械臂运动时保持夹紧，由 80 克红球撞脱，完全脱离至少 20 毫秒且同一段最大间隙至少 1 毫米。触地前主动夹回，随后每 2 毫秒检查双指受力及未触地，连续通过 501 个采样点才算稳接。专家未找到解的记录单列。','']
    for (key,name),q in zip(NAMES.items(),scores,strict=True):
        n,_,_,won,_,_=totals(ROOT/key)
        assert won==q['won']+q['other_success']
        invalid,later,stable=late[name]
        lines.append(f"- {name} 全部 {n} 次中稳接 {won} 次。未评分 {q['unscored']} 次，其中模型独立稳接 {q['other_success']} 次。首次接触无效 {invalid} 次，重放已记录的后续动作发现 {later} 次后来夹回，{stable} 次稳满一秒。")
    lines+=['','## 计入后续补抓','',
        '原评测按首次双指受力判定。额外复查首次接触无效后是否再次主动夹回，并从第一次合格夹回起检查完整一秒。补充重放使用原有指令，未改写评测存档。','']
    for name,q in zip(NAMES.values(),scores,strict=True):
        rescued=q['won']+late[name][2]
        retries=read(OUT.parent/('mt'+name[1:])/'retry.json')
        ids=[r['index'] for r in retries if r['found'] and r['found']['stable']]
        assert len(ids)==late[name][2]
        lines.append(f"- {name} 后续稳接编号为 {ids}。计入后合计 {rescued}/{q['eligible']}，占 {rescued/q['eligible']:.2%}。")
    lines+=['',
        '## 接触时的偏差中位数','',
        '位置指夹爪中心到圆柱轴线的距离。角度指两指闭合方向偏离垂直于圆柱轴线的角度。仅统计专家有解且模型有效夹回的记录。','',
        '| 版本 | 结果 | 次数 | 位置 mm | 角度 ° | 相对速度 m/s |','|---|---|---:|---:|---:|---:|']
    for kind,title in [('all','有效夹回'),('ground','再落地'),('interrupted','失力未落地'),('stable','稳接')]:
        for name,g in groups.items():
            r=selection(g,kind)
            lines.append(f'| {name} | {title} | {len(r)} | '+' | '.join(fmt(r,k) for k in ('contact_mm','contact_deg','velocity_mps'))+' |')
    lines+=['','## 验证与选权重','',
        '两版均从 V139 权重开始监督微调，沿用相同的网络、随机种子、学习率和训练数据。1,800 条原专家示范加 139 条纠偏示范。纠偏示范每轮采样 4 次，排除专家接手前的 309 条错误指令。另留 500 条作内部验证。','',
        f"第 0 轮是起点。按第 1 至 4 轮中验证总损失最低的第 {info['best']} 轮导出。测试成绩不参与选择。",'',
        '| 轮次 | 纠偏训练损失 | 验证总损失 | 验证运动误差 | 验证开合误差 |','|---|---:|---:|---:|---:|']
    for h in info['history']:
        v=h['validation']
        assert np.isclose(v['action'],v['motion']+v['timing'])
        lines.append(f"| {h['epoch']} | {h['correction_fit']['action']:.5f} | {v['action']:.5f} | {v['motion']:.5f} | {v['timing']:.5f} |")
    lines+=['','## 单模型推理','',
        '独立进程仅加载一份 catch.pt，输入间隔 20 毫秒的 8 帧 1024×1024 画面、同步 8×54 维机器人观测和步号，输出 7 个动作通道。首次夹回后模型继续控制 10 步，随后由原位置控制器保持。专家只做离线判定。','',
        f"另用 16 次独立撞脱做 RTX 5070 预传图像测时。共 {len(elapsed)} 次取图到发令，中位数 {np.median(elapsed):.2f} 毫秒，P95 为 {np.percentile(elapsed,95):.2f} 毫秒，超过 20 毫秒 {int((elapsed>20).sum())} 次。仿真在推理时暂停物理时钟，实机延迟未测。",'',
        f"权重 SHA-256 为 `{info['weights']}`。",'',
        '[单份权重](../../results/heavy61_delivery/simple141/catch.pt) · [训练曲线数据](../../results/heavy61_delivery/simple141/fit.json) · [逐次结果](trials.csv) · [接触数据](contact.csv) · [复查过程](run.md)','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf-8')
    print(lines[2],lines[3])

if __name__=='__main__':main()
