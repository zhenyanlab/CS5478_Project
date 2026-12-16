"""Score first valid contact including retries. No new inference or test draws."""
from pathlib import Path
import csv
from verify142 import verify_training,read,sha,np
from report139 import ROOT,trials,difference,write_csv,trajectories,selection,retry_check

OUT=Path('output/mt142')
NAMES={'simple141':'V141','scratch142':'V142'}

def reconcile(m,late):
    if m['active']:
        assert m['caught'] and late is None
        return True,m['stable'],m['ms'],m['first_loss_ms']
    if late is None:
        return False,False,None,None
    assert m['caught'] and not m['stable'] and late['ms']>m['ms']
    assert late['active'] and late['clear'] and late['gap']>=1 and late['free_ms']>=20
    assert late['stable']==(late['loss'] is None)
    return True,late['stable'],late['ms'],late['loss']

def reviewed(key,q):
    path=ROOT/key
    logs=OUT.parent/('mt'+key[-3:])
    source=read(path/'results.json')
    assert sha(path/'results.json')==q['source'] and source['model']==sha(path/'catch.pt')
    original=source['rows']
    assert len(original)==256 and sum(r['eligible'] for r in original)==q['eligible']
    rec=trajectories(path,read(logs/'separation.json'))
    assert len(selection(rec,'all'))==q['active'] and len(selection(rec,'stable'))==q['won']
    invalid,later,held=retry_check(path,logs/'retry.json')
    assert invalid==q['counts'].get('invalid',0)
    other=read(OUT/(key+'-unscored.json'))
    assert other['source']==q['source']
    checks=read(logs/'retry.json')+other['rows']
    retries={r['index']:r['found'] for r in checks}
    assert len(retries)==len(checks)
    assert set(retries)=={r['index'] for r in original if r['model']['caught'] and not r['model']['active']}
    result=[]
    for r in original:
        i=r['index']
        m=r['model']
        found=retries.get(i)
        active,stable,ms,loss=reconcile(m,found)
        result.append(dict(version=NAMES[key],index=i,scored=r['eligible'],valid_grip=active,
                held_1s=stable,after_invalid=found is not None,grip_ms=ms,loss_after_grip_ms=loss,
                original_held=m['stable'],state_sha=r['state_sha']))
    included=[r for r in result if r['scored']]
    wins=sum(r['held_1s'] for r in included)
    active=sum(r['valid_grip'] for r in included)
    assert wins==q['won']+held and active==q['active']+later
    lost=[r for r in included if r['valid_grip'] and not r['held_1s']]
    early=sum(r['loss_after_grip_ms']<=40 for r in lost)
    extra=sum(r['held_1s'] for r in result if not r['scored'])
    assert wins<=active<=len(included) and extra>=q['other_success']
    return result,dict(n=len(included),wins=wins,active=active,late=held,extra=extra,early=early)

def main():
    info=verify_training(ROOT/'scratch142')
    scores,seeds=trials(NAMES,OUT)
    combined=[]
    stats=[]
    for key,q in zip(NAMES,scores,strict=True):
        rows,stat=reviewed(key,q)
        combined.extend(rows)
        stats.append(stat)
    write_csv(OUT/'reviewed.csv',combined)
    old,new=stats
    d,lo,hi=difference(new['wins'],new['n'],old['wins'],old['n'])
    with (OUT/'timing.csv').open() as f:
        timing=list(csv.DictReader(f))
    ts={int(r['seed']) for r in timing}
    assert len(ts)==16 and not ts.intersection(seeds)
    assert all(0<float(r['input_ms'])+float(r['gpu_ms'])<=float(r['action_ms'])+1e-6 for r in timing)
    elapsed=np.array([float(r['action_ms']) for r in timing])
    h=info['history']
    best=h[info['best']]
    lines=['# V142 从零训练的空中重抓策略','',
        f"V142 在专家能稳接的 {new['n']} 次撞脱中主动夹回 {new['active']} 次，稳满一秒 **{new['wins']} 次（{new['wins']/new['n']:.2%}）**。",
        f"与 V141 历史成绩相差 {d:+.2f} 个百分点。两组独立样本差值的 95% 区间为 {lo:+.2f} 到 {hi:+.2f} 个百分点。"+
        ('区间包含零，暂时无法确认有差异。' if lo<=0<=hi else '请结合训练方案差异解读。'),'',
        '## 独立随机仿真','',
        '| 版本 | 专家有解 | 有效夹回 | 夹回后失稳 | 稳满一秒 | 其中后续补抓稳接 | 稳接率 | 未计分 | 未计分中独立稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,q in zip(NAMES.values(),stats,strict=True):
        lines.append(f"| {name} | {q['n']} | {q['active']} | {q['active']-q['wins']} | {q['wins']} | {q['late']} | {q['wins']/q['n']:.2%} | {256-q['n']} | {q['extra']} |")
    if old['active'] and new['active']:
        lines+=['',f"从 V141 到 V142，有效夹回比例从 {old['active']/old['n']:.2%} 变为 {new['active']/new['n']:.2%}。只看已经有效夹回的记录，稳住一秒的比例从 {old['wins']/old['active']:.2%} 变为 {new['wins']/new['active']:.2%}。两版实际夹回的样本不同，不能据此断定保持能力已有改善。"]
    lines+=['',f"V142 首次有效夹回后，{new['early']} 次在前 40 毫秒内失去有效夹持。另有 {new['n']-new['active']} 次没有形成有效夹回。",'',
        '各版本独立随机 256 次，V141 只读取历史轨迹。运动中由 80 克红球撞脱，要求同一段完全脱离至少 20 毫秒、最大间隙至少 1 毫米。触地前主动开合夹回，双指持续受力且不触地，每 2 毫秒检查，共 501 点。专家未找到解的记录单列。','',
        '保留原始首次接触统计，重放无效接触后的指令，找到首次合格夹回就开始计时。已经形成合格夹持后又滑脱的记录仍算失稳。原控制器在首次双指接触后继续用同一模型控制 10 步，随后保持位置。','',
        '## 从零训练','',
        '随机初始化 16 层、宽度 512 的网络，未读取旧模型，未做单独视觉预训练。按训练分区重新计算归一化参数。目标只含六维平移与转动的 Smooth L1 误差和开合的二分类交叉熵。追抓与保持的基础权重为 65% 和 35%，追抓中从第二步起开合切换时的开合项权重乘 1.4。','',
        'V142 用 10,000 条完整示范，共 156,916 个窗口。500 条内部验证示范共 7,774 个窗口。V141 从 V139 权重出发，使用 1,939 条示范微调 4 轮。两版初始化、训练数据与训练计划均有变化，成绩差异无法单独归因于初始化。','',
        f"V142 运行 {info['epochs']} 轮，按内部验证总损失最低的第 {info['best']} 轮导出。耗时 {info['seconds']:.1f} 秒，峰值显存分配 {info['gpu_MB']} MiB。",'',
        '| 轮数 | 验证总损失 | 运动 | 开合 | 追抓时开合判断正确率 |','|---:|---:|---:|---:|---:|']
    for r in h:
        lines.append(f"| {r['epoch']} | {r['action']:.5f} | {r['motion']:.5f} | {r['timing']:.5f} | {r['chase_jaw']:.2%} |")
    lines+=['',f"在相同验证窗口上保留机器人状态，将图像全部置黑，损失从 {best['action']:.5f} 变为 {info['black']['action']:.5f}。这项离线检查只衡量模仿误差，不能用来估算黑图闭环成功率。",'',
        '## 单模型推理','',
        '仅加载一份 catch.pt。输入为连续 8 帧间隔 20 毫秒的 1024×1024 图像、同步 8×54 机器人观测和步号。模型内部提取全景和夹爪附近的局部图像，输出平移、旋转和开合共 7 个通道。','',
        f"另用 16 次独立撞脱测时，RTX 5070 预传图像，共 {len(elapsed)} 次从取图到发令，中位数 {np.median(elapsed):.2f} 毫秒，P95 为 {np.percentile(elapsed,95):.2f} 毫秒，超过 20 毫秒 {int((elapsed>20).sum())} 次。仿真在推理期间暂停物理时钟，尚未测试实机。",'',
        f"初始参数校验值为 `{info['initial_digest']}`。",'',f"最终权重 SHA-256 为 `{info['weights']}`。",'',
        '[模型](../../results/heavy61_delivery/scratch142/catch.pt) · [训练记录](../../results/heavy61_delivery/scratch142/fit.json) · [逐条复核](reviewed.csv) · [原始首触统计](trials.csv) · [复查过程](run.md)','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf-8')
    print(lines[2],lines[3],stats)

if __name__=='__main__':main()
