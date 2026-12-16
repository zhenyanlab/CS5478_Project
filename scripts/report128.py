"""Compare the one-shot evaluations with training-window action deltas kept separate."""
from report127 import ROOT,verify_training,sha,read,load_traces,med,subset,np,Counter,csv,difference,wilson
from pathlib import Path
import sys

def main(focus=False,step=False):
    out=Path('output/rl129' if focus else 'output/rl128')
    names=(dict(branch128='上一轮多分支 PPO',focus129='本轮优先练习漏抓和无效接触') if focus else
           dict(native16='原 16 层',reinforce127='上次单分支 PPO',branch128='本次多分支 PPO'))
    if step:
        out=Path('output/rl130')
        names=dict(branch128='起始权重 V128',step130='单步探索 V130')
    target=ROOT/next(reversed(names))
    info=verify_training(target)
    ledger=read(target/'training.json')
    switch=read(out/'action-diff.json')
    assert switch['trajectories']==750 and switch['source']==switch[next(iter(names))]['sha']
    mixed=info['mixed']
    all_won=sum(sum(x['rewards'])==8 for x in ledger['groups'])
    all_lost=sum(not any(x['rewards']) for x in ledger['groups'])
    assert all_won+all_lost+mixed==info['releases']
    grip_timing=sum(len({p.find('C') for p in x['grip']})>1 for x in ledger['groups'])
    changed=sum(len({tuple(a) for a in x['first']})>1 for x in ledger['groups'])
    hashes=set();seeds=set();rows=[];stats=[]
    for key,name in names.items():
        folder=ROOT/key
        trace=load_traces(folder,hashes)
        q=read(folder/'checked.json')
        raw=read(folder/'results.json')
        assert q['source']==sha(folder/'results.json') and sha(folder/'catch.pt')==switch[key]['sha']
        assert q['n']==len(raw['rows'])==256
        assert q['eligible']==sum(r['eligible'] for r in raw['rows'])
        assert q['active']==len(trace) and q['won']==len(subset(trace,'稳接'))
        q.update(ground=len(subset(trace,'触地')),gap=len(subset(trace,'短暂失力未触地')),
                 distance=med(trace,'radial'),angle=med(trace,'angle'),speed=med(trace,'speed'))
        assert q['active']==q['ground']+q['gap']+q['won']
        with (folder/'independent.csv').open(encoding='utf-8-sig') as f:
            samples=list(csv.reader(f))[1:]
            assert all(int(x[6])==0 and int(x[8])==1 for x in samples)
            extra=Counter(int(x[0]) for x in samples)
        assert dict(extra)=={r['index']:501 for r in raw['rows'] if not r['eligible'] and r['model']['stable']}
        assert q['other_success']==len(extra)
        stats.append(q)
        idx={x['index']:x for x in trace}
        for r in raw['rows']:
            assert r['seed'] not in seeds
            seeds.add(r['seed'])
            i=r['index'];m=r['model'];v=idx.get(i,{})
            outcome=v.get('kind','接触未达标' if m['caught'] else '未夹到')
            if not r['eligible']:outcome='独立稳接' if m['stable'] else '未评分'
            rows.append([key,i,r['eligible'],m['active'],m['stable'],outcome,m.get('first_loss_ms'),
                        v.get('radial'),v.get('angle'),v.get('speed'),r['state_sha']])
    assert len(set(x[-1] for x in rows))==len(rows)==256*len(names)
    assert not set(r['state_sha'] for r in ledger['groups']).intersection(x[-1] for x in rows)
    with (out/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('模型 序号 计分 主动夹回 稳接 结果 首次失力毫秒 横向毫米 角度偏差度 相对速度米每秒 脱手状态哈希'.split());w.writerows(rows)
    with (out/'timing.csv').open() as f:timing=list(csv.DictReader(f))
    ids={int(r['seed']) for r in timing}
    assert len(ids)==16 and not ids.intersection(seeds)
    ms=np.array([float(r['action_ms']) for r in timing])
    assert all(0<float(r['input_ms'])+float(r['gpu_ms'])<=float(r['action_ms'])+1e-6 for r in timing)
    b=stats[-1]
    lines=['# 多分支强化学习复核','',
        f"本轮独立随机撞脱 256 次，专家能稳接 {b['eligible']} 次。在这些记录中，模型主动夹回 {b['active']} 次，稳接一秒 {b['won']} 次（{b['rate']:.2%}）。另有 {b['other_success']} 次模型独立稳接。",'',
        '## 独立测试','',
        '对照数据只读取历史记录。本轮的脱手状态和随机种子均与历史测试不同。未评分表示专家没有找到达标解，不能据此判定物理上无法接住。独立稳接是未评分记录中模型成功的次数。','',
        '| 模型 | 主动夹回 | 稳接 / 计分 | 稳接率 | 95% 区间 | 未评分 | 独立稳接 | 全部稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for q,name in zip(stats,names.values()):
        l,h=wilson(q['won'],q['eligible'])
        lines.append(f"| {name} | {q['active']} | {q['won']}/{q['eligible']} | {q['rate']:.2%} | {l:.2%} 至 {h:.2%} | {q['unscored']} | {q['other_success']} | {q['won']+q['other_success']}/256 |")
    lines+=['','独立样本稳接率差值，以百分点表示。区间按 Newcombe–Wilson 计算，未做多重比较校正。','']
    for q,name in zip(stats[:-1],names.values()):
        diff,l,h=difference(b['won'],b['eligible'],q['won'],q['eligible'])
        lines.append(f'- 本次相对{name}为 {diff:+.2f}，95% 区间 {l:+.2f} 至 {h:+.2f}。'+('区间包含零，尚未确认增减方向。' if l<=0<=h else '需独立复验。'))
    lines+=['','### 分开看夹回和保持','',
        '| 模型 | 主动夹回 / 计分 | 夹回后稳住一秒 / 主动夹回 |',
        '|---|---:|---:|']
    for q,name in zip(stats,names.values()):
        lines.append(f"| {name} | {q['active']}/{q['eligible']}（{q['active']/q['eligible']:.2%}） | {q['won']}/{q['active']}（{q['won']/q['active']:.2%}） |")
    ref=stats[-2]
    lines+=['',f"相对上一轮，主动夹回率变化 {100*(b['active']/b['eligible']-ref['active']/ref['eligible']):+.2f} 个百分点，夹回后稳住的比例变化 {100*(b['won']/b['active']-ref['won']/ref['active']):+.2f} 个百分点。每个模型夹回的样本构成不同，无法仅凭这些比例判断控制能力的变化。",'',
        '## 接触结果和失败分析','',
        '| 模型 | 没夹到 | 接触未达标 | 夹回后触地 | 失力但未触地 | 横向偏差 mm | 角度偏差 ° | 相对速度 m/s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for q,name in zip(stats,names.values()):
        c=q['counts']
        lines.append(f"| {name} | {c.get('miss',0)} | {c.get('invalid',0)} | {q['ground']} | {q['gap']} | {q['distance']:.2f} | {q['angle']:.2f} | {q['speed']:.3f} |")
    lines+=['','后三项取有效主动夹回时的中位数。每组能夹回的记录不同。每次测试保持 80 克红球撞脱、至少 20 ms 完全脱离和最大间隙至少 1 mm 的要求。触地前主动开合重抓，接触后网络继续控制 10 步，再由原位置保持器接手。1 秒内每 2 ms 检查一次，首尾共 501 点持续双指受力且不触地。计分记录及模型独立成功记录均已按动作重放。','',
        '## 改了哪些动作','',
        '沿用上次的 750 条训练轨迹，固定专家历史观测，比较离线输出与原模型的差异。训练集动作变化不计作测试。前两项为归一化指令的平均绝对差值。','',
        '| 模型 | 平移差值 | 旋转差值 | 开合改变 / 4261 | 首步开合改变 / 750 | 夹回前最多三步开合改变 / 2236 |',
        '|---|---:|---:|---:|---:|---:|']
    for key,name in names.items():
        s=switch[key];a=s['all']
        assert [s[t]['count'] for t in ('all','first','final3')]==[4261,750,2236]
        lines.append(f"| {name} | {a['motion']:.5f} | {a['rotation']:.5f} | {a['switched']} | {s['first']['switched']} | {s['final3']['switched']} |")
    if focus or step:
        from focus_report129 import closing_notes
        if step:from report130 import training_notes
        else:from focus_report129 import training_notes
        lines+=closing_notes(ROOT,names,read)
        lines+=training_notes(info,ledger,all_won,all_lost,changed,grip_timing,ms)
        (out/'results.md').write_text('\n'.join(lines),encoding='utf8')
        return
    lines+=['','## 训练记录','',
        f"从原 16 层、宽度 512 的模型出发，使用 1,250 条不同训练轨迹，每次脱手从相同初始物理状态试 8 个分支，共 10,000 次。与上一轮抽取的 1,024 条训练轨迹及两次试跑分开。{mixed} 组有成有败，{all_won} 组全部成功，{all_lost} 组全部失败。初始动作有变化的组共 {changed} 组，首个闭爪指令时刻有差异的组共 {grip_timing} 组。未产生新的专家样本。",'',
        f"视觉、时序和动作网络都参与更新。每条分支只在稳接一秒时得 1 分，否则 0 分。结果确定为失败后提前结束训练分支。用同一脱手下另外 7 个分支的平均得分作基线，同组同分时不产生更新信号。PPO 裁剪范围为 0.85 至 1.15，附加 KL 约束。学习率为前次的 4 倍，平移和旋转探索标准差扩大到 2.5 倍，开合采样温度由 0.55 提至 0.95。共 {info['decisions']:,} 次决策，{info['rewards']} 次得到奖励，用时 {info['seconds']/60:.1f} 分钟。训练分支相关，不能作为独立成功率。",'',
        '10 组 80 个试跑分支的终局判定均经原评测逻辑检查。首次正式尝试在第 3 批触发策略一致性检查后停止。统一视觉批次和内存布局后从原模型重新训练，保留原检查标准。仅导出最后一批权重。','',
        '## 推理与证据','',
        '独立进程只加载一个 catch.pt。输入为 8 张间隔 20 ms 的 1024×1024 原生 RGB 图、8×54 维机器人观测和步号，输出 7 维动作。测试没有探索噪声，未使用仿真真值或专家标签作为模型输入。','',
        f"RTX 5070 预先逐帧传图，另抽 16 次新撞脱、{len(ms)} 次决策计时。取图至输出动作中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超 20 ms 共 {(ms>20).sum()} 次。仿真在推理时暂停，未验证实机。",'',
        '[测试明细](trials.csv) · [动作差异](action-diff.json) · [延迟](timing.csv) · [回归测试](tests.log) · [首次中断记录](first-run.log) · [训练实现](../../scripts/branch128.py) · [分支记录](../../results/heavy61_delivery/branch128/training.json) · [单文件权重](../../results/heavy61_delivery/branch128/catch.pt)','',
        '```powershell',r'.\.venv\Scripts\python.exe -m pytest tests/test_branch128.py tests/test_reinforce127.py -q',
        r'.\.venv\Scripts\python.exe scripts/action_diff128.py',r'.\.venv\Scripts\python.exe scripts/report128.py','```','']
    (out/'results.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main('--focus' in sys.argv,'--step' in sys.argv)
