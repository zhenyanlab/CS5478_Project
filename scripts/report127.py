"""Report only the first held-out reinforcement evaluation, with immutable baseline."""
from pathlib import Path
import csv,numpy as np
from collections import Counter
from verify127 import verify_training,read,sha
from metrics117 import difference,wilson
from report_contact16 import load_traces,med,subset

ROOT=Path('results/heavy61_delivery')
OUT=Path('output/rl127')

def collect():
    d=ROOT/'reinforce127'
    info=verify_training(d)
    logs=read(d/'training.json')
    history=logs['history']
    seen=set();seeds=set();rows=[];scores=[]
    for name in ['native16','reinforce127']:
        f=ROOT/name
        trace=load_traces(f,seen)
        active={r['index']:r for r in trace}
        data=read(f/'results.json')
        q=read(f/'checked.json')
        assert q['source']==sha(f/'results.json') and q['n']==len(data['rows'])==256
        assert len(trace)==q['active']
        with (f/'independent.csv').open(encoding='utf-8-sig') as stream:
            counts=Counter()
            for x in list(csv.reader(stream))[1:]:
                assert int(x[6])==0 and int(x[8])==1
                counts[int(x[0])]+=1
        assert dict(counts)=={r['index']:501 for r in data['rows'] if not r['eligible'] and r['model']['stable']}
        assert q['other_success']==len(counts)
        assert q['eligible']==sum(r['eligible'] for r in data['rows'])
        assert q['won']==sum(r['eligible'] and r['model']['stable'] for r in data['rows'])
        assert q['rate']==q['won']/q['eligible']
        q.update(ground=len(subset(trace,'触地')),gap=len(subset(trace,'短暂失力未触地')),
                 radial=med(trace,'radial'),angle=med(trace,'angle'),speed=med(trace,'speed'))
        assert q['won']+q['ground']+q['gap']==q['active']
        scores.append(q)
        for r in data['rows']:
            assert r['seed'] not in seeds
            seeds.add(r['seed'])
            i=r['index'];model=r['model'];t=active.get(i,{})
            outcome=t.get('kind','接触未达标' if model['caught'] else '未夹到')
            if not r['eligible']:outcome='独立稳接' if model['stable'] else '未评分'
            rows.append([name,i,r['eligible'],model['active'],model['stable'],outcome,model.get('first_loss_ms'),
                        t.get('radial'),t.get('angle'),t.get('speed'),r['state_sha']])
    assert len(set(r[-1] for r in rows))==512
    assert not {r['state_sha'] for r in logs['episodes']}.intersection(r[-1] for r in rows)
    with (OUT/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('模型 序号 计分 主动夹回 稳接 结果 首次失力毫秒 偏差毫米 角度偏差度 相对速度米每秒 脱手状态SHA256'.split());w.writerows(rows)
    with (OUT/'timing.csv').open() as f:timing=list(csv.DictReader(f))
    ids={int(r['seed']) for r in timing}
    assert len(ids)==16 and not ids.intersection(seeds)
    ms=np.asarray([float(r['action_ms']) for r in timing])
    assert all(0<float(r['input_ms'])+float(r['gpu_ms'])<=float(r['action_ms'])+1e-6 for r in timing)
    a,b=scores
    val,lo,hi=difference(b['won'],b['eligible'],a['won'],a['eligible'])
    lines=['# 16 层策略 · 一秒稳接奖励的强化学习微调','',
        f"微调后稳接 {b['won']}/{b['eligible']}（{b['rate']:.2%}），相对原权重为 {val:+.2f} 个百分点。独立样本差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+('区间跨零，暂时无法确定增减方向。' if lo<=0<=hi else '该结论仍需用新随机输入复验。'),'',
        '## 独立闭环测试','',
        '原组使用已完成的 256 条历史记录。微调组重新随机生成 256 次撞脱，没有复用原组或训练集的脱手状态。80 克红球撞击运动中的机械臂所持圆柱。只对专家能按标准接住的记录计分。专家未找到解的记录另列，不能据此判断物理上不可能。','',
        '| 权重 | 主动夹回 | 稳接 / 计分 | 稳接率 | 95% 区间 | 未评分 | 其中独立稳接 | 全部撞脱稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for title,q in zip(['原 16 层','PPO 微调'],scores):
        u,v=wilson(q['won'],q['eligible'])
        lines.append(f"| {title} | {q['active']} | {q['won']}/{q['eligible']} | {q['rate']:.2%} | {u:.2%} 至 {v:.2%} | {q['unscored']} | {q['other_success']} | {q['won']+q['other_success']}/256 |")
    lines+=['','| 权重 | 未夹到 | 接触未达标 | 夹回后触地 | 失力未触地 | 横向偏差 mm | 角度偏差 ° | 相对速度 m/s |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for title,q in zip(['原 16 层','PPO 微调'],scores):
        c=q['counts']
        lines.append(f"| {title} | {c.get('miss',0)} | {c.get('invalid',0)} | {q['ground']} | {q['gap']} | {q['radial']:.2f} | {q['angle']:.2f} | {q['speed']:.3f} |")
    lines+=['','偏差和速度取各组有效主动夹回时的中位数。两组样本构成不同。微调组的计分记录和模型独立稳接记录均已按原控制指令重放。','',
        '## 实际训练','',
        f"固定起点为原 1024×1024、16 层、宽度 512 的策略。先用独立的 32 条试跑。正式微调另抽取远程机保存的 1,024 条训练记录，重放至脱手，再用带随机探索的策略在 MuJoCo 闭环中追抓。未用验证或测试记录训练。共 {info['decisions']:,} 次决策，探索时 {info['rewards']} 次得到奖励。这个数不参与测试计分。",'',
        '完全脱离至少 20 ms，最大指垫间隙至少 1 mm，触地前主动开合夹回。接触后继续网络决策 10 步，随后由原位置保持控制器维持。每 2 ms 采样，一秒 501 点双指持续有效受力并且无触地才得 1 分。其他情况 0 分。没有距离、角度或速度奖励。','',
        f"采用 PPO 裁剪目标，概率比范围 0.85 至 1.15，附加 KL 更新约束。每批 32 条，以同批其余样本的平均奖励作基线。共 {len(history)} 批，{sum(x.get('steps',0) for x in history)} 次参数更新。视觉、时序和动作模块共同微调。无单独价值网络。保留最后一批权重，不按测试结果选轮。训练耗时 {info['seconds']:.1f} 秒，PyTorch 显存峰值 {info['peak_mib']} MiB。",'',
        '## 推理与复核','',
        '独立进程只加载一个 catch.pt。输入为连续 8 帧原生 1024 RGB、同步的 8×54 机器人观测及当前步号。输出 3 维平移、3 维旋转和 1 维夹爪开合。推理不加探索噪声。','',
        f"RTX 5070 提前逐帧传图，另抽 16 次新撞脱，{len(ms)} 次决策从取图到输出动作中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超过 20 ms 共 {int((ms>20).sum())} 次。耗时试验不计分，闭环仿真未注入计算延迟，未验证实机。",'',
        '[测试明细](trials.csv) · [延迟明细](timing.csv) · [回归记录](tests.log) · [微调实现](../../scripts/reinforce127.py) · [训练记录](../../results/heavy61_delivery/reinforce127/training.json) · [单文件权重](../../results/heavy61_delivery/reinforce127/catch.pt)','',
        '复核已有结果可运行以下命令。','',
        '```powershell',r'.\.venv\Scripts\python.exe -m pytest tests/test_reinforce127.py -q',
        r'.\.venv\Scripts\python.exe scripts/accept120.py results/heavy61_delivery/reinforce127 --verify',
        r'.\.venv\Scripts\python.exe scripts/report127.py','```']
    (OUT/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':collect()
