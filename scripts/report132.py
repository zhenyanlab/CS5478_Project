"""One independent draw for V132, historical V128 results and offline diagnostic details."""
from pathlib import Path
import csv,numpy as np,hashlib,json
from collections import Counter
from report127 import ROOT,read,sha,load_traces,med,subset,difference,wilson
from accept120 import verify_model
from focus_report129 import closing_notes

OUT=Path('output/mt132')
NAMES={'branch128':'V128','multi132':'V132'}
def trials(names=NAMES,out=OUT):
    seen=set();seeds=set();scores=[];rows=[]
    for folder,title in names.items():
        path=ROOT/folder
        checked=read(path/'checked.json')
        raw=read(path/'results.json')
        assert checked['source']==sha(path/'results.json') and raw['model']==sha(path/'catch.pt')
        assert checked['n']==len(raw['rows'])==256
        trace=load_traces(path,seen)
        assert len(trace)==checked['active'] and checked['won']==len(subset(trace,'稳接'))
        traces={t['index']:t for t in trace}
        with (path/'independent.csv').open(encoding='utf-8-sig') as f:
            samples=list(csv.reader(f))[1:]
        assert all(int(x[6])==0 and int(x[8])==1 for x in samples)
        assert Counter(int(x[0]) for x in samples)=={r['index']:501 for r in raw['rows'] if not r['eligible'] and r['model']['stable']}
        assert len(samples)==501*checked['other_success']
        loss=[]
        for r in raw['rows']:
            assert r['seed'] not in seeds
            seeds.add(r['seed']);i=r['index'];m=r['model'];t=traces.get(i,{})
            if r['eligible'] and m['active'] and not m['stable']:loss.append(m['first_loss_ms'])
            label=t.get('kind','接触未达标' if m['caught'] else '漏抓')
            if not r['eligible']:label='独立稳接' if m['stable'] else '未计分'
            rows.append([title,i,r['eligible'],m['active'],m['stable'],label,m.get('first_loss_ms'),
                         t.get('radial'),t.get('angle'),t.get('speed'),r['state_sha']])
        assert len(loss)+checked['won']==checked['active']
        checked.update(early=sum(v<=40 for v in loss),lost=len(loss),ground=len(subset(trace,'触地')),
                       radial=med(trace,'radial'),angle=med(trace,'angle'),speed=med(trace,'speed'))
        scores.append(checked)
    assert len(rows)==len(set(r[-1] for r in rows))==len(seeds)==len(names)*256
    with (out/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('模型 序号 计分 主动夹回 稳接 结果 首次失力毫秒 横向毫米 角度偏差度 相对速度米每秒 脱手状态哈希'.split());w.writerows(rows)
    return scores,seeds

def main():
    info=verify_model(ROOT/'multi132')
    q=read(OUT/'validation.json')
    assert q['weights']==info['weights']
    scores,seeds=trials()
    with (OUT/'timing.csv').open() as f:timing=list(csv.DictReader(f))
    keys=set(int(x['seed']) for x in timing)
    assert len(keys)==16 and not seeds.intersection(keys)
    ms=np.array([float(x['action_ms']) for x in timing])
    assert all(0<float(x['input_ms'])+float(x['gpu_ms'])<=float(x['action_ms'])+1.e-6 for x in timing)
    a,b=scores
    v,lo,hi=difference(b['won'],b['eligible'],a['won'],a['eligible'])
    lines=['# V132 多任务监督微调与闭环评测','',
        f"V132 在 {b['eligible']} 次计分撞脱中主动夹回 {b['active']} 次，稳接一秒 {b['won']} 次，稳接率 {b['rate']:.2%}。相对 V128 变化 {v:+.2f} 个百分点，差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+('区间包含零，无法确认有提升或退步。' if lo<=0<=hi else '结果仍需独立复验。'),'',
        '## 独立随机闭环','',
        'V128 读取已归档的测试，V132 使用新生成的 256 次物理撞脱。两个版本的种子和脱手状态均不重复，无配对。只在专家能主动稳接一秒的记录上计分。专家未找到解的记录单列为未计分，其中模型成功的另列为独立稳接。','',
        '| 模型 | 主动夹回 / 计分 | 夹回后稳住 | 稳接 / 计分 | 稳接率 | 95% 区间 | 未计分 | 独立稳接 | 全部稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in zip(NAMES.values(),scores):
        l,h=wilson(r['won'],r['eligible'])
        lines.append(f"| {name} | {r['active']}/{r['eligible']}（{r['active']/r['eligible']:.2%}） | {r['won']/r['active']:.2%} | {r['won']}/{r['eligible']} | {r['rate']:.2%} | {l:.2%} 至 {h:.2%} | {r['unscored']} | {r['other_success']} | {r['won']+r['other_success']}/256 |")
    lines+=['','运动中由 80 克红球撞脱，完全脱离至少 20 ms，指垫间隙最大值至少 1 mm。触地前主动开合夹回，双指持续受力且无触地，从首次有效夹持起每 2 ms 核对一次，满 1 秒共 501 点。接触后模型继续控制 10 步，再由原位置保持器接手。全部计分记录和未计分中的模型独立成功均已物理重放。','',
        '| 模型 | 漏抓 | 接触未达标 | 夹回后失稳 | 其中 40 ms 内失力 | 横向偏差 mm | 角度偏差 ° | 相对速度 m/s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in zip(NAMES.values(),scores):
        lines.append(f"| {name} | {r['counts'].get('miss',0)} | {r['counts'].get('invalid',0)} | {r['lost']} | {r['early']} | {r['radial']:.2f} | {r['angle']:.2f} | {r['speed']:.3f} |")
    lines+=['','后三列是有效主动夹回时的中位数，包含随即滑落的记录。各轮能夹回的样本构成不同。']
    lines+=closing_notes(ROOT,NAMES,read)
    lines+=['','## 表征误差和目标','',
        '为和上次诊断保持一致，各自冻结导出的单权重，在训练轨迹上用相同岭回归方法读取动作前的内部特征，在 500 条内部验证轨迹的 2,774 个追抓窗口上评估。表中为平均误差，包含读数方法本身的误差。这里读到的中心坐标和角度并非部署输出。','',
        '| 指标 | V128 | V132 | 目标 | 结果 |','|---|---:|---:|---:|---|']
    for label,j,threshold in [('当前中心 mm',0,3),('当前轴向 °',4,5),('40 ms 后中心 mm',2,6)]:
        before,after=[q[t]['all']['mean'][j] for t in NAMES.values()]
        lines.append(f"| {label} | {before:.2f} | {after:.2f} | < {threshold} | {'达到' if after<threshold else '未达到'} |")
    lines.append(f"| 一秒稳接率 | {a['rate']:.2%} | {b['rate']:.2%} | > 40% | {'达到' if b['rate']>.4 else '未达到'} |")
    lines+=['','上表 40 ms 的读数沿用历史诊断的全窗口口径。下表分别只用预测点早于夹回的样本拟合与评估。不同预测时长对应不同数量的有效窗口。','',
            '| 预测时长 | 验证窗口 | 位置误差 mm，V128 → V132 | 轴向误差 °，V128 → V132 |','|---|---:|---:|---:|']
    for p,r in zip(q['V128']['air'],q['V132']['air']):
        assert p['n']==r['n'] and p['ms']==r['ms']
        lines.append(f"| {p['ms']} ms | {p['n']} | {p['xyz']:.2f} → {r['xyz']:.2f} | {p['axis']:.2f} → {r['axis']:.2f} |")
    lines+=['','### 看得准是否也动得准','',
        '| 权重 | 合爪时中心误差 mm | 合爪时轴向误差 ° | 合爪一致 / 705 | 开合一致 / 2,774 | 平移指令差 | 旋转指令差 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name in NAMES.values():
        vq=q[name];c=vq['close']
        lines.append(f"| {name} | {c['mean'][0]:.2f} | {c['mean'][4]:.2f} | {c['agree']} | {vq['all']['agree']} | {vq['motion']:.5f} | {vq['rotation']:.5f} |")
    lines+=['','合爪时刻按专家指令由开转合确定。平移和旋转取全部追抓窗口中与专家归一化控制量的平均绝对差。以上均基于专家历史输入，无法说明模型在自身偏离专家轨迹后是否能纠正。']
    lines+=['','## 训练和模型选择','',
       '从 V128 开始，保留 16 层、宽 512 的结构和原归一化参数。只在训练时增加 27 维线性输出，利用 V128 训练集特征和对应真值初始化。包括当前三维中心、轴向、相对速度共 9 维，以及 20、40、60 ms 三个时长的位置和轴向共 18 维。相反轴向视为等价。各时长以当前夹爪坐标系为准，严格排除到达和超过首次双指夹持时刻的预测目标。仍可能包含单指接触。','',
       '动作和开合监督保留所有 156,916 个训练窗口。当前和未来各目标可用窗口依次为 56,916、46,916、36,916、27,031。位置以 20 mm 和 50 mm 分别归一化，轴向差以 0.35、速度以 0.5 m/s 归一化。动作、开合、当前位置、当前轴向各权重 1，相对速度、未来位置、未来轴向各 0.5。','',
       f"在 10,000 条训练轨迹上训练 4 轮，用时 {info['seconds']/60:.1f} 分钟，峰值显存分配 {info['gpu_MB']} MiB。按内部验证集动作损失选第 {info['best']} 轮。第 0 行为 V128 加初始化后的辅助头。辅助头只诊断该轮训练，导出时移除。",'',
       '| 轮次 | 动作损失 | 专家合爪时模型合爪 / 705 | 辅助头当前中心 mm | 当前轴向 ° | 40 ms 位置 mm |','|---|---:|---:|---:|---:|---:|']
    for r in info['history']:
        lines.append(f"| {r['epoch']} | {r['action']:.5f} | {r['close']} | {r['xyz0_mm']:.2f} | {r['axis0_deg']:.2f} | {r['xyz40_mm']:.2f} |")
    lines+=['','## 部署检查','',
        '独立进程只载入一份 catch.pt。输入是间隔 20 ms 的 8 张原生 1024×1024 全臂图像、8×54 维机器人观测和步号，输出三维平移、三维旋转和开合指令。专家与物理真值不进入策略输入。','',
        f"RTX 5070 逐帧预传，另测 16 次撞脱、{len(ms)} 条决策。取图到输出动作中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超 20 ms 共 {sum(ms>20)} 次。仿真在推理时暂停，未验证实机通信、执行器延迟或实际机器人。",'',
        f"权重 SHA-256 为 `{info['weights']}`。",'',
        '[单文件权重](../../results/heavy61_delivery/multi132/catch.pt) · [训练配置和各轮指标](../../results/heavy61_delivery/multi132/fit.json) · [仿真明细](trials.csv) · [验证明细](validation.csv) · [延迟](timing.csv) · [回归测试](tests.log) · [训练代码](../../scripts/train132.py) · [训练日志](train.log) · [试跑](pilot.log)','',
        '```powershell',r'.\.venv\Scripts\python.exe -m pytest tests/test_multi132.py tests/test_audit131.py -q',r'.\.venv\Scripts\python.exe scripts/score132.py',r'.\.venv\Scripts\python.exe scripts/report132.py','```','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
