"""V134 timing intervention, internal holdout and independent closed-loop scores."""
from report132 import ROOT,read,sha,verify_model,trials,wilson,difference,np,csv,Path
from check134 import load_labels,audit_labels,read_probe,OUT
import json

NAMES={'sequence133':'V133','lead134':'V134'}

def main():
    info=verify_model(ROOT/'lead134')
    q=read(OUT/'validation.json')
    assert info['weights']==q['weights']
    labels=audit_labels(*load_labels())
    (OUT/'labels.json').write_text(json.dumps(labels,indent=2),encoding='utf8')
    results,first,decisions=read_probe()
    scores,seeds=trials(NAMES,OUT)
    a,b=scores
    with (OUT/'timing.csv').open() as f:times=list(csv.DictReader(f))
    timing_seeds=set(int(r['seed']) for r in times)
    assert len(timing_seeds)==16 and not seeds.intersection(timing_seeds)
    assert all(0<float(x['input_ms'])+float(x['gpu_ms'])<=float(x['action_ms'])+1.e-6 for x in times)
    ms=np.array([float(x['action_ms']) for x in times])
    v,lo,hi=difference(b['won'],b['eligible'],a['won'],a['eligible'])
    lines=['# V134 提前判断合爪时机','',
        f"在专家能稳接的 {b['eligible']} 次新撞脱中，V134 主动夹回 {b['active']} 次，稳满一秒 {b['won']} 次，稳接率 {b['rate']:.2%}。比 V133 变化 {v:+.2f} 个百分点，差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+('区间包含零，尚无法确认改善或退步。' if lo<=0<=hi else '仍需用新的随机输入复验。'),'',
        '## 独立闭环验收','',
        'V133 读取历史记录。V134 在独立进程用真实连续图像验证单权重推理，再运行 256 次新随机撞脱，按出现顺序计数。两轮未复用种子和脱手状态。专家找不到稳接方案的记录不计分，其中模型成功的单列为独立稳接。差值区间按独立样本 Newcombe–Wilson 方法计算。','',
        '| 权重 | 主动夹回 / 计分 | 夹回后稳住 | 稳接 / 计分 | 稳接率 | 95% 区间 | 未计分 | 独立稳接 | 全部稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in zip(NAMES.values(),scores):
        l,h=wilson(r['won'],r['eligible'])
        lines.append(f"| {name} | {r['active']}/{r['eligible']} | {r['won']/r['active']:.2%} | {r['won']}/{r['eligible']} | {r['rate']:.2%} | {l:.2%} 至 {h:.2%} | {r['unscored']} | {r['other_success']} | {r['won']+r['other_success']}/256 |")
    lines+=['','V128 的历史结果为 37/111（33.33%）。成功需满足 80 克红球撞脱、完全脱离至少 20 ms、指垫最大间隙至少 1 mm、触地前主动开合夹回。双指持续受力且无触地，每 2 ms 核对一次，满一秒共 501 点。夹回后模型继续控制 10 步，再由原位置保持器接手。计分记录和独立成功均已重放。','',
        '| 权重 | 脱手后 20 ms 首次合爪 | 其中稳接 | 漏抓 | 接触未达标 | 夹回后失稳 | 其中 40 ms 内失力 | 横向偏差 mm | 角度偏差 ° | 相对速度 m/s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (folder,name),r in zip(NAMES.items(),scores):
        audit=read(ROOT/folder/'audit/replay.json')['rows']
        assert len(audit)==r['eligible']
        early=[x for x in audit if x['model']['close'][:1]==[20]]
        won=sum(x['category']=='stable' for x in early)
        lines.append(f"| {name} | {len(early)}/{len(audit)} | {won}/{len(early)} | {r['counts'].get('miss',0)} | {r['counts'].get('invalid',0)} | {r['lost']} | {r['early']} | {r['radial']:.2f} | {r['angle']:.2f} | {r['speed']:.3f} |")
    lines+=['','后三列为有效主动夹回时的中位数。独立测试中的运动和合爪动作都会变化，不能只凭合爪时刻解释结果。','',
        '| 权重 | 完全脱离不足 20 ms / 接触未达标 | 至少两次合爪 / 计分 | 多次合爪后稳接 / 多次合爪 |',
        '|---|---:|---:|---:|']
    for folder,name in NAMES.items():
        audit=read(ROOT/folder/'audit/replay.json')['rows']
        invalid=[x for x in audit if x['category']=='invalid']
        retries=[x for x in audit if len(x['model']['close'])>=2]
        lines.append(f"| {name} | {sum(x['model']['free']<20 for x in invalid)}/{len(invalid)} | {len(retries)}/{len(audit)} | {sum(x['category']=='stable' for x in retries)}/{len(retries)} |")
    lines+=['','完全脱离时间由每 2 ms 的接触记录计算。即使已经发了张开指令，圆柱仍可能碰着一侧手指。合爪次数按指令由开到合的次数统计。','',
        '## 为什么专家在 20 ms 合爪，圆柱仍可能掉下来','',
        '把专家在脱手后 20 ms 发出合爪指令的记录找出来，保留相同的机械臂六维指令，改为此后持续夹紧。所有原专家轨迹最终都能稳接，但部分轨迹中间还需要张开再夹。','',
        '| 数据 | 专家在 20 ms 合爪 | 持续夹紧可稳接 | 持续夹紧失败且原轨迹后续重试 | 专家此刻未合爪但改为合爪并持续夹紧也能稳接 |',
        '|---|---:|---:|---:|---:|']
    for title,key in [('训练','train'),('内部验证','validation')]:
        d=labels[key]
        lines.append(f"| {title} | {d['expert20']}/{d['start_n']} | {d['expert20']-d['failed_if_held']} | {d['failed_if_held']} | {d['alternate20']} |")
    lines+=['','所以需要区分发出合爪指令和接稳。某次合爪可能只是中途的一次尝试。上述对照不能证明每个失败样本都应推迟合爪。','',
        '## 怎么知道再等 20 毫秒能不能夹','',
        '从专家追抓中的每个决策点出发，在 MuJoCo 内保留之前的实际动作，后续沿用专家的六维平移和旋转指令。夹爪从当前开始张开，分别等 20、40 或 60 ms 再发出合爪指令，随后保持夹紧。未改变物体位置或速度。合爪指令发出和两指接触是两个时刻。','',
        '只标注发令时间早于专家首次夹回的选择。未覆盖的时间点不计算损失。重放允许追到专家夹回所在周期结束后 100 ms，若仍没能有效夹回则记 0。夹回后按原记录继续控制，不足一秒时用位置保持器补足。稳满一秒才记 1。失败只说明这条运动和开合方案未成功，换轨迹或再次尝试仍可能成功。','',
        '例如 109114001 在脱手后 20 ms 这个决策点，再等 20、40、60 ms 的结果依次为失败、失败、成功。109114028 在脱手时三个选项都能成功。同一次撞脱始终只是一条训练或验证轨迹。','',
        f"训练与内部验证合计重放 {labels['unique_replays']:,} 种不同的控制序列，包括逐条复现原始成功动作的 {labels['original']:,} 次。每条记录中相同的控制序列只重放一次。",'',
        '| 延时 | 训练正例 / 有效窗口 | 验证正例 / 有效窗口 | 仅用训练平均值 | 按步号和上一条夹爪指令 | V134 概率误差 | 分类正确率 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    train=labels['train']
    for i,r in enumerate(results):
        lines.append(f"| {r['ms']} ms | {train['positive'][i]}/{train['counts'][i]} | {r['positive']}/{r['n']} | {r['prior']:.4f} | {r['naive']:.4f} | {r['brier']:.4f} | {r['correct']/r['n']:.2%} |")
    hist=train['full_hist']
    lines+=['',f"只看训练中三个时间点都有效的 {sum(hist):,} 个窗口，其中 {hist[0]:,} 个全部失败，{hist[1]:,} 个只有一个可行，{hist[2]+hist[3]:,} 个有多个可行时机。不同窗口共享轨迹，不能视为独立测试次数。",'',
        '误差为预测成功概率与 0 或 1 之间的均方误差（Brier 分数），越低越好。两个简单对照的概率都只由训练数据统计。分类阈值为 0.5。不同延时的有效窗口不同。','',
        f"单看脱手当下，500 条验证记录中有 {first['positive']} 条在先张开、20 ms 后合爪并持续夹紧的条件下稳接。模型判断对 {first['correct']}/500，概率误差 {first['brier']:.4f}，简单对照 {first['naive']:.4f}。这衡量辅助预测，和模型实际闭环成功率分开统计。",'',
        f"按 0.5 阈值，{first['positive']} 个可行样本只识别出 {first['tp']} 个，误报 {first['fp']} 个。全部预测失败也能答对 {500-first['positive']}/500。预测分数的 ROC AUC 为 {first['auc']:.3f}，能区分部分难易程度，但直接按此阈值发令会错过大部分可行机会。部署没有使用这个阈值。",'',
        '把这 500 条记录按脱手时预测的 20 ms 合爪成功概率从低到高排序，每 100 条列一次实测值。这一步只用于诊断内部验证数据，不改变独立测试的抽取或计分方式。','',
        '| 概率排序 | 平均预测概率 | 按指定动作重放稳接 / 100 |','|---|---:|---:|']
    for j,(predicted,success) in enumerate(first['buckets']):
        lines.append(f"| {100*j+1}–{100*(j+1)} | {predicted:.1%} | {success} |")
    lines+=['','## 模型实际发出的指令','',
        '在 500 条内部验证记录上，给两个模型相同的专家历史观测。下表统计脱手后 20 ms 时模型当前开合动作，另列全程 705 个专家开转合时刻的一致次数。专家有时先尝试再调整，与专家一致不保证稳接。','',
        '| 权重 | 20 ms 发合爪 | 专家发合爪 | 同意专家开合 | 专家开但模型合 | 专家合但模型开 | 全程合爪一致 / 705 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,d in decisions.items():
        lines.append(f"| {name} | {d['close']} | {d['expert']} | {d['match']} | {d['closed_earlier']} | {d['open_instead']} | {q[name]['close']['agree']} |")
    lines+=['','## 训练和部署','',
        '与 V133 一样从 V128 开始微调，10,000 条训练轨迹、500 条内部验证轨迹，16 层宽 512。保留连续动作损失、当前开合损失和 27 维辅助监督。在同一网络内部新增三个仅训练用的预测值，损失增加 0.5 倍有效位置的平均二元交叉熵。未来指令和仿真结果只用于制作标签。仍按原验证动作损失选择权重。','',
        f"训练 {info['epochs']} 轮，用时 {info['seconds']/60:.1f} 分钟，GPU 峰值分配 {info['gpu_MB']} MiB。导出第 {info['best']} 轮。第 0 行是微调前。",'',
        '| 轮次 | 原验证动作损失 | 延时交叉熵 | 20 ms 概率误差 | 40 ms | 60 ms |','|---|---:|---:|---:|---:|---:|']
    for r in info['history']:
        lines.append(f"| {r['epoch']} | {r['action']:.5f} | {r['lead_bce']:.5f} | {r['brier20']:.4f} | {r['brier40']:.4f} | {r['brier60']:.4f} |")
    lines+=['','部署仅用一份 catch.pt。输入为 8 张间隔 20 ms 的 1024×1024 全臂 RGB 图、同步 8×54 维机器人状态与步号。输出平移、旋转、夹爪共 7 维。模型每 20 ms 重新判断，辅助头导出前移除，不直接按预报定时合爪。','',
        f"RTX 5070 预传图像，另测 16 次独立撞脱、{len(ms)} 条决策。从取图到输出指令中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超过 20 ms 共 {sum(ms>20)} 次。仿真在推理时暂停，未验证实机。",'',
        f"权重 SHA-256 为 `{info['weights']}`。",'',
        '[权重](../../results/heavy61_delivery/lead134/catch.pt) · [训练记录](../../results/heavy61_delivery/lead134/fit.json) · [闭环明细](trials.csv) · [预测明细](probabilities.csv) · [标签统计](labels.json) · [离线验证](validation.csv) · [耗时](timing.csv) · [回归测试](tests.log) · [重放代码](../../scripts/label134.py) · [训练代码](../../scripts/train134.py) · [训练日志](train.log) · [试跑](pilot.log)','',
        '```powershell',r'.\.venv\Scripts\python.exe -m pytest tests/test_timing134.py tests/test_multi132.py tests/test_sequence133.py -q',r'.\.venv\Scripts\python.exe scripts/score132.py --timing',r'.\.venv\Scripts\python.exe scripts/report134.py','```','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
