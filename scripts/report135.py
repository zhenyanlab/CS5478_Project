"""Audit decision switches on validation and separate random closed-loop outcomes."""
from report132 import ROOT,read,sha,verify_model,trials,wilson,difference,np,csv,Path
from check134 import load_labels
from train135 import choices,preference,torch
import json

NAMES={'lead134':'V134','choice135':'V135'}
OUT=Path('output/mt135')

def audit_decisions(names=NAMES,out=OUT):
    meta,jaw,valid,y,_=load_labels()
    prev=np.where(meta[:,1]==0,1,np.roll(jaw,1))
    options=choices(meta,prev,y)
    pref=preference(torch.tensor(options,dtype=torch.float32)).numpy()
    train=~valid
    with np.load(ROOT/list(names)[-1]/'timing.npz') as z:
        np.testing.assert_array_equal(z['options'],options[valid])
        np.testing.assert_array_equal(z['meta'],meta[valid])
        prob=z['estimates']
        prior=z['priors']
    losses=[]
    for j in range(3):
        ok=options[valid,j]>=0
        true=options[valid,j][ok]
        losses.append([len(true),int(true.sum()),float(((prior[j]-true)**2).mean()),
                       float(((prob[ok,j]-true)**2).mean())])
    agreement=[];decisions=[];m=meta[valid];p=pref[valid];old=prev[valid]
    for folder in names:
        with np.load(ROOT/folder/'features.npz') as f:
            np.testing.assert_array_equal(f['meta'],meta)
            assert str(f['model'])==sha(ROOT/folder/'catch.pt')
            close=f['act'][valid,6]>0
        decisions.append(close)
        keep=p>=0
        def count(mask):return int(mask.sum())
        agreement.append(dict(close20=count(close&(m[:,1]==1)),correct=count(keep&(p==close)),
            premature=count((p==0)&close),missed=count((p==1)&~close),
            pursue=count((p==0)&~close&(old<0)),reopen=count((p==0)&~close&(old>0)),
            hold=count((p==1)&close&(old>0)),catch=count((p==1)&close&(old<0))))
    before,after=decisions
    switch=dict(changed=int((before!=after).sum()),gain=int(((before!=after)&(after==p)).sum()),
                loss=int(((before!=after)&(before==p)).sum()))
    assert agreement[1]['correct']-agreement[0]['correct']==switch['gain']-switch['loss']
    with (out/'decisions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','tick','previous','expert','now','continue_open','reopen','preference',
                                  *[name.lower() for name in names.values()],'prob_now','prob_continue','prob_reopen'])
        w.writerows(np.c_[m[:,:2],old,jaw[valid],options[valid],p,before,after,prob])
    conflict=int((train&(pref>=0)&(pref!=(jaw>0))).sum())
    stats=dict(scores=agreement,losses=losses,switch=switch,conflict=conflict)
    (out/'choices.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    return agreement,losses,switch,conflict

def main():
    info=verify_model(ROOT/'choice135')
    q=read(OUT/'validation.json')
    assert info['weights']==q['weights']
    agreement,losses,switch,conflict=audit_decisions()
    scores,seeds=trials(NAMES,OUT)
    a,b=scores
    with (OUT/'timing.csv').open() as f:times=list(csv.DictReader(f))
    timing_seeds=set(int(r['seed']) for r in times)
    assert len(timing_seeds)==16 and not seeds.intersection(timing_seeds)
    assert all(0<float(x['input_ms'])+float(x['gpu_ms'])<=float(x['action_ms'])+1.e-6 for x in times)
    ms=np.array([float(x['action_ms']) for x in times])
    v,lo,hi=difference(b['won'],b['eligible'],a['won'],a['eligible'])
    lines=['# V135 用稳接结果训练开合决策','',
        f"在专家能稳接的 {b['eligible']} 次新撞脱中，V135 主动夹回 {b['active']} 次，稳满一秒 {b['won']} 次，稳接率 {b['rate']:.2%}。比 V134 变化 {v:+.2f} 个百分点，差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+('区间包含零，尚无法确认改善或退步。' if lo<=0<=hi else '仍需用新的随机输入复验。'),'',
        '## 独立闭环验收','',
        'V134 读取历史记录。V135 在独立进程用真实连续图像验证单权重推理，再运行 256 次新随机撞脱，按出现顺序计数。两轮未复用种子和脱手状态。专家找不到稳接方案的记录不计分，其中模型成功的单列为独立稳接。差值区间按独立样本 Newcombe–Wilson 方法计算。','',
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
        '| 漏抓记录 | 没有合爪 | 首次早于专家 | 首次与专家同刻 | 首次晚于专家 | 其中晚至少 60 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for folder,title in NAMES.items():
        misses=[x for x in read(ROOT/folder/'audit/replay.json')['rows'] if x['category']=='miss']
        gap=np.array([x['model']['close'][0]-x['expert']['close'][0] for x in misses if x['model']['close']])
        lines.append(f"| {title} | {len(misses)-len(gap)} | {sum(gap<0)} | {sum(gap==0)} | {sum(gap>0)} | {sum(gap>=60)} |")
    lines+=['','比较每次漏抓与同一撞脱中成功专家的首次合爪。两者移动轨迹可能不同，无法由此断言提前合爪就能成功。','',
        '## 学到了哪些动作','',
        '夹爪只有开和合两个指令。上一条已张开时再发开，含义是保持张开继续追赶。上一条夹紧时发开，含义是重新张开。机械臂同时预测三维移动和三维旋转。','',
        '用 V134 留下的 59,339 次物理重放，对照相同的六维运动指令。每个追抓时刻只比较以下两种有限方案。','',
        '1. 现在起持续夹紧。此前已经张开过，才有对应的重放。若最近几个周期一直在夹紧，则沿用上次由开到合时的同一条完整指令序列。','2. 继续张开或重新张开，再等 20、40 或 60 ms 合爪并持续夹紧。只看早于专家抓回时刻的发令选项，其中有一个能稳满一秒即视为此方案可行。','',
        '因此张开一侧最多有三个可选时间，持续合爪一侧只有一个，且没有覆盖先短暂合爪再重试的所有选择。失败只说明指定动作组合未成功。推理仍可反复开合。','',
        f"10,000 条训练轨迹共有 56,916 个追抓窗口。其中 18,953 个只有张开方案成功，5,240 个只有夹紧方案成功。训练中对这 24,193 个窗口的当前开合输出增加 0.65 倍二元交叉熵。{conflict:,} 个窗口的偏好与专家当前指令不同。保留专家动作损失，因为专家也可能先尝试再重试。两种都成功、都失败或缺少方案时不加偏好损失。",'',
        '## 指令对照','',
        '对 500 条内部验证轨迹使用相同的专家观测。只有一个方案稳接的窗口共 1,140 个。以下统计模型的实际开合输出，不能替代独立闭环成功率。','',
        '| 模型 | 选对 / 1140 | 仅张开方案可行却合爪 | 仅夹紧方案可行却张开 | 20 ms 发合爪 / 500 | 专家合爪时跟随 / 705 |',
        '|---|---:|---:|---:|---:|---:|']
    for title,r in zip(NAMES.values(),agreement):
        lines.append(f"| {title} | {r['correct']} | {r['premature']} | {r['missed']} | {r['close20']} | {q[title]['close']['agree']} |")
    lines+=['',f"在 2,774 个追抓窗口中，两个版本有 {switch['changed']} 个开合决策不同。其中 {switch['gain']} 个从不符合偏好变为符合，{switch['loss']} 个从符合变为不符合。其余变化没有明确偏好。",'',
        '| 模型 | 应继续张开 / 711 | 应重新张开 / 174 | 应从开转合 / 229 | 应保持夹紧 / 26 |',
        '|---|---:|---:|---:|---:|']
    for title,r in zip(NAMES.values(),agreement):
        lines.append(f"| {title} | {r['pursue']} | {r['reopen']} | {r['catch']} | {r['hold']} |")
    lines+=['','## 训练与验收','',
        '从与 V134 相同的 V128 权重出发，采用相同的 16 层、宽 512 网络和 4 轮训练。沿用 V134 的训练目标，另加上面的开合偏好损失和权重 0.25 的三个辅助预测损失。下表为内部验证集的概率均方误差，越小越好。辅助预测只在训练和离线验证使用。','',
        '| 方案 | 稳接 / 有效窗口 | 训练平均值误差 | 新模型概率误差 |','|---|---:|---:|---:|']
    for name,(n,ok,prior,model) in zip(('现在夹紧','继续张开','重新张开'),losses):
        lines.append(f"| {name} | {ok}/{n} | {prior:.4f} | {model:.4f} |")
    lines+=['',f"按原动作验证损失选择第 {info['best']} 轮。GPU 峰值分配 {info['gpu_MB']} MiB，训练 {info['seconds']:.1f} 秒。第 0 行是训练前。",'',
        '| 轮次 | 原验证动作损失 | 新辅助交叉熵 | 专家合爪时跟随 | 专家重新张开时跟随 |','|---|---:|---:|---:|---:|']
    for r in info['history']:
        lines.append(f"| {r['epoch']} | {r['action']:.5f} | {r['choice_bce']:.5f} | {r['close']}/{r['closes']} | {r['reopen']}/{r['reopens']} |")
    lines+=['','部署只用一份 catch.pt。输入为 8 张间隔 20 ms 的 1024×1024 全臂 RGB 图、同步 8×54 维机器人状态与步号。输出平移、旋转、夹爪共 7 维。推理不使用未来画面、专家真值或辅助预测头。','',
        f"另在 RTX 5070 上预传图像，测 16 次独立撞脱、{len(ms)} 条决策。取图到输出指令中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超过 20 ms 共 {sum(ms>20)} 次。仿真在推理时暂停，未验证实机。",'',
        f"权重 SHA-256 为 `{info['weights']}`。",'',
        '[权重](../../results/heavy61_delivery/choice135/catch.pt) · [训练记录](../../results/heavy61_delivery/choice135/fit.json) · [闭环明细](trials.csv) · [开合对照](decisions.csv) · [离线验证](validation.csv) · [耗时](timing.csv) · [回归测试](tests.log) · [训练代码](../../scripts/train135.py) · [训练日志](train.log) · [试跑](pilot.log) · [复查步骤](run.md)','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
