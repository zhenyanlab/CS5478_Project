"""V138 contact drift, performance and uncertainty. No model selection."""
import json
from report132 import ROOT,read,sha,verify_model,trials,difference,np,csv,Path
from report135 import audit_decisions

OUT=Path('output/mt138')
NAMES={'scratch137':'V137','joint138':'V138'}

def metrics(folder):
    data=read(folder/'results.json')
    audit=read(folder/'audit/replay.json')
    assert audit['source']==sha(folder/'results.json')
    groups={k:[] for k in ['active','stable','ground','interrupted']}
    for row in audit['rows']:
        i=row['index']
        trial=data['rows'][i]
        assert trial['eligible'] and trial['index']==i
        m=trial['model']
        if not m['active']:continue
        a=row['model']
        cmd=a['attempts'][-1][-1]
        end=a['contact'][-1]
        assert cmd['ms']==a['close'][-1] and m['ms']==end['ms']>cmd['ms']
        kind='stable' if m['stable'] else 'ground' if m['ground'] else 'interrupted'
        record=dict(index=i,kind=kind,closing_ms=cmd['ms'],contact_ms=end['ms'],
            duration_ms=end['ms']-cmd['ms'],command_mm=cmd['radial_mm'],contact_mm=end['radial_mm'],
            drift_mm=end['radial_mm']-cmd['radial_mm'],angle_deg=end['angle'],speed_mps=end['speed'],
            expert_mm=row['expert']['contact'][-1]['radial_mm'])
        groups['active'].append(record)
        groups[kind].append(record)
    return groups

def totals(folder):
    data=read(folder/'results.json')
    rows=[r['model'] for r in data['rows']]
    active=[m for m in rows if m['active']]
    assert len(rows)==256
    stable=sum(m['stable'] for m in active)
    ground=sum(m['ground'] for m in active)
    return (len(rows),sum(m['caught'] for m in rows),len(active),stable,ground,len(active)-stable-ground)

def fmt(group,key):
    return f"{np.median([r[key] for r in group]):.2f}" if group else '—'

def main():
    info=verify_model(ROOT/'joint138')
    val=read(OUT/'validation.json')
    assert info['weights']==val['weights']
    agreement,_,_,_=audit_decisions(NAMES,OUT)
    scores,seeds=trials(NAMES,OUT)
    a,b=scores
    v,lo,hi=difference(b['won'],b['eligible'],a['won'],a['eligible'])
    pre=info['pretraining']
    selected=info['history'][info['best']]
    with np.load(ROOT/'joint138/features.npz') as archive:
        meta=archive['meta']
    holdout=np.isin(meta[:,0],read(ROOT/'forecast115/plan.json')['validation'])
    near=(meta[:,2]>0)&(meta[:,2]<=60)
    assert int(near.sum())==info['contact_count']
    typical=np.median(meta[near&~holdout,2])
    truth=meta[near&holdout,2]
    reference=np.abs(truth-typical).mean()
    with (OUT/'timing.csv').open() as f:timing=list(csv.DictReader(f))
    timing_seeds={int(x['seed']) for x in timing}
    assert len(timing_seeds)==16 and not seeds.intersection(timing_seeds)
    assert all(0<float(x['input_ms'])+float(x['gpu_ms'])<=float(x['action_ms'])+1.e-6 for x in timing)
    ms=np.array([float(x['action_ms']) for x in timing])
    groups={name:metrics(ROOT/path) for path,name in NAMES.items()}
    rows=[dict(model=name,**record) for name,items in groups.items() for record in items['active']]
    with (OUT/'contact.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    for name,q in zip(NAMES.values(),scores):
        g=groups[name]
        assert len(g['active'])==q['active'] and len(g['stable'])==q['won'] and len(g['ground'])==q['ground']
    assert fmt(groups['V137']['ground'],'contact_mm')=='18.39'
    lines=['# V138 合爪过程与空中重抓验收','',
       f"V138 在专家能稳接的 {b['eligible']} 次中主动夹回 {b['active']} 次，连续稳住一秒 {b['won']} 次，稳接率 {b['rate']:.2%}。与 V137 历史成绩相差 {v:+.2f} 个百分点，独立样本差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+('区间包含零，暂不能确认提升或退步。' if lo<=0<=hi else '需要用新的随机输入复核。'),'',
       '## 全部撞脱','',
       '| 模型 | 撞脱 | 双指受力 | 有效夹回 | 连续稳住 1 秒 | 夹回后触地 | 失力未触地 |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for path,name in NAMES.items():
        lines.append('| '+name+' | '+' | '.join(map(str,totals(ROOT/path)))+' |')
    lines+=['','## 专家成功的记录','',
       '| 模型 | 计分 | 漏抓 | 首次接触无效 | 有效夹回 | 夹回后触地 | 失力未触地 | 稳接 | 稳接率 | 未计分 | 其中模型稳接 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,q in zip(NAMES.values(),scores):
        lines.append(f"| {name} | {q['eligible']} | {q['counts'].get('miss',0)} | {q['counts'].get('invalid',0)} | {q['active']} | {q['ground']} | {q['lost']-q['ground']} | {q['won']} | {q['rate']:.2%} | {q['unscored']} | {q['other_success']} |")
    lines+=['','V137 读取存档，V138 新抽 256 次独立物理撞脱。测试输入按发生顺序记录，不按场景分配。红球 80 克。专家未找到稳接解的记录不计模型失败。稳接要求触地前主动夹回，连续完全脱离至少 20 毫秒，最大间隙至少 1 毫米，夹回后每 2 毫秒检查，两指受力、无触地，共 501 点。','',
       '主成绩沿用首次双指受力判定。若首次受力无效，复查后续已记录的动作，找到首次合格夹回后继续物理重放至满一秒。复查仅作诊断，不加入成绩。','']
    for name,file in [('V137',OUT.parent/'mt137/failures/retry.json'),('V138',OUT/'retry.json')]:
        retry=read(file)
        assert len(retry)==scores[list(NAMES.values()).index(name)]['counts'].get('invalid',0)
        valid=[r for r in retry if r['found']]
        stable=[r['index'] for r in valid if r['found']['stable']]
        lines.append(f"- {name} 的 {len(retry)} 条首次接触无效记录中，{len(valid)} 条后来有效夹回，其中 {len(stable)} 条稳住一秒。")
    lines+=['','另以控制表重放，逐段核对连续脱离至少 20 毫秒且同一段间隙达到 1 毫米。','']
    for path,name in NAMES.items():
        rows=read(ROOT/path/'results.json')['rows']
        sep=read(OUT/('separation137.json' if name=='V137' else 'separation.json'))
        for who,title in [('expert','专家'),('model','模型')]:
            group=[r for r in sep if who in r]
            assert [r['index'] for r in group]==[r['index'] for r in rows if
                    (r['eligible'] if who=='expert' else r['model']['active'])]
            bad=[r['index'] for r in group if not r[who]['clear']]
            lines.append(f"- {name} {title}核对 {len(group)} 条，异常 {len(bad)} 条。"+(f"编号为 {bad}。" if bad else ''))
    lines+=['','## 从合爪发令到实际接触','',
       '下表为逐条轨迹的中位数。横向偏差为抓取中心到圆柱轴线的垂直距离。每条先计算偏差变化再取中位数。正值表示闭合过程中偏差变大。各组按结果事后统计，两版具体撞脱均不相同。','',
       '| 模型 | 结果 | 次数 | 发令偏差 mm | 夹回偏差 mm | 偏差变化 mm | 偏差变大次数 | 耗时 ms | 夹角偏差 ° | 相对速度 m/s |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,title in [('active','全部有效夹回'),('ground','随后触地'),('stable','连续稳接'),('interrupted','失力未触地')]:
        for name,g in groups.items():
            t=g[key]
            lines.append(f"| {name} | {title} | {len(t)} | {fmt(t,'command_mm')} | {fmt(t,'contact_mm')} | {fmt(t,'drift_mm')} | {sum(r['drift_mm']>0 for r in t)} | {fmt(t,'duration_ms')} | {fmt(t,'angle_deg')} | {fmt(t,'speed_mps')} |")
    lines+=['','## 如何解读','',
        '在夹回后又触地的记录中，V138 发令时偏差中位数更小，但 21 次中仍有 16 次在闭合过程中偏差变大。逐条计算的偏差增量中位数从 6.84 增至 7.59 毫米，实际夹回时的角度偏差从 8.40° 增至 13.27°。这组记录的接触偏差仍高于 6 毫米目标，不能据此认为闭合过程中的偏移已解决。','',
        'V138 正式稳接率的点估计较高，但首次无效后的补救稳接少于 V137。若只作敏感性检查，把补救重放结果也算上，V137 为 30/103，V138 为 27/99，排序反转。该检查没有重新运行在线策略，不作为新的正式成绩。建议保留 V137，后续先统一多次补救判定，再用独立随机输入检验闭合过程中的横向漂移与夹角。','',
        '## V138 训练','',
        '从随机参数开始，10,000 条训练，500 条内部验证。复用现有专家成功记录。辅助头在最后至多 3 个控制步学习距实际接触的时间、接触时的横向偏差向量、到接触的平均相对速度和角度偏差的正弦绝对值。用训练集标定的单步响应近似累积连续动作对接触位置、速度和角度的影响，并加强同期的开合监督。未使用强化学习。','',
        '响应近似在专家轨迹附近计算，不能替代闭环物理结果。验证损失用于选轮次，正式测试只测选定的一个模型。','',
        f"预训练三维位置平均误差从 {pre['motion'][0][0]:.2f} 降到 {pre['motion'][1][0]:.2f} 毫米。按原验证动作损失选取第 {info['best']} 轮。训练耗时 {info['seconds']:.1f} 秒，显存峰值 {info['gpu_MB']} MiB。",'',
        '| 轮次 | 验证动作损失 | 接触时间平均绝对误差 ms | 接触横向向量平均误差 mm | 平均相对速度误差 m/s |',
        '|---|---:|---:|---:|---:|']
    for x in info['history']:
        lines.append(f"| {x['epoch']} | {x['action']:.5f} | {x['time_mae_ms']:.2f} | {x['radial_mae_mm']:.2f} | {x['speed_mae_mps']:.3f} |")
    lines+=['',f"内部验证集中有 {len(truth)} 个决策窗口距离专家夹回不超过 60 毫秒。若一律预测训练集同类窗口的中位数 {typical:.0f} 毫秒，平均绝对误差为 {reference:.2f} 毫秒。选中轮次的辅助头为 {selected['time_mae_ms']:.2f} 毫秒。这里比较的是到专家接触还要多久，不能换算成自主合爪早晚或推理延迟。",'',
        '在 500 条内部验证记录中，只有 1,140 个窗口能直接比较现在合爪和张开后的成败。其余窗口不强行指定偏好。下表是逐窗口决策与有解分支的一致程度，不是整条轨迹的成功率。','',
        '| 模型 | 选中可稳接分支 | 应张开却夹紧 | 应夹紧却张开 | 20 毫秒后圆柱轴向估计平均误差 |',
        '|---|---:|---:|---:|---:|']
    for title,item in zip(NAMES.values(),agreement,strict=True):
        assert item['correct']+item['premature']+item['missed']==1140
        lines.append(f"| {title} | {item['correct']}/1140 | {item['premature']} | {item['missed']} | {val[title]['air'][0]['axis']:.2f}° |")
    lines+=['','轴向估计由训练分区拟合的线性读出器离线测量，限 20 毫秒后仍未接触的窗口。该读出器不随权重部署。实际夹持角度见物理接触表。','',
        '## 单权重推理','',
        '每 20 毫秒取最新连续 8 张 1024×1024 全臂图、同步 8×54 维机器人观测和步号。输出 3 维平移、3 维旋转和 1 维开合。训练辅助头、未来画面和仿真标签不参与部署。夹回后模型继续控制 10 步，随后原位置控制器保持。','',
        f"RTX 5070 预传图像测时另抽 16 次撞脱，共 {len(ms)} 次动作。取图到给出动作中位数 {np.median(ms):.2f} 毫秒，P95 为 {np.percentile(ms,95):.2f} 毫秒，超过 20 毫秒 {int((ms>20).sum())} 次。仿真时钟在推理期间暂停，未验证实机。",'',
        f"权重 SHA-256 为 `{info['weights']}`。",'',
        '[单一权重](../../results/heavy61_delivery/joint138/catch.pt) · [训练信息](../../results/heavy61_delivery/joint138/fit.json) · [闭环明细](trials.csv) · [接触偏差](contact.csv) · [补救复查](retry.json) · [动作对照](decisions.csv) · [验证明细](validation.csv) · [耗时](timing.csv) · [测试](tests.log) · [复查步骤](run.md)','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
    print('verified V138',b['won'],b['eligible'],info['weights'])
if __name__=='__main__':main()
