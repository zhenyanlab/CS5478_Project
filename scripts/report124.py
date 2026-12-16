"""Read verified ablations without replaying or reusing a test draw."""
from pathlib import Path
from collections import Counter
import csv,json,numpy as np
from verify119 import sha,read,SHA
from metrics117 import difference,wilson
from report_contact16 import load_traces,subset,med

ROOT=Path('results/heavy61_delivery')
OUT=Path('output/loss124')
NAMES=dict(native16='原损失',pos124='位置',speed125='位置 + 速度',angle126='位置 + 速度 + 角度')

def summary():
    seen=set();num=set();checks={};metrics={};rows=[];audits=[];digest=None
    ref=read(ROOT/'native16/fit.json')
    assert sha(ROOT/'temporal119/catch.pt')==ref['source']==SHA
    for key,label in NAMES.items():
        dest=ROOT/key
        fit=read(dest/'fit.json')
        q=read(dest/'checked.json')
        results=read(dest/'results.json')
        assert fit['weights']==results['model']==sha(dest/'catch.pt')
        assert q['source']==sha(dest/'results.json')
        assert len(results['rows'])==q['n']==256
        assert fit['plan']==sha(ROOT/'forecast115/plan.json')
        for k in ['plan','cache_digest','cached_frames','parameters','train','validation','seed','source','epochs','width','layers','source_rgb','heads']:
            assert fit[k]==ref[k]
        if key!='native16':
            if digest is None:digest=fit['label_digest']
            assert digest==fit['label_digest'] and fit['focus']==31378
        np.testing.assert_allclose(fit['history'][0]['action'],ref['history'][0]['action'],rtol=0,atol=1e-6)
        assert fit['best']==min(range(1,5),key=lambda j:fit['history'][j]['action'])
        trace=load_traces(dest,seen)
        audit_rows=read(dest/'audit/replay.json')['rows']
        invalid=[r['model'] for r in audit_rows if r['category']=='invalid']
        q['reasons']=Counter(k for r in invalid for k in r['fail'])
        q['free_ms']=med(invalid,'free') if invalid else 0.
        assert len(invalid)==q['counts'].get('invalid',0)
        assert q['reasons']['free']==sum(x['free']<20 for x in invalid)
        assert q['active']==len(trace)
        by_id={r['index']:r for r in trace}
        q['ground']=len(subset(trace,'触地'));q['partial']=len(subset(trace,'短暂失力未触地'))
        assert len(subset(trace,'稳接'))==q['won']==q['active']-q['partial']-q['ground']
        q['restored']=sum(r['last100'] for r in subset(trace,'短暂失力未触地'))
        q['distance']=med(trace,'radial');q['angle']=med(trace,'angle');q['speed']=med(trace,'speed')
        q['pre_mm']=med(trace,'pre_mm')
        q['pre_angle']=med(trace,'pre_deg')
        counts=Counter()
        with (dest/'independent.csv').open(encoding='utf-8-sig') as f:
            for row in list(csv.reader(f))[1:]:
                assert int(row[6])==0 and int(row[8])>0
                counts[int(row[0])]+=1
        assert dict(counts)=={r['index']:501 for r in results['rows'] if not r['eligible'] and r['model']['stable']}
        assert len(counts)==q['other_success']
        for r in results['rows']:
            i=r['index'];m=r['model'];a=by_id.get(i,{})
            assert r['seed'] not in num
            num.add(r['seed'])
            kind=a.get('kind','接触未达标' if m['caught'] else '未夹到') if r['eligible'] else ('独立稳接' if m['stable'] else '未评分')
            rows.append([key,i,r['eligible'],kind,m['active'],m['stable'],m['ms'],m.get('first_loss_ms'),*[a.get(k) for k in ('radial','angle','speed','pre_mm','pre_deg')],r['state_sha']])
        assert q['won']==sum(r['eligible'] and r['model']['stable'] for r in results['rows'])
        assert q['active']==sum(r['eligible'] and r['model']['active'] for r in results['rows'])
        assert q['eligible']==sum(r['eligible'] for r in results['rows'])
        assert q['rate']==q['won']/q['eligible']
        checks[key]=q;metrics[key]=fit
        audits.append([key,fit['weights'],q['source'],sha(dest/'audit/replay.json'),sha(dest/'independent.csv')])
    assert len(num)==len(set(row[-1] for row in rows))==1024
    assert len(set(r[1] for r in audits))==4
    return checks,metrics,rows,audits

def make():
    checks,metrics,rows,audits=summary()
    OUT.mkdir(parents=True,exist_ok=True)
    for fname,titles,data in [
        ('trials.csv','实验 序号 计分 结果 主动夹回 稳接 首次接触或结束毫秒 首次失力毫秒 横向偏差毫米 角度偏差度 相对速度米每秒 接触前20毫秒横向偏差毫米 接触前20毫秒角度偏差度 脱手状态SHA256',rows),
        ('hashes.csv','实验 权重 试验记录 物理重放 独立成功明细',audits)]:
        with (OUT/fname).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(titles.split());w.writerows(data)
    report=['# 1024 全臂画面 · 16 层策略的损失函数对照','',
        '## 一秒稳接结果','',
        '每组按发生顺序记录 256 次独立随机撞脱。只比较专家能主动夹回并稳住 1 秒的记录。未评分中模型独立稳接的次数另列。原损失组取上一轮已完成的记录，新组各用全新随机输入。','',
        '| 损失 | 主动夹回 | 稳接 / 计分 | 稳接率 | 95% 区间 | 未评分 | 独立稳接 | 全部撞脱稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,name in NAMES.items():
        q=checks[key];n=q['eligible'];lo,hi=wilson(q['won'],n)
        report.append(f"| {name} | {q['active']}/{n} | {q['won']}/{n} | {q['rate']:.2%} | {lo:.2%} 至 {hi:.2%} | {q['unscored']} | {q['other_success']} | {q['won']+q['other_success']}/256 |")
    report+=['','独立样本稳接率差值，单位为百分点。采用 Newcombe–Wilson 95% 区间，探索性比较，未校正多重比较。','']
    for a,b in [('pos124','native16'),('speed125','pos124'),('angle126','speed125'),('speed125','native16'),('angle126','native16')]:
        x=checks[a];y=checks[b]
        v,l,h=difference(x['won'],x['eligible'],y['won'],y['eligible'])
        report.append(f"- {NAMES[a]} 相对 {NAMES[b]}，{v:+.2f}（{l:+.2f} 至 {h:+.2f}）。"+('区间跨零，尚无法确定增减方向。' if l<=0<=h else '区间未跨零，仍需复验。'))
    report+=['','## 失败与实际接触状态','',
        '| 损失 | 没夹到 | 接触未达标 | 夹回后触地 | 未触地但失力 | 其中最后 100 ms 已持续受力 |',
        '|---|---:|---:|---:|---:|---:|']
    for key,name in NAMES.items():
        q=checks[key];c=q['counts']
        report.append(f"| {name} | {c.get('miss',0)} | {c.get('invalid',0)} | {q['ground']} | {q['partial']} | {q['restored']} |")
    report+=['','接触未达标的原因可以重叠。完全脱离时长按每条记录中连续无接触的最长时段统计，不能视为发出开爪指令的时长。','',
        '| 损失 | 完全脱离不足 20 ms | 最大间隙不足 1 mm | 缺有效合爪指令 | 开度或重试未达标 | 未达标组完全脱离中位数 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for key,name in NAMES.items():
        q=checks[key];c=q['reasons']
        report.append(f"| {name} | {c['free']} | {c['gap']} | {c['no_close']} | {c['too_narrow']+c['retry']} | {q['free_ms']:.1f} |")
    report+=['','只统计主动夹回的轨迹。下表都是物理重放测得的中位数。横向偏差是夹爪中心到圆柱轴线的距离，夹持角度偏差是合爪方向偏离垂直于圆柱轴线的角度。各组能夹回的轨迹不同，不能只凭中位数判断成功率。','',
        '| 损失 | 夹回数 | 提前 20 ms 横向偏差 mm | 提前 20 ms 角度 ° | 接触偏差 mm | 接触角度 ° | 接触相对速度 m/s |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for key,name in NAMES.items():
        q=checks[key]
        report.append(f"| {name} | {q['active']} | {q['pre_mm']:.2f} | {q['pre_angle']:.2f} | {q['distance']:.2f} | {q['angle']:.2f} | {q['speed']:.3f} |")
    report+=['','## 训练设定','',
        '四组独立从 V119 初始化为相同的 16 层、宽度 512、8 头策略。使用同一 10,000 条训练轨迹和 500 条内部验证轨迹，分别为 156,916 和 7,774 个动作窗口。每组 4 轮，按验证动作损失最低选轮。各模型独立进程只加载一个 catch.pt，输入 8 帧原生 1024 RGB、8×54 个机器人观测及当前步号，输出 7 维动作。','',
        '新组从原始记录中提取双指第一次有效接触的真实时刻。共 31,378 个接触前决策，覆盖每条轨迹最后至多 3 步。用训练集拟合单步手部位移和转角对动作的局部响应，计算相对专家动作的变化。按剩余时间缩短不足一整步的影响。假设后续专家轨迹不变，忽略对圆柱轨迹的反作用。此为可求导近似，闭环结果另由 MuJoCo 实测。','',
        '各组保留平移旋转模仿和夹爪开合损失。原损失另加 0.25 倍当前偏差估计。位置组改用接触横向误差并加 0.10 倍当前偏差及 0.10 倍未来位置预测。速度组再加入 0.5 倍接触前平均相对速度项。角度组再加入 0.5 倍夹取角度正弦项。速度和角度项各含 0.10 倍辅助预测。主项分别以 20 mm、0.50 m/s、0.35 归一化，采用平滑 L1。未来 20、40、60 ms 的位置和轴向只作训练标签。开合指令仍直接模仿专家，切换时刻权重为 1.4 倍。速度仅经共享特征间接影响开合。','',
        '| 损失 | 选中轮次 | 验证动作损失 | 合爪同步 / 705 | 再开同步 / 212 | 训练秒 |',
        '|---|---:|---:|---:|---:|---:|']
    for key,name in NAMES.items():
        fit=metrics[key];h=fit['history'][fit['best']]
        report.append(f"| {name} | {fit['best']} | {h['action']:.6f} | {h['close']} | {h['reopen']} | {fit['seconds']:.1f} |")
    cal=metrics['pos124']['calibration']
    report+=['','### 训练时的近似指标','',
        f"单步响应系数仅使用训练轨迹的 {cal['samples']:,} 个追抓动作拟合。独立验证轨迹含 {cal['validation']:,} 个追抓动作，单步位移均方根误差为 {1000*cal['rmse'][0]:.2f} mm，转角误差约 {np.degrees(cal['rmse'][1]):.2f}°。下表是专家历史观测下的训练近似量均值，实际追抓结果见上方物理重放。",'',
        '| 损失 | 估计横向偏差 mm | 估计相对速度 m/s | 估计角度偏差 ° | 未来三时刻位置预测误差 mm |',
        '|---|---:|---:|---:|---:|']
    for key in ('pos124','speed125','angle126'):
        fit=metrics[key];h=fit['history'][fit['best']]
        report.append(f"| {NAMES[key]} | {h['proxy_mm']:.2f} | {h['proxy_mps']:.3f} | {h['proxy_deg']:.2f} | {h['future_mm']:.2f} |")
    report+=['',f"逐条检查四组共 {len(rows)} 条物理记录。已对 {sum(q['eligible'] for q in checks.values())} 条计分记录和 {sum(q['other_success'] for q in checks.values())} 条模型独立成功记录重放。80 克球撞脱，完全脱离至少 20 ms，间隙至少 1 mm。必须在触地前主动开合夹回。接触后继续网络控制 10 步，随后位置保持。按 2 ms 采样，一秒 501 点双指持续受力且无触地。推理耗时不计入仿真时钟。未做实机验证。",'',
        '## 复核','',
        '[逐条记录](trials.csv) · [文件校验值](hashes.csv) · [回归结果](tests.log) · [训练实现](../../scripts/train124.py) · [标签提取](../../scripts/label124.py)','']
    for key,name in NAMES.items():
        p=f'../../results/heavy61_delivery/{key}/'
        report.append(f'- {name}　[训练]({p}fit.json) · [计分]({p}checked.json) · [物理重放]({p}audit/replay.json) · [单文件权重]({p}catch.pt)')
    report+=['','完整回归使用独立临时目录。首次运行遇到 Windows 默认临时目录权限错误，记录见[首次运行](first-temp-error.log)。','',
        '```powershell',
        r'$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())',
        r'.\.venv\Scripts\python.exe -m pytest tests/test_loss124.py tests/test_native123.py tests/test_contact16.py tests/test_depth120.py tests/test_temporal119.py tests/test_black119.py -q --basetemp=$tempRoot',
        r'.\.venv\Scripts\python.exe scripts/report124.py','```','']
    (OUT/'results.md').write_text('\n'.join(report),encoding='utf-8')
if __name__=='__main__':make()
