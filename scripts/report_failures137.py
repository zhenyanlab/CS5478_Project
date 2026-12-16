"""Build the per-release failure ledger using only archived V137 and diagnostic traces."""
from failures137 import OUT,ROOT,read,digest,np,json,csv,MASKS
from collections import Counter

KINDS={'stable':'连续稳接','ground':'再脱手触地','detached':'再脱手后恢复','interrupted':'短暂失力仍接触',
       'invalid':'首次接触无效','miss':'漏抓'}
TITLES=['原模型','平移','旋转','开合','平移和旋转','平移和开合','旋转和开合','完整专家','最初 20 毫秒','最初 40 毫秒']

def classify(r,c):
    m=r['model']
    if not m['caught']:return 'miss',None
    if not m['active']:return 'invalid',None
    assert c.shape==(501,4)
    ok=(c[:,3]>0)&(c[:,1]==0)
    assert m['stable']==bool(ok.all()) and m['ground']==bool(c[:,1].any())
    lost=(c[:,0]==0)&(c[:,1]==0)
    change=np.diff(np.r_[0,lost,0])
    span=int(2*max(np.flatnonzero(change<0)-np.flatnonzero(change>0),default=0))
    if ok.all():return 'stable',span
    if c[:,1].any():return 'ground',span
    assert ok[-1]
    return ('detached' if lost.any() else 'interrupted'),span

def main():
    raw=read(ROOT/'results.json')
    diag=read(OUT/'replay.json')
    audit=read(ROOT/'audit/replay.json')
    assert digest(ROOT/'results.json')==diag['source']==audit['source']
    paired={r['index']:r for r in diag['cases']}
    original={r['index']:r for r in audit['rows']}
    retry={r['index']:r for r in read(OUT/'retry.json')}
    assert len(retry)==27 and len(original)==len(paired)==103
    totals=[Counter(),Counter(),Counter()]
    ledger=[];compare=[];replacements=[];cross=[];matched={};records=[]
    for r in raw['rows']:
        i=r['index'];m=r['model']
        with np.load(ROOT/'eval'/raw['run']/f'{i}.npz') as z:
            kind,span=classify(r,z['model_hold'] if m['active'] else None)
        for j in (0,1 if r['eligible'] else 2):totals[j][kind]+=1
        ledger.append([i,int(r['eligible']),KINDS[kind],int(m['caught']),int(m['active']),int(m['stable']),m.get('first_loss_ms'),span])
        if not r['eligible']:continue
        p=paired[i];a=original[i]['model'];exp=original[i]['expert'];ex=exp['contact'][-1]
        assert kind==p['branches']['original']['kind']
        if kind=='miss':
            cur=p['matched'];basis='专家夹回的同一时刻'
        else:cur=a['contact'][-1];basis='各自首次双指接触'
        matched.setdefault(kind,[]).append([[x[k] for k in ('radial_mm','speed','angle')] for x in (cur,ex)])
        flag=retry[i]['found'] if i in retry else None
        check='未发现后续有效重抓' if i in retry else ''
        if flag:check='后续稳满一秒' if flag['stable'] else '后续重抓再失力'
        compare.append([i,KINDS[kind],basis,a['ends'],exp['ends'],','.join(map(str,a['close'])),','.join(map(str,exp['close'])),
            a['free'],m.get('gap_mm'),','.join(a['fail']),*matched[kind][-1][0],*matched[kind][-1][1],check,
            flag['ms'] if flag else None,flag['loss'] if flag else None])
        replacements.append([i,*[KINDS[p['branches'][k]['kind']] for k in MASKS]])
        records.append(p['branches'])
    def table(file,header,rows):
        with (OUT/file).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    table('all256.csv','编号 计分 结果 双指受力 有效夹回 稳接 首次失力间隔ms 夹回后最长无机器人及地面接触ms'.split(),ledger)
    table('diagnosis.csv','编号 结果 比较基准 模型首事件ms 专家夹回ms 模型合爪ms 专家合爪ms 完全脱离ms 最大间隙mm 未达标原因 模型偏差mm 模型相对速度m每秒 模型角度偏差度 专家偏差mm 专家相对速度m每秒 专家角度偏差度 补救复核 后续有效夹回ms 后续失力间隔ms'.split(),compare)
    table('replacement.csv',['编号',*TITLES],replacements)
    for k,title in zip(MASKS,TITLES):
        original_ok=np.array([r['original']['kind']=='stable' for r in records])
        ok=np.array([r[k]['kind']=='stable' for r in records])
        cross.append([title,int(ok.sum()),int((ok&~original_ok).sum()),int((~ok&original_ok).sum()),
                      sum(bool(r[k].get('timeout')) for r in records)])
    counts=[dict(c) for c in totals]
    (OUT/'counts.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
    lines=['# V137 为什么没接稳','',
        '最值得先改的是平移追赶与合爪时机的配合。另一项独立问题是评测在第一次双指接触时就锁定了判定，即使这次接触还不够资格。只改旋转或统一推迟合爪都缺少依据。','',
        '## 256 次初始撞脱，83 次有效夹回','',
        '| 结果，互不重叠 | 全部 | 专家有解，计分 | 专家未找到解，不计分 |','|---|---:|---:|---:|']
    for key,name in KINDS.items():lines.append(f'| {name} | {totals[0][key]} | {totals[1][key]} | {totals[2][key]} |')
    lines+=['| 合计 | 256 | 103 | 153 |','',
        '模型发生双指受力 115 次，其中有效夹回 83 次。夹回后 36 次至少有一个 2 毫秒采样点完全离开机器人且未接触地面，其中 34 次后来触地。另两次分别为编号 47、247，最长无接触 12、22 毫秒，随后恢复。这个计数描述无接触现象，未按初次撞脱的间隙和时长门槛认定新撞脱。19 次受力短暂中断但未完全离开机器人。28 次连续稳满一秒，其中 5 次是模型独立成功。','',
        '正式稳接率仍为 23/103（22.33%）。只分析专家在同一次撞脱中已经证明能稳接的 103 条。其余 153 条不能用来认定模型失败或题目无解。','',
        '## 80 次未通过验收的具体情况','',
        '1. **16 次漏抓。** 在专家首次夹回的同一仿真时刻，模型有 15 次横向偏差更大，15 次相对速度更大。16 次中只有 4 次首次合爪比专家晚，13 次末次合爪比专家晚。后者可能是补救尝试，不能解释为第一次合爪普遍过晚。','',
        '2. **27 次首次接触不合格。** 其中 22 次连续完全脱离不足 20 毫秒。其余 5 次中，4 次接触时正发张开指令，1 次最大间隙不足 1 毫米。22 次在脱手后 20 毫秒首次合爪，另 5 次在 2 至 4 毫秒内就再次双指受力，尚未发过合爪指令。稳接的 23 次里也有 19 次在 20 毫秒合爪，固定推迟不一定更好。','',
        '3. **23 次有效夹回后触地。** 22 次模型在双指接触时偏离圆柱轴线的距离大于专家。相比夹回后强制夹紧，更应检查接触前的几步平移和合爪是否对准。','',
        '4. **14 次短暂失力后恢复。** 一秒内未触地、未完全离开机器人，最终双指恢复受力，但仍未通过连续 501 点验收。角度偏差值得复查，单独修正角度的物理重放没有带来净收益。','',
        '| 原结果 | 横向偏差 mm | 相对速度 m/s | 偏离垂直方向的角度 ° |','|---|---:|---:|---:|']
    for k in ('miss','ground','interrupted','stable'):
        vals=np.median(matched[k],axis=0)
        lines.append('| '+KINDS[k]+' | '+' | '.join(f'{a:.3f} / {b:.3f}' for a,b in vals.T)+' |')
    lines+=['','每格按模型 / 专家给出中位数。横向偏差为夹爪抓取中心到圆柱轴线的垂直距离。漏抓对齐专家夹回的同一时刻，其他组比较各自首次双指受力时刻，两个时刻不一定相同。这些是物理轨迹差异，不能直接等同于视觉定位误差。','',
        '## 首次接触是否掩盖了补救动作','',
        '原评测遇到首次双指受力即退出追抓判定，即使接触不合格。模型仍会输出后续 10 条动作，但原代码不会寻找下一次合格夹回。27 条无效接触轨迹中，14 条后来再次双指受力并在原一秒末夹持、全程未触地。进一步按原始记录重放全部 27 条，查找首次满足条件的后续夹回，结果如下。','',
        '| 编号 | 初次接触 ms | 后续有效夹回 ms | 连续脱离 ms | 对应间隙 mm | 一秒结果 |','|---|---:|---:|---:|---:|---|']
    for i,row in retry.items():
        f=row['found']
        if f:
            result='通过' if f['stable'] else f"{f['loss']} ms 后失力"
            lines.append(f"| {i} | {row['first_ms']} | {f['ms']} | {f['free_ms']} | {f['gap']:.2f} | {result} |")
    lines+=['','11 条存在后续有效夹回，其中 7 条通过一秒复核。编号 79、126 的合格脱离区间出现在初次无效接触之前，另 5 条通过记录在初次接触后也有新的合格脱离区间。对每条只检查首个合格夹回，失败后不能挑后面的成功片段替换。保留原来的控制和交接时刻，最后沿原位置保持器延长仿真。结果是对计分逻辑的诊断，未改历史成绩。','',
        '## 从同一次脱手替换控制指令','',
        '把同一时刻的部分动作换成成功专家记录中的控制量，其他通道保持原样。每条都重新走物理控制器，检查撞脱状态哈希，核对原模型与完整专家基准。下表只作离线诊断。','',
        '| 替换内容 | 稳接数 / 103 | 原失败变稳接 | 原稳接变失败 | 指令用尽仍未接住 |','|---|---:|---:|---:|---:|']
    for row in cross:lines.append('| '+' | '.join(map(str,row))+' |')
    lines+=['','一起替换平移和开合救回 26 条，同时损失原来成功的 12 条。救回记录中有 18 条单换平移或单换开合都无法救回。原 80 条失败中有 35 条在上述单通道组或两组替换中均未稳接。这些现象支持研究配合问题，但混用两套轨迹会改变后续状态，不能把 37/103 当成新模型的成功率。','',
        '重放按脱手后的 20 毫秒指令时钟对齐。模型使用原追抓指令和已有的 10 条接触后动作，漏抓只有触地前的动作。专家使用原追抓指令，之后接原专家的位置保持指令。替换时以可用模型序列为限，候选轨迹接触后执行剩余指令，再按实际位置保持。未接住且指令耗尽的记录单列，不能推断再多给时间也接不住。','',
        '## 建议的改进顺序','',
        '1. 先修复首次无效接触导致过早结束计分的问题。保持 20 毫秒、1 毫米、主动开合和连续一秒的标准。无效接触后继续跟踪，首次合格夹回开始检查，中途失力仍算失败。','2. 优先用合爪前连续图像和机器人状态，联合预测接触时的横向偏差、相对速度和动作。让训练比较成套的平移、旋转、合爪动作，而非只改一个通道或固定等待时间。','3. 在训练数据中另做模型走偏后的补救示范。只用训练集重放分支，保留能稳接一秒的纠偏动作，历史测试记录不入训练。推理保持单模型、单权重。','4. 评测规则和模型改动分开验证。对每版重新随机撞脱，单列漏抓、接触无效、失力未落地、再次触地、专家无解和模型独立成功。','',
        '[全部 256 条](all256.csv) · [103 条逐条对照](diagnosis.csv) · [指令替换](replacement.csv) · [补救复核](retry.json) · [回归结果](tests.log) · [合爪前](../preclose/report.md) · [夹回后](../hold/report.md)','',
        '```powershell','python scripts/failures137.py','python scripts/retry_audit137.py','python scripts/report_failures137.py','python -m pytest tests/test_failures137.py -q','```']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
