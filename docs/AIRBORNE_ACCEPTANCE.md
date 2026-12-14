# 空中脱手再抓取验收（2026-12-07）

## 结论：目标任务尚未通过

用户明确要求的基础任务是空中脱手后的再抓取，台面抓取不算。
此前 `smoke_simulation.py` 仅为环境检查，不能作为业务验收证据。

本轮区分了两种时序：

| 场景 | 结果 | 证据 |
|---|---|---|
| 撞击后提前启动 Plan C，随后脱手并再抓住 | 3 次连续回放通过；无机械臂接触 60 ms，之后持稳 12 s，无地面接触 | `results/local_airborne_20261207/verified/` |
| 完全脱手后才启动 Plan C | 12 组配置，4 组形成可测试脱手状态，320 次搜索未得到稳定再抓取 | `results/local_airborne_20261207/strict_probe.log` |
| 成功样例再切回原名义控制器 | 约 2.446 s 后 `DROP_AFTER_HANDOFF` | `verified/summary.json` |

第一行是**早期恢复诊断**，不能包装成第二行的通过结果，也不是已训练模型推理或 `SUCCESS_NEW` 专家。
原先 18 项测试通过只表明该诊断及其误报拦截检查通过，不代表严格时序的任务成功。

## 早期恢复轨迹的实际时序

从空中持物状态开始，使用项目原有的 near-end grasp 初始化和物理稳定过程。
初始化会把物体放入手指框架；之后发射小球，连续执行物理仿真，不再改写物体位置或速度。

- 撞击后约 20 ms 就启动恢复，此时还有机械臂接触。
- 发球后约 38–98 ms，物体与整个机械臂没有接触；后续重新夹持。
- 原始接触数据按 2 ms 物理步记录；不仅检查夹爪受力，也检查物体与机器人、地面、小球的接触对。
- 12 s 持稳窗口内每个物理样本均为双侧夹持，地面接触样本为 0。
- 3 次回放从发球前开始连续运行；到原恢复入口的 qpos 重建误差均为 0。
- 同一初始状态关闭恢复动作，真实仿真发生地面掉落。
- 采用原 Plan C Oracle 的特权观测与选定参数，未训练任何模型。

视频：`verified/replay_1/airborne_recatch.mp4`；前两秒的 5 倍慢放：`verified/replay_1/recatch_slow_5x.mp4`。
每次回放均保存 `contacts.csv`、`replay.json`。视频重新打开核验帧数和末帧，首轮共 6660 个物理样本。

复跑早期恢复诊断：

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe scripts/smoke_airborne_recatch.py
```

配置：`config/simulation/airborne_recatch_smoke.yaml`。默认 3 次回放，首轮渲染，其他轮次仅验证物理与接触数据。
此命令成功只表示早期恢复诊断通过；输出 `post_detachment_trigger_verified` 明确记录是否已经脱手才启动，当前为 false。

## 严格时序的失败记录

检查脚本：`results/local_airborne_20261207/strict_probe.py`。
由原仓库 `impact_config_grid(PilotBudget(max_impact_configs=30), seed=20261020)` 构造配置。
测试索引为 4、22、2、5、6、7、8、9、11、12、13、15；索引只适用于此次重新生成的配置，不等同于缺失的历史同名成果。
恢复前持续保持原夹持指令，直到实际机器人接触数为 0 才捕获恢复入口。
可测试的四组各执行 80 个原有 Oracle 搜索候选，均未获得稳定双侧再夹持。
其余 8 组未构造出满足前置条件的根状态，不计为再抓取测试通过或成功。
搜索产物 `strict_search_*.pkl` 保留了根状态、候选与失败详情；未写入正式专家数据集。

这个有限搜索结果不证明任务不可解，也不代表历史基线错误；只能说明本地尚未复现严格触发条件下的成功轨迹。

## 测试与后续缺口

回归覆盖真实物理诊断、关闭恢复后的掉落对照、中文路径加载、地面掉落规则和专家分支。
拒绝把未发生脱手、触地后拾取、仅瞬时夹住或没有撞击的轨迹报告为本诊断成功。
测试日志和 JUnit XML：`results/local_airborne_20261207/regression.*`。

复跑：

```powershell
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force results/local_airborne_20261207/test_temp | Out-Null
$env:PYTEST_DEBUG_TEMPROOT = (Resolve-Path results/local_airborne_20261207/test_temp).Path
.\.venv\Scripts\python.exe -m pytest -q tests/test_airborne_recatch_smoke.py tests/test_model_loader.py tests/test_ground_drop.py tests/test_expert_branch_dispatch.py
```

复现原仓库的既有 Plan C 基线需要补齐：

- `results/diagnostics/ground_plan_c_final_success/raw/gbi_010__SUCCESS_NEW_expert.pkl`
- `results/diagnostics/ground_plan_c_final_success/raw/gbi_022__SUCCESS_NEW_expert.pkl`

它们是仓库文档指定的 golden 回放文件，但没有随 Git 提交。拿到原始产物后，应核对实际触发时序、连续轨迹和 `SUCCESS_NEW`，不能直接采用存储的成功标签。
如要检验训练后策略，另需模型 checkpoint 及其配套 IC/动作码本；本轮不以 Oracle 结果代替模型能力。
