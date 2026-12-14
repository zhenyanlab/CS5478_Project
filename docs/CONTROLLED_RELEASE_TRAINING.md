# 第一版空中脱手再抓取策略

## 范围

这是独立、可从零运行的第一阶段课程，不依赖仓库缺失的历史 K47 码本、训练集或 checkpoint。它沿用 MuJoCo 机械臂模型、39 维状态观测和官方 `step_legal` 控制接口。

模型是随机初始化的两层 Transformer（宽度 64，4 个注意力头），输入最近 8 步的 39 维观测与上一步 7 维命令，学习 3 维平移命令。角速度固定为零，恢复时夹爪固定闭合。双指连续稳定接触 100ms 后交给固定保持控制器。不是大语言模型，也不是原论文完整策略。

本阶段仅有受控松手：初始水平持物，目标手部高度参数 0.63–0.67m，轴向偏移 ±1mm，打开夹爪 60ms；实际物体高度由初始化及沉降决定。使用仿真真值位置/速度，不使用摄像头。尚不代表碰撞打飞、任意姿态/质量/摩擦、真实机械臂、回到原姿态或 nominal 控制交接已经成功。

本课程使用独立指标 `CONTROLLED_RELEASE_12S`，不替代仓库要求包含 Precision/nominal 交接的 `SUCCESS_NEW`；报告中后者留空。

## 严格验收

1. 初始化先建立稳定的空中持物，录像包含持物、松手、自由下落、恢复与保持。
2. 从松手开始只能经官方 7 维命令推进连续物理；不得中途恢复快照、修改物体位置/速度或关闭地面碰撞。
3. 每个 2ms 物理步读取全部物体接触；连续至少 20ms 与机器人、地面均无接触，才允许启动策略。
4. 重新抓住后必须连续 12 秒双指接触，中途任何地面接触或数值异常均失败。结果包含所有评估场景，包括初始化失败和未触发场景。
5. 相同初始场景运行只闭合夹爪的对照，验证是否确实需要恢复运动。

## 可复现命令

在远端 `F:\CS5478_Project` 执行，解释器为 `.venv\Scripts\python.exe`：

```powershell
.venv\Scripts\python.exe scripts/train_controlled_release.py generate --out results/controlled_release_v1_20261208
.venv\Scripts\python.exe scripts/train_controlled_release.py train --out results/controlled_release_v1_20261208 --device cuda
.venv\Scripts\python.exe scripts/train_controlled_release.py evaluate --out results/controlled_release_v1_20261208 --split validation
.venv\Scripts\python.exe scripts/train_controlled_release.py evaluate --out results/controlled_release_v1_20261208 --split test --render
.venv\Scripts\python.exe -m pytest tests/test_controlled_release.py tests/test_model_loader.py tests/test_ground_drop.py -q
```

重新生成数据必须使用新目录，重新训练同一数据必须使用新的 `--model-dir`，避免覆盖已验收版本。模型只按验证集误差选择；测试集不参与训练或选权重。评估加载保存后的 checkpoint，默认 CPU 推理；优化在 CUDA 上进行，不允许静默退回 CPU。

默认划分为 32 个训练场景、8 个验证场景、12 个测试场景，按独立场景种子划分，不是把同一轨迹的相邻帧随机拆开。只有通过完整物理验收的专家轨迹进入监督数据，所有失败仍记录在 `demonstration_reports.json`。

## 证据与产物

- `manifest.json`：预先固定的场景划分。
- `dataset.npz` / `dataset_summary.json`：监督样本、所属场景和哈希。
- `model/best.pt`：验证集选出的模型。
- `model/training_report.json` / `learning_curve.json`：设备、随机初始化、真实参数变化、损失曲线与重载检查。
- `model/test_evaluation/summary.json`：全测试集成功率与闭合对照。
- 每个评估场景：`report.json` 和逐物理步 `contacts.csv`。
- 首个测试场景：`replay.mp4`、`recatch_slow_5x.mp4` 和 `final.png`，视频均解码首末帧核对。

## 2026-12-08 实际训练与闭环结果

远端输出：`F:\CS5478_Project\results\controlled_release_v1_20261208`。同名目录已取回本机 `results/`，可离线查看模型、视频、逐步接触记录和验收报告。

| 项目 | 实际结果 |
|---|---|
| 专家数据 | 40/40 轨迹通过；训练 32 场景/224 决策样本，验证 8 场景/56 决策样本 |
| 模型 | 70,659 参数，随机初始化，无预训练权重 |
| 训练设备 | RTX 5070，PyTorch 2.11.0+cu128，实际 CUDA 优化 |
| 训练 | 400 epoch，选验证误差最低的 epoch 398；优化约 4.35s，完整物理数据验收耗时更长 |
| 验证监督 MSE | 0.33131665 → 0.00004420172 |
| 参数与保存 | 权重确实改变；独立重载结果误差 0 |
| 验证闭环 | 学习策略 8/8，单纯闭合 0/8 |
| 独立测试闭环 | 学习策略 12/12，单纯闭合 0/12；全部场景保留在分母中 |
| 严格脱手 | 所有成功场景在第一次恢复动作前连续 54ms 无接触 |
| 抓回后的保持 | 每次连续双指接触 ≥12s，每 2ms 检查；全程零地面接触 |

这说明第一版模型在上述狭窄、同分布课程中有效，12/12 不是任意场景成功率。训练只观察恢复的短时间段，长期保持由固定控制器完成。没有强化学习训练，也没有完成原仓库 `SUCCESS_NEW`。

最终权重 SHA256：`b617730c4537c08bd4e49d17e725b03be9b4930824a6409df7dc3915e27fdf0b`。

首场景 `model/test_evaluation/5101-0000_learned/replay.mp4`：615 帧、50fps、12.30s，完整物理连续录像；同目录 `recatch_slow_5x.mp4` 为前 2 秒的 5 倍慢放。已查看脱手、再抓取和最终保持帧。完整验收、源文件哈希和回归结果保存在 `acceptance.json`。

最终远端回归 **27 passed，0 failed，0 skipped（27.38s）**，覆盖严格门控/失败判据、真实连续物理和闭合对照、模型加载、Unicode 资源加载、地面掉落以及已有空中诊断回归。该项目是仿真命令行流程，真实端到端验收为“生成轨迹 → CUDA 训练 → 保存/独立加载 → 物理闭环评估 → 录像与逐步记录”，没有网页业务或真实机器人测试。

取回后另外独立读取所有 12 条成功轨迹的 CSV：时间连续、策略前完全无接触 ≥20ms、末段连续双指握持 ≥12s、全程零地面接触均通过。8 个关键源文件和模型/数据 SHA256 与远端一致，4 个模型/对照视频均解码首末帧，本机也成功加载实际训练权重并推理。见 `delivery_verification.json`。

过程记录保留于 `results/selftrain_20261207/PROGRESS.md`，包含不成功的控制参数搜索记录，不用它们替代最终模型评估。
