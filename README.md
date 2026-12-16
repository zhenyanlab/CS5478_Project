# CS5478 grasp recovery

## V119 至 V142 实验回顾

[测试报告 PDF](output/pdf/CS5478-V119-V142-review.pdf) · [24 组结果与校验值 CSV](output/pdf/CS5478-V119-V142-review.csv)

共核对 6,656 次独立随机撞脱，专家能稳接的 2,723 次纳入评分。原始统计中 V119 稳接 63/205，V128 稳接 37/111，差异尚不足以确认提升。报告第 7 页另列对首次接触无效记录的补抓复核。计入后续补抓后，V141 微调模型稳接 22/93，V142 从零训练模型稳接 25/106。两版使用不同的训练数据和训练计划。

* [V142 训练](scripts/train142.py) 从随机初始化开始，只用运动与开合损失。需要另外准备训练机的 `forecast115` 数据分片、`native123` 图像缓存和示例。训练目录中的历史数据须按原始校验值保存。
* [1024 图像推理](scripts/predict123.py) 需要一份对应的模型权重、连续 8 帧 RGB、同步机器人观测和步号。V119 仍使用下方的 256 图像推理入口。
* [闭环验收](scripts/accept120.py) 和 [报告生成](scripts/review119_142.py) 依赖本地实验存档。仓库不包含新增训练集、逐帧缓存和 V120 之后的权重。CSV 中的来源路径用于在完整存档中定位原始记录。

安装下方依赖后，在项目根目录可运行 `python -m pytest tests/test_temporal119.py tests/test_simple141.py tests/test_scratch142.py -q -rs`。缺少外部实验存档时，依赖这些存档的用例会显示跳过。完整闭环验收还需要 MuJoCo Menagerie 的 Panda 模型及原始实验记录。

## 当前稳定版 V119

**[相对原仓库的修改与最终测试报告](docs/CS5478-V119.md) · [PDF](output/pdf/CS5478-V119.pdf)**

在 MuJoCo 的 512 次随机撞脱中，专家可稳接 205 次，V119 在其中稳接 63 次（30.73%）。其余 307 次单列，其中模型独立稳接 4 次。只加载 [catch.pt](results/heavy61_delivery/temporal119/catch.pt)。输入为 8 帧 256×256 全臂 RGB、8 组 54 维同步观测和控制步号，输出 7 维动作。空中夹回后须连续稳住 1 秒。

[连续四轮演示](results/heavy61_delivery/temporal119/continuous/continuous-detail.mp4) · [原速](results/heavy61_delivery/temporal119/continuous/continuous.mp4) · [在用训练数据](results/heavy61_delivery/forecast115/parts-1GB/parts.csv)

在项目根目录用 Python 3.11 运行。第一条推理命令只依赖 NumPy 与 PyTorch。后两条复核随仓库交付的仿真记录和模型，完整训练数据包需另备。训练机可额外使用 `verify119.py` 的 `--full` 选项校验全部数据。续训从 V119 权重开始，旧版初始化权重已清理。

```powershell
python -m pip install -r requirements-local.txt torch pillow
$v = 'results/heavy61_delivery/temporal119'
python -I scripts/predict114.py "$v/catch.pt" "$v/example.npz"
python scripts/verify119.py $v
python -m pytest tests/test_temporal119.py -q
```

## 原始课程项目说明

A MuJoCo Panda recovers a cylinder after a disturbance, then either hands the object to the nominal controller or runs the Precision Oracle before that handoff. Control is a legal 7D action at 20 ms. Runtime observations are 39D. Task success for a new expert is **SUCCESS_NEW**. **SUCCESS_12S** is recorded separately and does not replace it. On `GROUND_SCENE`, a latched **GROUND_DROP** is terminal.

The authoritative Oracle is `data_generation/oracles/precision/state_machine.py`. Plan A, B, and C stage-1 search stays in `data_generation/oracles/plan_{a,b,c}/`. Expert generation has six branches, selected by id:

| Branch | Meaning |
|---|---|
| `A_STABLE_DIRECT_HANDOFF` | Plan A stable grasp, then direct HANDOFF |
| `A_STABLE_PRECISION` | Plan A stable grasp, then Precision |
| `B_STABLE_DIRECT_HANDOFF` | Plan B stable grasp, then direct HANDOFF |
| `B_STABLE_PRECISION` | Plan B stable grasp, then Precision |
| `C_RECATCH_DIRECT_HANDOFF` | Plan C recatch, then direct HANDOFF |
| `C_RECATCH_PRECISION` | Plan C recatch, then Precision |
| `D_PRECISION` | Precision only |

Previous Precision Oracle trajectories are not training data for this Oracle. They remain in `data/unified_experts/` and under `results/`. Frozen first run: `data/experts_v2/` (122). Fallback-enabled recovery set `data/experts_v2_recovered/` (169) is diagnostic only. Official production set: `data/experts_v2_official/` (support-transfer only, no verified_lateral fallback).

## Documents

The randomized held-sphere drop/regrasp and pure RGB8 experiment is documented in [docs/SPHERE_RANDOMNESS_ACCEPTANCE.md](docs/SPHERE_RANDOMNESS_ACCEPTANCE.md). Its 12-second regrasp criterion is separate from the original nominal handoff criterion. The earlier RGB8 plus robot-state control comparison is in [docs/VISUAL_RELEASE_EXPERIMENT.md](docs/VISUAL_RELEASE_EXPERIMENT.md).

The follow-up initialization fix, continuous holding observation and retraining are documented in [docs/SPHERE_STATE_FIX_EXPERIMENT.md](docs/SPHERE_STATE_FIX_EXPERIMENT.md). Old experiment source snapshots preserve the previous environment behavior.

The next data aggregation and continuation-training round is documented in [docs/SPHERE_CORRECTION_TRAINING.md](docs/SPHERE_CORRECTION_TRAINING.md), including a matched comparison with the previous checkpoint.

The continuous RGB8 holding experiment and its fixed-hold comparison are documented in [docs/SPHERE_ACTIVE_HOLD_EXPERIMENT.md](docs/SPHERE_ACTIVE_HOLD_EXPERIMENT.md).

Restoring the original cylinder, a matched sphere/cylinder comparison, and fresh pure RGB8 cylinder training are documented in [docs/CYLINDER_RESTORE_EXPERIMENT.md](docs/CYLINDER_RESTORE_EXPERIMENT.md).

The new global/local RGB + joint/tactile + explicit 2-D relative-position candidate is documented in [docs/CYLINDER_FUSION_EXPERIMENT.md](docs/CYLINDER_FUSION_EXPERIMENT.md). This candidate actually consumes numerical state; the earlier image-only baseline remains preserved.

Input boundary: RGB8 describes the neural network only. The full system also consumes robot state and MuJoCo contact signals for phase transitions, fixed holding, servo control, and termination; it is not end-to-end vision-only. See [docs/CONTROL_INPUT_CONTRACT.md](docs/CONTROL_INPUT_CONTRACT.md).

| Doc | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Package boundaries, six-branch flow, dataset versions, success definitions |
| [docs/ORACLE_STATE_MACHINE_SPEC.md](docs/ORACLE_STATE_MACHINE_SPEC.md) | Precision state machine and the module that implements each phase |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Checkpoints, regression commands, historical experiment locations |
| [docs/CONTROLLED_RELEASE_TRAINING.md](docs/CONTROLLED_RELEASE_TRAINING.md) | Self-contained scratch training for strict post-detachment controlled release; separate from SUCCESS_NEW |

## Setup

Run every command below from the **repository root** (`cs5478_project/`) with Python **≥ 3.10** (`pyproject.toml`).

```powershell
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install torch   # required by P64 / experiment code; not listed in requirements.txt
```

Robot meshes: clone [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) to `mujoco_menagerie/` at the repo root (gitignored; `assets/panda_torque.xml` loads `../mujoco_menagerie/franka_emika_panda/assets`). Do not edit the vendored tree. Scene XMLs live in `assets/`.

## Run P64 (frozen actor eval / inference)

P64 is the multi-round PPO continuation under `experiments/precision/p64_ppo_multiround/`. The frozen production actor is **P64 step-4**.

| Role | Path (relative to repo root) | Notes |
|---|---|---|
| Actor (required for eval) | `results/experiments/p64_ppo_multiround/checkpoints/P64_step4_actor.pt` | MD5 `9f4c50413535e4c7db3d3a868bc1b6e2` (370227 bytes) |
| Critic (optional for actor-only eval) | `results/experiments/p64_ppo_multiround/checkpoints/P64_step4_critic.pt` | MD5 `95de94e5a5d31ba8acddbfb49a6981cb` (332359 bytes) |

`*.pt` files are **gitignored**. Place the checkpoints at the paths above before running. Paths are defined in `experiments/precision/p64_ppo_multiround/paths.py` (`CKPT_DIR`) and cited in `results/experiments/final_consolidation/FINAL_SYSTEM_MANIFEST.md`.

### 1) Load / smoke-check the actor (CPU OK)

Confirms the checkpoint loads as M111 (`book` shape `(111, 7)`). Expected ~87927 actor parameters (see final system manifest).

```powershell
python -u -c "from pathlib import Path; from experiments.precision.p63_transformer_critic_ppo.checkpointing import load_actor; ckpt=Path('results/experiments/p64_ppo_multiround/checkpoints/P64_step4_actor.pt'); actor, book, rho, saved = load_actor(ckpt, 'cpu'); print({'book': tuple(book.shape), 'n_params': sum(p.numel() for p in actor.parameters()), 'keys': sorted(saved)[:12]})"
```

### 2) Development eval (inference rollouts → MSP)

Uses `eval_tag` → `eval_checkpoint_dev` (P61 heldout seeds: 4 ICs × 4 skills × 64 rollouts). Default device in the training scripts is `cuda`; pass `cpu` if needed (slower).

**Prerequisite:** local heldout IC sources under `results/` (same trees the P53/P61 loaders read, e.g. P21 / P35 / P44 artifacts). A fresh clone without those `results/` trees cannot complete this eval.

```powershell
python -u -c "import json; from pathlib import Path; from experiments.precision.p64_ppo_multiround.eval_p64 import eval_tag; from experiments.precision.p64_ppo_multiround.paths import CKPT_DIR; rep = eval_tag('P64_step4', CKPT_DIR / 'P64_step4_actor.pt', device='cuda'); print(json.dumps({k: v for k, v in rep.items() if k != 'per_ic'}, indent=2))"
```

**Expected stdout (summary keys):** `tag`, `ckpt`, `MSP_RELAXED`, `MSP_12S`, `MSP_NEW`, `zero_success_ics`, `by_class` / `process_by_class` (A/B/C/D), plus per-IC progress lines `p_rel=...`. Historical P64 step-4 MSP on this development panel is about **0.27** (see consolidation docs; not a sealed final-test claim).

Optional resume helper (needs existing `BASELINES.json` / `P64_step{1,2,3}.json` under the P64 results dir):

```powershell
python -u -m experiments.precision.p64_ppo_multiround.finish_step4_eval --device cuda
```

Writes/updates `results/experiments/p64_ppo_multiround/P64_step4.json`, `BEST_CHECKPOINT.json`, and reports via `write_reports.py`.

### 3) Full P64 training campaign (optional)

Continues from P63-A checkpoints at:

- `results/experiments/p63_transformer_ppo_c_grasp/checkpoints/P63b_pilot_A_actor.pt`
- `results/experiments/p63_transformer_ppo_c_grasp/checkpoints/P63b_pilot_A_critic.pt`

```powershell
python -u -m experiments.precision.p64_ppo_multiround.run_p64 --device cuda
```

Verified flags only: `--device` (default `cuda`), `--max-steps` (default `4`), `--start-step` (default `1`), `--skip-integrity`, `--skip-train`. Outputs land in `results/experiments/p64_ppo_multiround/` (`checkpoints/P64_step{N}_{actor,critic,optim}.pt`, `P64_step{N}.json`, `BEST_CHECKPOINT.json`, `FINAL_REPORT.md`, …).

Frozen-stack detail: `results/experiments/final_consolidation/FINAL_SYSTEM_MANIFEST.md` and `docs/REPRODUCIBILITY.md`.

## Commands

```powershell
python -u scripts/generate_experts.py --list-branches
python -u scripts/generate_experts.py --list-ics
python -u scripts/generate_experts.py --all-branches
python -u scripts/validate_dataset.py --manifest data/experts_v2_official/manifest.jsonl
python -u -m pytest -q tests/test_precision_oracle_v23_scheduler.py tests/test_expert_branch_dispatch.py
python -u scripts/replay_experts.py
python -u scripts/train_policy.py --supervised --config config/training/sft.yaml
python -u scripts/evaluate_policy.py --eval --config config/training/unified_transformer.yaml --checkpoint <ckpt>
python -u scripts/render_trajectory.py
```

Generation config: `config/generation/experts_v2.yaml` (seven branches; verified_lateral fallback forced off). Output: `data/experts_v2_official/`. Do not start SFT/GRPO until generation and validation finish.

## Layout

| Path | Role |
|---|---|
| `controllers/`, `envs/`, `sensors/` | Control laws, simulation, sensing |
| `data_generation/` | Oracles, expert pipeline, recording, dataset construction code |
| `evaluation/`, `training/`, `models/` | Success criteria, trainers, policy architectures |
| `scripts/` | The commands above |
| `experiments/` | Experiment code archive (including code relocated from `results/`) |
| `results/` | Experimental outputs only (reports, caches, checkpoints, videos) |
| `data/` | Local manifests, gitignored |
| `coursework/` | Course PDFs |

Historical K49 mining scripts live under `experiments/` and are not the supported workflow.
