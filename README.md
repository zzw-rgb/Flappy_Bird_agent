# Flappy_Bird_agent（DQN / Double DQN / Dueling DQN）

本仓库包含三套基于 PyTorch 的深度强化学习实现，用于在 **CartPole** 与 **FlappyBird**（`flappy_bird_gymnasium`）环境中训练/评估智能体：

- **`DQN/`**：标准 DQN
- **`Double_DQN/`**：支持 Double DQN（通过 `enable_double_dqn` 控制）
- **`Deuling_DQN/`**：支持 Dueling DQN + Double DQN（目录名为 `Deuling`，拼写保留为现状）

训练过程中会在各目录的 `runs/` 下生成：
- 日志：`*.log`
- 模型权重：`*.pt`
- 曲线图：`*.png`（平均 reward 与 epsilon 衰减）

> **代码来源：** 本项目是跟着 [johnnycode8/dqn_pytorch](https://github.com/johnnycode8/dqn_pytorch)（MIT 许可证，Copyright (c) 2025 johnnycode8）学习时写的，按行比较，约有一半代码与原项目相同。本仓库把 DQN、Double DQN、Dueling DQN 拆成三个目录，补充了中文注释，并附上自己训练的权重、日志和曲线。

## 环境与依赖

建议 Python 3.10+。

核心依赖（按代码导入项整理）：
- `torch`
- `gymnasium`
- `matplotlib`
- `PyYAML`
- `flappy-bird-gymnasium`（提供 `flappy_bird_gymnasium` 模块）

示例安装（使用虚拟环境）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch gymnasium matplotlib pyyaml flappy-bird-gymnasium
```

## 快速开始

三个目录的入口脚本都是 `agent.py`，运行方式一致：传入 `hyperparameters.yml` 里某个配置名（如 `CartPole1`、`flappybird1`），并用 `--train` 控制训练/测试。

### DQN

```bash
cd DQN
python3 agent.py CartPole1 --train
python3 agent.py flappybird1 --train

# 测试（渲染）
python3 agent.py CartPole1
python3 agent.py flappybird1
```

### Double DQN

```bash
cd Double_DQN
python3 agent.py CartPole1 --train
python3 agent.py flappybird1 --train

# 测试（渲染）
python3 agent.py CartPole1
python3 agent.py flappybird1
```

### Dueling DQN（+ Double DQN）

```bash
cd Deuling_DQN
python3 agent.py CartPole1 --train
python3 agent.py flappybird1 --train

# 测试（渲染）
python3 agent.py CartPole1
python3 agent.py flappybird1
```

## 超参数说明（`hyperparameters.yml`）

每个目录下都有独立的 `hyperparameters.yml`，结构类似：

- `env_id`：Gymnasium 环境 ID（例如 `CartPole-v1`、`FlappyBird-v0`）
- `replay_memory_size`：回放缓冲区容量
- `mini_batch_size`：批大小
- `learning_rate_a`：学习率
- `discount_factor_g`：折扣因子 \(\gamma\)
- `network_sync_rate`：目标网络同步间隔（按训练步计数）
- `epsilon_init / epsilon_decay / epsilon_min`：\(\epsilon\)-greedy 探索率及其衰减
- `stop_on_reward`：单局奖励达到该值可提前结束（也可用于设置“很大”的训练上限）
- `fc1_nodes`：网络隐藏层宽度
- `env_make_params`：传给 `gymnasium.make(..., **env_make_params)` 的额外参数（例如 FlappyBird 的 `use_lidar`）

算法开关（不同目录可能存在）：
- `enable_double_dqn`：是否启用 Double DQN 的目标值计算
- `enable_dueling_dqn`：是否启用 Dueling 网络结构

## 目录结构

```
.
├── DQN/
│   ├── agent.py
│   ├── dqn.py
│   ├── experience_replay.py
│   ├── hyperparameters.yml
│   └── runs/
├── Double_DQN/
│   ├── agent.py
│   ├── dqn.py
│   ├── experience_replay.py
│   ├── hyperparameters.yml
│   └── runs/
└── Deuling_DQN/
    ├── agent.py
    ├── dqn.py
    ├── experience_replay.py
    ├── hyperparameters.yml
    └── runs/
```

## 常见问题

### 1) FlappyBird 环境无法导入

如果出现 `ModuleNotFoundError: flappy_bird_gymnasium`，请确认安装了：

```bash
pip install flappy-bird-gymnasium
```

### 2) GPU 没有生效

大多数脚本会自动选择 `cuda`（若可用）。但 `Deuling_DQN/agent.py` 里当前包含“强制使用 CPU”的一行，如需用 GPU 请删除/注释该行。

## 许可证

使用 [MIT 许可证](LICENSE)，其中保留了原项目的版权声明。
