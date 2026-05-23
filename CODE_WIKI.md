# SFighterAI 项目 Code Wiki

## 1. 项目概述

### 1.1 项目简介
SFighterAI 是一个基于深度强化学习训练的智能代理项目，专门用于通关经典格斗游戏《街头霸王·二：冠军特别版》（Street Fighter II Special Champion Edition）。该AI代理完全基于游戏画面的RGB像素值进行决策，无需任何游戏内部逻辑知识。

### 1.2 核心特性
- 基于深度强化学习（PPO算法）
- 仅使用游戏画面作为输入
- 训练的AI在特定场景可达到100%胜率
- 支持训练和推理两个主要流程

### 1.3 相关论文
- [DIAMBRA Arena A New Reinforcement Learning Platform for Research and Experimentation](https://arxiv.org/abs/2210.10595) - 提供了格斗游戏强化学习的超参数经验
- [Mitigating Cowardice for Reinforcement Learning](https://ieee-cog.org/2022/assets/papers/paper_111.pdf) - 提出的"惩罚衰减"机制解决了AI"怯懈"问题

## 2. 项目结构

```
SFighterAI/
├── data/                          # 游戏配置和存档文件
│   ├── Champion.Level12.RyuVsBison.state  # 游戏存档文件
│   ├── data.json                         # gym-retro配置文件
│   ├── metadata.json                     # 元数据配置
│   └── scenario.json                     # 场景配置
├── main/                          # 主程序文件夹
│   ├── logs/                      # 训练日志（Tensorboard）
│   │   └── PPO_1/
│   ├── street_fighter_custom_wrapper.py  # 环境包装器
│   ├── train.py                   # 训练脚本
│   ├── test.py                    # 测试脚本
│   ├── evaluate.py                # 评估脚本
│   ├── check_reward.py            # 奖励检查脚本
│   └── requirements.txt           # 依赖库
├── utils/                         # 工具脚本
│   └── print_game_lib_folder.py   # 定位游戏库文件夹
├── chats/                         # 开发对话文档
├── LICENSE
├── README.md
└── README_CN.md
```

## 3. 核心模块详解

### 3.1 street_fighter_custom_wrapper.py - 自定义环境包装器

这是项目的核心模块，负责将gym-retro的原始环境包装成强化学习可用的环境。

#### StreetFighterCustomWrapper 类

**主要功能**：
- 处理游戏帧堆叠
- 计算自定义奖励函数
- 调整观察空间尺寸
- 控制游戏渲染

**关键属性**：
- `num_frames = 9`：帧堆叠数量
- `num_step_frames = 6`：每个动作持续的帧数
- `reward_coeff = 3.0`：奖励系数
- `full_hp = 176`：角色满血值
- `observation_space`：Box(100, 128, 3) - 缩小后的观察空间

**核心方法**：

##### `__init__(self, env, reset_round=True, rendering=False)`
- **参数**：
  - `env`：原始gym-retro环境
  - `reset_round`：是否在回合结束时重置
  - `rendering`：是否渲染游戏画面
- **功能**：初始化包装器，设置帧堆叠队列和观察空间

##### `_stack_observation(self)`
- **返回值**：堆叠后的观察数组
- **功能**：从帧队列中提取特定帧并组合成3通道观察

##### `reset(self)`
- **返回值**：初始观察
- **功能**：重置环境，清空帧队列并初始化生命值

##### `step(self, action)`
- **参数**：
  - `action`：智能体选择的动作
- **返回值**：
  - `observation`：堆叠后的观察
  - `reward`：归一化后的奖励
  - `done`：回合是否结束
  - `info`：附加信息（包含生命值）
- **功能**：执行动作，计算奖励，处理游戏逻辑

**奖励设计**：
1. **战斗中**：`custom_reward = 3 * (对手伤害 - 自己伤害)`
2. **获胜**：`custom_reward = 3 * pow(176, (剩余血量+1)/177)`
3. **失败**：`custom_reward = -pow(176, (对手剩余血量+1)/177)`
4. **归一化**：奖励乘以0.001，范围约[-1, 1]

---

### 3.2 train.py - 训练脚本

负责模型的训练过程，支持多环境并行训练。

#### 主要配置

| 配置项 | 值 | 说明 |
|--------|-----|------|
| NUM_ENV | 16 | 并行环境数量 |
| LOG_DIR | 'logs' | 日志目录 |

#### 核心函数

##### `linear_schedule(initial_value, final_value=0.0)`
- **参数**：
  - `initial_value`：初始值
  - `final_value`：最终值
- **返回值**：调度函数
- **功能**：创建线性递减的学习率或裁剪范围调度器

##### `make_env(game, state, seed=0)`
- **参数**：
  - `game`：游戏名称
  - `state`：游戏存档
  - `seed`：随机种子
- **返回值**：环境创建函数
- **功能**：创建和配置训练环境

##### `main()`
- **功能**：训练主函数
- **关键配置**：
  - 学习率：从2.5e-4线性降到2.5e-6
  - 裁剪范围：从0.15线性降到0.025
  - PPO参数：
    - n_steps: 512
    - batch_size: 512
    - n_epochs: 4
    - gamma: 0.94
  - 检查点间隔：31250步
  - 总训练步数：100,000,000

---

### 3.3 test.py - 测试脚本

用于加载训练好的模型并进行游戏测试。

#### 主要配置

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| RESET_ROUND | True | 是否在回合结束时重置 |
| RENDERING | True | 是否渲染游戏画面 |
| MODEL_NAME | "ppo_ryu_2500000_steps_updated" | 模型文件名 |
| RANDOM_ACTION | False | 是否使用随机动作 |
| NUM_EPISODES | 30 | 测试回合数 |

#### 预训练模型说明

| 模型名称 | 训练步数 | 性能特点 |
|----------|----------|----------|
| ppo_ryu_2000000_steps_updated | 2,000,000 | 刚开始过拟合，泛化性好但实力一般 |
| ppo_ryu_2500000_steps_updated | 2,500,000 | 接近过拟合，泛化性较好，通关概率高（推荐） |
| ppo_ryu_3000000_steps_updated | 3,000,000 | 接近过拟合，第一轮胜率近100%，泛化性弱 |
| ppo_ryu_7000000_steps_updated | 7,000,000 | 严重过拟合，第一轮胜率100%，泛化性差 |

---

### 3.4 evaluate.py - 评估脚本

使用Stable-Baselines3的官方评估函数进行模型评估。

#### 主要功能
- 加载模型
- 运行多个评估回合
- 计算平均奖励和标准差

---

### 3.5 check_reward.py - 奖励检查脚本

用于测试和验证奖励函数的设计，使用随机策略进行测试。

## 4. 依赖关系

### 4.1 外部依赖库

| 库名 | 版本 | 用途 |
|------|------|------|
| gym | 0.21.0 | 强化学习环境接口 |
| gym-retro | 0.8.0 | 复古游戏接口 |
| stable-baselines3 | 1.7.0 | 强化学习算法库 |
| tensorboard | 2.12.1 | 训练可视化 |
| numpy | (隐含) | 数值计算 |
| ffmpeg | (可选) | 视频录制 |

### 4.2 内部模块依赖图

```
train.py
├── street_fighter_custom_wrapper.py
└── stable-baselines3 (PPO)

test.py
├── street_fighter_custom_wrapper.py
└── stable-baselines3 (PPO)

evaluate.py
├── street_fighter_custom_wrapper.py
└── stable-baselines3 (PPO, evaluate_policy)

check_reward.py
└── street_fighter_custom_wrapper.py
```

## 5. 项目运行方式

### 5.1 环境配置

#### 步骤1：创建Python环境
```bash
# 使用Anaconda创建环境（推荐Python 3.8.10）
conda create -n StreetFighterAI python=3.8.10
conda activate StreetFighterAI

# 安装依赖库
cd main
pip install -r requirements.txt
```

#### 步骤2：配置游戏文件
```bash
# 定位gym-retro游戏文件夹
cd ..
python utils/print_game_lib_folder.py
```

1. 将输出的文件夹路径复制到文件资源管理器
2. 将 `data/` 文件夹下的以下文件复制到该路径：
   - `Champion.Level12.RyuVsBison.state`
   - `data.json`
   - `metadata.json`
   - `scenario.json`
3. 通过合法途径获取游戏ROM文件，复制到该路径并重命名为 `rom.md`

#### 步骤3：（可选）安装ffmpeg用于视频录制
```bash
conda install ffmpeg
```

---

### 5.2 运行测试

```bash
cd main
python test.py
```

默认使用 `ppo_ryu_2500000_steps_updated` 模型，如需使用其他模型，修改 `test.py` 中的 `MODEL_NAME` 变量。

---

### 5.3 训练模型

```bash
cd main
python train.py
```

训练过程会：
- 启动16个并行游戏环境
- 每31250步保存一次检查点到 `trained_models_test/`
- 将训练日志写入 `logs/` 目录

---

### 5.4 查看训练曲线

#### 方法1：使用VSCode Tensorboard插件（推荐）
直接在VSCode中打开项目，使用集成的Tensorboard插件查看。

#### 方法2：传统方式
```bash
cd main
tensorboard --logdir=logs/
```
然后在浏览器打开 `http://localhost:6006/`

## 6. 技术要点

### 6.1 观察空间处理
- 原始游戏画面 -> 缩小2倍 -> 堆叠9帧 -> 提取3通道
- 最终输入尺寸：100x128x3

### 6.2 动作空间
使用 `retro.Actions.FILTERED`，过滤掉无效按键组合。

### 6.3 奖励设计思想
1. 伤害奖励系数为3，惩罚为1，鼓励进攻避免"怯懈"
2. 胜利奖励与剩余血量相关
3. 失败惩罚与对手剩余血量相关
4. 所有奖励归一化到较小范围

### 6.4 PPO超参数
- Policy: CnnPolicy（卷积神经网络策略）
- n_steps: 512（每环境每次更新收集的步数）
- batch_size: 512
- n_epochs: 4
- gamma: 0.94（折扣因子）

## 7. 文件参考链接

- [street_fighter_custom_wrapper.py](file:///workspace/main/street_fighter_custom_wrapper.py)
- [train.py](file:///workspace/main/train.py)
- [test.py](file:///workspace/main/test.py)
- [evaluate.py](file:///workspace/main/evaluate.py)
- [check_reward.py](file:///workspace/main/check_reward.py)
- [requirements.txt](file:///workspace/main/requirements.txt)
- [README.md](file:///workspace/README.md)
- [README_CN.md](file:///workspace/README_CN.md)
