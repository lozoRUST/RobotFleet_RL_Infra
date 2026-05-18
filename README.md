# RobotFleet-RL-Infra

分布式机器人舰队持续后训练基础设施。多台 VLA 机器人通过闭环 **Actor → Cloud → Learner → Actor** 异步共享并持续更新一个通用策略。

```
Actor 1 ──┐                      ┌── Checkpoint ──▶ Actor 1
Actor 2 ──┼──▶ Object Store ──▶ │  Cloud Learner  │ Checkpoint ──▶ Actor 2
Actor N ──┘    NATS Event Bus ──▶└────────────────┘ Checkpoint ──▶ Actor N
                  │                      ▲
            Ingestion Pipeline    Adaptive Sampler
            (validate + index)   (task-balanced online/offline)
```

**已通过测试：203 个（unit / contract / integration / e2e / load）**

---

## 目录

- [代码仓库结构](#代码仓库结构)
- [环境配置](#环境配置)
- [快速开始](#快速开始)
- [使用指南](#使用指南)
  - [运行 M0 端到端 Dummy 闭环](#运行-m0-端到端-dummy-闭环)
  - [接入真实 VLA 模型](#接入真实-vla-模型)
  - [切换训练算法](#切换训练算法)
  - [生产部署 (Docker)](#生产部署-docker)
- [算法能力矩阵](#算法能力矩阵)

---

## 代码仓库结构

```
RobotFleet_RL_Infra/
│
├── core/                        # 核心抽象层（无外部依赖，纯 Python）
│   ├── schemas/                 # 所有数据结构定义
│   │   ├── episode.py           # EpisodeManifest, InterventionSegment
│   │   ├── frame.py             # FrameRecord, ActionRecord, ObservationRef
│   │   ├── specs.py             # ObservationSpec, ActionSpec, ModelCapability
│   │   ├── checkpoint.py        # CheckpointManifest, CheckpointArtifact
│   │   ├── events.py            # EpisodeReadyEvent, CheckpointStableReadyEvent 等
│   │   └── rl_transition.py     # RLTransition, ReplayBatch（off-policy RL）
│   │
│   ├── contracts/               # Protocol 接口定义（所有适配器必须实现）
│   │   ├── model_source_adapter.py  # ModelSourceAdapter: 模型来源解析
│   │   ├── observation_codec.py     # ObservationCodec: 观测编解码
│   │   ├── action_codec.py          # ActionCodec: 动作编解码
│   │   ├── training_bridge.py       # TrainingBridge: 训练前向/优化步骤
│   │   ├── checkpoint_codec.py      # CheckpointCodec: 检查点导入导出
│   │   ├── data_bridge.py           # DataBridge: Replay → 模型训练批次
│   │   ├── algorithm_plugin.py      # AlgorithmPlugin: 算法插件接口
│   │   ├── replay_store.py          # ReplayStore, SampleSpec
│   │   ├── value_bridge.py          # ValueBridge: Q/V 值头（off-policy RL）
│   │   ├── reward_detector.py       # SuccessDetector, RewardSignal
│   │   ├── event_bus.py             # EventBus: 异步发布/订阅
│   │   ├── policy_runtime.py        # PolicyRuntime: Actor 推理接口
│   │   └── on_policy_buffer.py      # OnPolicyRolloutBuffer（PPO/GRPO）
│   │
│   ├── registry/                # 动态加载注册表
│   │   ├── model_registry.py    # ModelRegistry: 通过 dotted path 加载适配器栈
│   │   └── algorithm_registry.py# AlgorithmRegistry: 加载算法插件
│   │
│   └── validation/              # 运行时验证工具
│       ├── schema_validator.py  # spec_hash(): 确定性 SHA-256 规格哈希
│       └── algorithm_capability_guard.py  # AlgorithmCapabilityGuard + 能力矩阵
│
├── adapters/                    # 具体实现层（隔离外部依赖）
│   ├── models/
│   │   ├── dummy_vla/           # M0 烟测适配器（随机动作，无真实模型）
│   │   │   ├── source_adapter.py
│   │   │   ├── observation_codec.py
│   │   │   ├── action_codec.py
│   │   │   ├── training_bridge.py   # DummyTrainableHandle, DummyModel (nn.Linear)
│   │   │   ├── checkpoint_codec.py  # Pickle-based 检查点
│   │   │   └── data_bridge.py       # 合成随机批次
│   │   │
│   │   ├── openpi/              # OpenPI (π0) PyTorch 模型适配器（本地推理，无 JAX）
│   │   │   ├── model/               # PI0Pytorch 包装子包
│   │   │   │   ├── __init__.py
│   │   │   │   ├── config.py        # Pi0AdapterConfig 纯 Python 数据类
│   │   │   │   └── pi0_model.py     # build_pi0_torch(cfg) 工厂函数
│   │   │   ├── source_adapter.py    # framework="torch"，无 JAX 依赖
│   │   │   ├── observation_codec.py # LiberoInputs 兼容格式，动态相机语义
│   │   │   ├── action_codec.py      # horizon=16, dim=32 默认
│   │   │   ├── training_bridge.py   # OpenPITrainingBridge：分词+前向+AdamW 优化
│   │   │   ├── runtime_bridge.py    # 双模式：本地 GPU 推理 或 WebSocket 远程
│   │   │   ├── data_bridge_lerobot.py # 可配置批次（action_dim/horizon/state_dim）
│   │   │   └── checkpoint_codec.py  # torch.save/load state_dict → .pt 文件
│   │   │
│   │   └── openvla_oft/         # OpenVLA-OFT PyTorch 模型适配器
│   │       ├── source_adapter.py    # 懒加载 experiments.robot.* (避免 dlimp 依赖)
│   │       ├── observation_codec.py # 支持 1/2/3 路摄像头
│   │       ├── action_codec.py      # L1 回归头，动作 chunk
│   │       ├── data_bridge_rlds.py  # TFRecord RLDS 格式写入
│   │       └── checkpoint_codec.py  # LoRA / 完整权重 / 组件包 三种导出模式
│   │
│   └── algorithms/              # 算法插件（与模型适配器正交）
│       ├── bc/plugin.py         # 行为克隆（BC/SFT）
│       ├── hg_dagger/plugin.py  # HG-DAgger 加权 BC（人类干预帧权重更高）
│       ├── recap/plugin.py      # RECAP 奖励加权 BC（论文主要算法）
│       ├── iql/plugin.py        # IQL 离线 RL（期望值 V + Bellman Q + AWR Actor）
│       ├── dr_dql/plugin.py     # DR-DQL 分布式 Q + BC 正则化（实验性）
│       ├── ppo/plugin.py        # PPO 骨架（接口守卫，待实现）
│       └── grpo/plugin.py       # GRPO 骨架（接口守卫，待实现）
│
├── cloud/                       # 云端数据平面
│   ├── ingestion/               # 数据接入管道
│   │   ├── episode_validator.py # 校验和 + Schema 验证
│   │   ├── metadata_indexer.py  # 展开 Manifest → 更新 ReplayIndex
│   │   ├── event_consumer.py    # 订阅 episode.ready 事件，调用 validator+indexer
│   │   ├── local_event_bus.py   # 内存事件总线（用于测试）
│   │   └── nats_event_bus.py    # 生产 NATS 事件总线
│   │
│   ├── replay/                  # 回放缓冲区
│   │   ├── online_buffer.py     # 在线 Episode 缓冲（线程安全）
│   │   ├── replay_index.py      # 轻量元数据索引，支持干预帧统计（线程安全）
│   │   ├── object_store.py      # LocalObjectStore / S3ObjectStore
│   │   └── nstep_buffer.py      # N-step 收益计算包装
│   │
│   ├── sampler/                 # 采样策略
│   │   ├── task_balanced_sampler.py  # 均匀任务间 + softmax 在线/离线自适应比例
│   │   └── freshness_filter.py       # 数据新鲜度过滤（全离线 / 严格在线）
│   │
│   └── distribution/            # 检查点分发
│       ├── checkpoint_registry.py   # 内存注册表（候选/Canary/稳定/拒绝）
│       ├── actor_fanout.py          # 订阅 checkpoint.stable.ready，推送到所有 Actor
│       └── canary_controller.py     # Canary 灰度 + 回滚控制器
│
├── learner/                     # 云端学习进程
│   ├── train_loop.py            # TrainLoop: sample → batch → loss → optimizer → export
│   ├── checkpoint_exporter.py   # CheckpointExporter: 导出 + 发布到注册表
│   └── metrics.py               # Prometheus 指标（训练损失、导出延迟、采样比例）
│
├── actor/                       # 边缘 Actor 进程
│   ├── runtime/
│   │   ├── action_chunk_executor.py  # 动作块缓冲区，支持 requery 和干预冲刷
│   │   └── teleop_recorder.py        # 记录人类干预段（start/end frame、操作员 ID）
│   └── edge_client/
│       ├── episode_builder.py   # 组装 FrameRecord → EpisodeManifest
│       ├── local_wal.py         # 写前日志（断线重传保障）
│       ├── uploader.py          # 上传到对象存储 + WAL 重传
│       └── metrics.py           # Prometheus 指标（上传延迟、动作块欠载）
│
├── configs/
│   └── runs/
│       ├── fleet_bc_dummy.yaml      # M0 烟测配置示例（dummy_vla + BC）
│       └── fleet_bc_openpi.yaml     # OpenPI (π0) PyTorch 全栈配置
│
├── ops/docker/                  # 容器化部署
│   ├── actor.Dockerfile         # python:3.10-slim，无 GPU
│   ├── learner.Dockerfile       # pytorch/pytorch:2.6.0-cuda12.1
│   └── ingestion.Dockerfile     # python:3.10-slim + nats-py
│
├── tests/
│   ├── unit/                    # 单元测试（~150 个）
│   ├── contract/                # 接口契约测试（~30 个）
│   ├── integration/             # 集成测试（~2 个）
│   ├── e2e/                     # 端到端测试（2 个）
│   └── load/                    # 并发压力测试（1 个）
│
├── pyproject.toml               # 包定义与依赖
├── environment.yml              # 完整 conda 环境快照
├── requirements.txt             # pip 冻结依赖（316 个包，Python 3.10）
└── requirements-dev.txt         # 开发依赖（pytest, ruff）
```

---

## 环境配置

### 方式一：从 conda 环境文件重建（推荐，完整复现）

```bash
# 1. 克隆仓库
git clone <repo_url>
cd RobotFleet_RL_Infra

# 2. 从快照创建 conda 环境（Python 3.10，含所有依赖）
conda env create -f environment.yml -n robotfleet

# 3. 激活环境
conda activate robotfleet

# 4. 以可编辑模式安装本包
pip install -e .

# 5. 验证安装
python -c "import core; print('OK')"
pytest tests/ -q
```

### 方式二：从 requirements.txt 安装（pip-only 工作流）

```bash
# 需要提前准备 Python 3.10 环境（conda 或 venv）
conda create -n robotfleet python=3.10 -y
conda activate robotfleet

# 配置代理（如需要）
export http_proxy=http://your-proxy:port
export https_proxy=http://your-proxy:port

# 安装依赖
pip install -r requirements.txt

# 安装 PyTorch（learner 节点需要，actor/ingestion 节点可跳过）
pip install torch>=2.2

# 安装本包
pip install -e .
```

### 方式三：从 pyproject.toml 最小化安装

```bash
conda create -n robotfleet python=3.10 -y
conda activate robotfleet

# 仅安装声明的依赖（版本不锁定）
pip install -e ".[dev]"          # 核心 + 开发工具

# 带 learner（需要 PyTorch）
pip install -e ".[dev,learner]"
```

### 验证环境

```bash
# 运行全量测试（203 个）
pytest tests/ -q

# 运行 M0 端到端闭环测试
pytest tests/e2e/test_single_sim_actor.py -v

# 运行并发压力测试（5 个 Actor，250 帧）
pytest tests/load/test_multi_actor_stress.py -v
```

---

## 快速开始

### M0 端到端 Dummy 闭环（无需真实模型）

```python
from core.registry.model_registry import ModelRegistry
from core.registry.algorithm_registry import AlgorithmRegistry
from cloud.replay.online_buffer import OnlineBuffer
from cloud.sampler.task_balanced_sampler import TaskBalancedAdaptiveSampler
from learner.train_loop import TrainLoop, TrainLoopConfig

# 1. 加载 dummy 适配器栈
model_stack = ModelRegistry.create({
    "family": "dummy_vla",
    "adapter_stack": {
        "source":           "adapters.models.dummy_vla.source_adapter.DummySourceAdapter",
        "observation_codec":"adapters.models.dummy_vla.observation_codec.DummyObservationCodec",
        "action_codec":     "adapters.models.dummy_vla.action_codec.DummyActionCodec",
        "data_bridge":      "adapters.models.dummy_vla.data_bridge.DummyDataBridge",
        "training_bridge":  "adapters.models.dummy_vla.training_bridge.DummyTrainingBridge",
        "checkpoint_codec": "adapters.models.dummy_vla.checkpoint_codec.DummyCheckpointCodec",
    }
})

# 2. 加载 BC 算法插件
algo = AlgorithmRegistry.create({
    "name": "bc",
    "plugin": "adapters.algorithms.bc.plugin.BCPlugin",
    "config": {}
})

# 3. 准备回放缓冲区和采样器
buffer = OnlineBuffer()
sampler = TaskBalancedAdaptiveSampler(
    task_ids=["task_a"], window_size=100, alpha=1.5,
    online_ratio_min=0.2, online_ratio_max=0.8
)

# 4. 运行训练循环（50 步，每 25 步发布一次检查点）
loop = TrainLoop(
    model_stack=model_stack, algo=algo,
    online_buffer=buffer, sampler=sampler,
    cfg=TrainLoopConfig(
        publish_every_steps=25, batch_size=4,
        checkpoint_store_uri="/tmp/ckpt", max_steps=50
    )
)
result = loop.run()
print(f"训练完成: {result.total_steps} 步, {result.checkpoints_published} 个检查点")
```

---

## 使用指南

### 运行 M0 端到端 Dummy 闭环

```bash
# 完整的 Actor → Learner 闭环（含 Episode 上传、训练、检查点注册）
pytest tests/e2e/test_single_sim_actor.py -v -s
```

### 接入真实 VLA 模型

#### OpenPI (π0)

运行配置已内置（`configs/runs/fleet_bc_openpi.yaml`），完整 PyTorch 栈，无需 JAX 运行时或远程服务器：

```python
from core.registry.model_registry import ModelRegistry
from adapters.models.openpi.training_bridge import OpenPITrainingBridge
from adapters.models.openpi.model.config import Pi0AdapterConfig
from adapters.models.openpi.model.pi0_model import build_pi0_torch
import yaml

cfg = yaml.safe_load(open("configs/runs/fleet_bc_openpi.yaml"))
model_stack = ModelRegistry.create(cfg["model"])

# 本地 GPU 推理（默认，无需 WebSocket 服务器）
from adapters.models.openpi.runtime_bridge import OpenPIRuntimeBridge

model = build_pi0_torch(Pi0AdapterConfig(action_dim=32, action_horizon=16))
runtime = OpenPIRuntimeBridge(
    observation_codec=model_stack.observation_codec,
    model=model,   # 本地 GPU 模式
)
obs = {"base_0_rgb": image_array, "state": state_array, "prompt": "pick up the cube"}
action_chunk = runtime.infer(obs)  # shape: (16, 32)

# 也可使用远程 WebSocket 服务器（兼容旧模式）
# from openpi_client.websocket_client_policy import WebsocketClientPolicy
# runtime = OpenPIRuntimeBridge(
#     observation_codec=model_stack.observation_codec,
#     client=WebsocketClientPolicy(host="localhost", port=8000),
# )
```

#### OpenVLA-OFT

```python
from adapters.models.openvla_oft.source_adapter import OpenVLAOFTSourceAdapter

adapter = OpenVLAOFTSourceAdapter()
source = adapter.resolve_source({
    "vla_path": "openvla/openvla-7b",
    "pretrained_checkpoint": "/path/to/checkpoint",
    "use_l1_regression": True,
    "use_diffusion": False,
    "use_film": False,
    "num_images_in_input": 1,
    "use_proprio": True,
    "lora_rank": 32,
    "unnorm_key": "libero_spatial",
})
# 注意：experiments.robot.* 采用懒加载，需安装 openvla-oft 及其依赖
```

### 切换训练算法

所有算法在 `AlgorithmCapabilityGuard` 中登记，启动时自动检查模型能力：

```python
from core.validation.algorithm_capability_guard import AlgorithmCapabilityGuard

# 检查某模型是否支持 IQL
capability = model_stack.source.inspect_capabilities(source)
guard = AlgorithmCapabilityGuard()
guard.check(IQLPlugin({}), capability)  # 不兼容时在启动阶段抛出 ValueError
```

| 算法 | 插件路径 | 所需能力 | 策略类型 |
|------|---------|---------|---------|
| BC | `adapters.algorithms.bc.plugin.BCPlugin` | `supervised_loss` | 监督 |
| HG-DAgger | `adapters.algorithms.hg_dagger.plugin.HGDaggerPlugin` | `supervised_loss` | 监督+干预加权 |
| RECAP | `adapters.algorithms.recap.plugin.RECAPPlugin` | `supervised_loss` | 奖励加权 BC |
| IQL | `adapters.algorithms.iql.plugin.IQLPlugin` | `q_value_head` + `iql_value_decomposition` | 完全 off-policy |
| DR-DQL | `adapters.algorithms.dr_dql.plugin.DRDQLPlugin` | `q_value_head` + `supervised_loss` | 分布式 Q + BC 正则 |
| PPO | `adapters.algorithms.ppo.plugin.PPOPlugin` | `on_policy_logprob` + `value_head` | on-policy（骨架） |
| GRPO | `adapters.algorithms.grpo.plugin.GRPOPlugin` | `on_policy_logprob` | on-policy（骨架） |

```python
# 切换到 RECAP
algo = AlgorithmRegistry.create({
    "name": "recap",
    "plugin": "adapters.algorithms.recap.plugin.RECAPPlugin",
    "config": {"reward_weight_temperature": 1.0, "success_bonus": 1.0}
})

# 切换到 IQL（需要模型支持 Q/V 头）
algo = AlgorithmRegistry.create({
    "name": "iql",
    "plugin": "adapters.algorithms.iql.plugin.IQLPlugin",
    "config": {"expectile": 0.7, "temperature": 3.0, "discount": 0.99}
})
```

### 云端摄入管道

```python
import asyncio
from cloud.replay.object_store import LocalObjectStore
from cloud.replay.replay_index import ReplayIndex
from cloud.ingestion.local_event_bus import LocalEventBus
from cloud.ingestion.episode_validator import EpisodeValidator
from cloud.ingestion.metadata_indexer import MetadataIndexer
from cloud.ingestion.event_consumer import EventConsumer

async def start_ingestion():
    store = LocalObjectStore("/tmp/robotfleet/store")
    index = ReplayIndex()
    bus = LocalEventBus()    # 生产环境替换为 NATSEventBus

    consumer = EventConsumer(
        event_bus=bus,
        validator=EpisodeValidator(store),
        indexer=MetadataIndexer(store, index),
    )
    await consumer.start()
    # 消费者现在在后台监听 "episode.ready" 事件
    print(f"已验证: {consumer.validated_count}, 已拒绝: {consumer.rejected_count}")

asyncio.run(start_ingestion())
```

### Canary 灰度发布

```python
from cloud.distribution.canary_controller import CanaryController
from cloud.distribution.checkpoint_registry import CheckpointRegistry

registry = CheckpointRegistry()
ctrl = CanaryController()

# 选择 10% Actor 做灰度
fleet = [f"actor-{i}" for i in range(100)]
canary_actors = ctrl.select_canary_actors(fleet, fraction=0.1)
print(f"灰度 Actors: {canary_actors}")

# 评估指标（success_rate 越高越好，latency 越低越好）
metrics = {"success_rate": 0.82, "episode_latency_ms": 350}
thresholds = {"success_rate": 0.75, "episode_latency_ms": 500}
decision = ctrl.evaluate_canary(metrics, thresholds)

if decision == "reject":
    ctrl.on_reject(registry, "ckpt-new")   # 标记拒绝，保持上一个稳定版本
    print("灰度失败，回滚到上一个稳定检查点")
else:
    registry.mark_stable("ckpt-new")
    print("灰度通过，推全量 Actor")
```

### Prometheus 监控

```python
# 学习器进程
from learner.metrics import train_step_loss, sampler_online_ratio, start_metrics_server

start_metrics_server(port=8000)   # 暴露 /metrics HTTP 端点

# 训练循环中更新指标
train_step_loss.set(loss.total)
sampler_online_ratio.labels(task_id="task_a").set(0.65)

# Actor 进程
from actor.edge_client.metrics import (
    episode_upload_latency_seconds, action_chunk_underrun_total, start_metrics_server
)
start_metrics_server(port=8001)

with episode_upload_latency_seconds.time():
    event = uploader.upload(manifest)

action_chunk_underrun_total.inc()   # 动作块耗尽时调用
```

### 生产部署 (Docker)

```bash
# 构建三个服务镜像
docker build -f ops/docker/actor.Dockerfile     -t robotfleet-actor .
docker build -f ops/docker/learner.Dockerfile   -t robotfleet-learner .
docker build -f ops/docker/ingestion.Dockerfile -t robotfleet-ingestion .

# 运行学习器（需要 GPU）
docker run --gpus all -p 8000:8000 \
  -v /data/checkpoints:/app/checkpoints \
  robotfleet-learner

# 运行 Actor（无 GPU）
docker run -e POLICY_SERVER_HOST=learner-host \
  robotfleet-actor

# 运行摄入服务
docker run -e NATS_URL=nats://nats:4222 \
  robotfleet-ingestion
```

---

## 算法能力矩阵

| 算法 | supervised_loss | q_value_head | iql_value_decomp | on_policy_logprob | value_head |
|------|:---:|:---:|:---:|:---:|:---:|
| BC | ✅ | | | | |
| HG-DAgger | ✅ | | | | |
| RECAP | ✅ | | | | |
| IQL | ✅ | ✅ | ✅ | | |
| DR-DQL | ✅ | ✅ | | | |
| PPO | | | | ✅ | ✅ |
| GRPO | | | | ✅ | |

> PPO/GRPO 当前为接口骨架，`compute_loss` 抛出 `NotImplementedError`，等待模型适配器实现 `ValueBridge.compute_logprob`。

---

## 测试

```bash
# 全量测试
pytest tests/ -q

# 按层级运行
pytest tests/unit/       -q   # 单元测试
pytest tests/contract/   -q   # 接口契约测试
pytest tests/integration/ -q  # 集成测试
pytest tests/e2e/        -v   # 端到端测试
pytest tests/load/       -v   # 并发压力测试（5 Actor × 10 Episode）
```

---

## 扩展指南

### 添加新模型适配器

1. 在 `adapters/models/<your_model>/` 下实现六个文件，每个对应一个 Protocol：
   - `source_adapter.py` → `ModelSourceAdapter`
   - `observation_codec.py` → `ObservationCodec`
   - `action_codec.py` → `ActionCodec`
   - `training_bridge.py` → `TrainingBridge`
   - `checkpoint_codec.py` → `CheckpointCodec`
   - `data_bridge.py` → `DataBridge`

2. 在配置文件中通过 dotted path 引用，`ModelRegistry.create()` 负责动态加载。

### 添加新算法插件

1. 实现 `AlgorithmPlugin` Protocol（`adapters/algorithms/<name>/plugin.py`）。
2. 在 `core/validation/algorithm_capability_guard.py` 的 `ALGORITHM_CAPABILITY_MATRIX` 中登记所需能力。
3. 启动时 `AlgorithmCapabilityGuard.check()` 自动做兼容性检查。
