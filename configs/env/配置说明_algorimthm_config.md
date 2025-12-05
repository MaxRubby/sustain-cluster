# [algorithm_config.yaml](cci:7://file:///e:/MyWorkSpaces/graduate-drl-sched/%E5%9F%BA%E7%BA%BF%E8%B0%83%E7%A0%94/sustain-cluster/configs/env/algorithm_config.yaml:0:0-0:0) 参数详解
#一轮执行的步数取决于start ~ end 之间的时长，15min/step , 所以7 x 24 x 60 / 15 = 672 步，一轮需要672 步 ， 20000000/672=29761.9047619
| 参数 | 含义 | 对 CPU / 内存 / 显存 的影响 | 典型取值建议 |
|------|------|-----------------------------|--------------|
| **name** | 采用的算法名称，当前仅 `SAC` | 无直接资源影响 | `SAC` |
| **gamma** | 折扣因子 (discount factor) | 仅数学常量，忽略 | 0.95 – 0.99 |
| **alpha** | SAC 温度系数，控制熵 | 同上 | 0.01 – 0.2 |
| **actor_learning_rate / critic_learning_rate** | 两个网络的学习率 | 影响 CPU/GPU 计算步次，**不影响显存** | 1e-4 – 3e-4 |
| **batch_size** | 每次更新采样的 transition 数 | • **显存**：前向 & 反向时张量大小≈ `batch_size × hidden_dim`<br>• **内存**：一次从 replay buffer 拷贝到 GPU 的数据量≈ `batch_size × max_tasks × obs_dim × 4B` | 单 GPU 4 GB：32~128 |
| **tau** | 软更新系数 (target 网络) | 无显著资源影响 | 0.005~0.01 |
| **replay_buffer_size** | 回放大小 (条目数) | **内存**≈ `replay_buffer_size × max_tasks × obs_dim × 4B`<br>示例：100 000×128×34≈1.7 GB | 笔记本 16 GB：50k–200k |
| **warmup_steps** | 只收集、不更新的随机步数 | 无直接影响 | 1k–20k |
| **total_steps** | 训练总步数 | 影响训练时长 | 0.5 M – 20 M |
| **update_frequency** | 环境步 / 参数更新 比 | 影响 CPU/GPU 计算密度 | 1 (每步都更新) |
| **policy_update_frequency** | Critic : Actor 更新比例 | 轻微计算差异 | 2 |
| **save_interval** | 步数间隔保存 checkpoint | I/O 频率 | 2k–10k |
| **log_interval** | 步数间隔写 TensorBoard | I/O 频率 | 100 |
| **hidden_dim** | MLP 隐层宽度 | **显存**≈ `O(hidden_dim²)`；<br>每次前向/反向 CPU / CUDA FLOPs 同比例增长 | 128–512 |
| **use_layer_norm** | 是否在 MLP 中用 LayerNorm | +≈5 % 计算 | true/false |
| **max_tasks** | **单个时间步**缓存的任务上限 (padding 长度)，**不是**“总任务数” | • **内存**线性增加：与 `replay_buffer_size` 同乘<br>• **显存**：Actor/Attention 输入维度 = `max_tasks × obs_dim`，越大显存越高 | 32–256 (个人电脑) |
| **device** | `'cpu'` / `'cuda'` / `'auto'` | 选择运算设备 | `auto` |
| **eval_frequency / eval_episodes** | 评估步距 / 回合数 | 影响额外推理时间 | 10 k / 5 |
| **use_attention** | 多任务模式是否改用 Transformer encoder | • **显存**随 `max_tasks²` 增长<br>• 计算量增加 1-2× | false (资源有限) |
| **attention.embed_dim** | 每个 token 的特征维度 | 显存、计算 ~ `embed_dim²` | 64–128 |
| **attention.num_heads** | Multi-head 数 | 显存、计算 ~ 线性增加 | 1–4 |
| **attention.num_attention_layers** | 堆叠层数 | 深度 × 显存、计算 | 1–3 |
| **attention.dropout / hidden_dim_ff** | Transformer 内部参数 | 显存小幅 | 0.1 / 64 |

## 关于 **max_tasks**

1. 环境每个时间步到达的 Pod 数可变 (`N_t`)。  
2. 为批量化训练，需要把 `N_t` 对齐到统一长度；`max_tasks` 就是**零填充长度上限**。  
3. 若 `N_t`>`max_tasks`，会截断多余任务（信息丢失）。因此应 ≥ 真实轨迹的 95-99% 分位数。  
4. 它不限制“总训练任务数量”；只是影响**单条 transition** 的张量形状。

## 内存 / 显存计算示例（浮点 4 B）

假设  
```
replay_buffer_size = 100 000
max_tasks = 128
obs_dim = 34
batch_size = 64
hidden_dim = 256
```

1. **ReplayBuffer 内存**  
   `100000 × 128 × 34 × 4B ≈ 1.66 GB`

2. **一次取 batch 进 GPU**  
   `64 × 128 × 34 × 4B ≈ 1.1 MB` （可以忽略）

3. **模型显存**  
   - MLP：`(obs_dim × hidden_dim + …) × 4B` ≈ 0.3 MB  
   - Transformer：增加 `max_tasks² × embed_dim` 级别显存，128²×64≈1 MB/层

> **调参经验**  
> - **内存不足**：先降 `replay_buffer_size` 或 `max_tasks`。  
> - **显存不足**：关掉 `use_attention`，减 `batch_size`、`hidden_dim`。  
> - **训练慢**：增 `batch_size`、开启 GPU (`device: cuda`)。

如需根据你的硬件给出更具体的配置，请提供可用 **RAM / GPU 显存**。