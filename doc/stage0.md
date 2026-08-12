# 阶段 0（第一阶段）实现文档与结果汇总

> 对应 `doc/readme.md` 第 6 节"分阶段执行计划"的阶段 0——**分解与钩子搭建**，也是本项目的第一阶段：
> 在 OLMoE（`allenai/OLMoE-1B-7B-0924`，本地 `models/OLMoE-1B-7B-0924`）上实现 h_vis / h_blind 分解、
> forward hook 断言 `R_l h_blind ≈ 0`，搭建 steering / patching 干预脚手架，并验证专家量化（int8 / int4）
> 下分解与干预的因果结构保持不变。

运行环境：conda env `moe-steering`，torch 2.13.0、transformers 4.49.0、bitsandbytes 0.50.0、accelerate 1.14.0（Apple Silicon，18 GB 统一内存）。

---

## 1. 目标与验收标准

1. **分解正确**：对每层路由器 `R_l = U Σ Vᵀ`，取非零奇异值对应的右奇异向量 `V_r`，构造投影算子 `P_l = V_r V_rᵀ`，
   `h_vis = P_l h`、`h_blind = (I − P_l) h`。数值上验证 `R_l h_blind ≈ 0`：fp32 下 `max|R h_blind| / max|R h| ≤ 1e-4`（实际应达到机器精度 ~1e-6）。
2. **干预语义正确**（smoke test，layer 8）：
   - 在 `h_vis` 加向量（steering）→ 明显改变路由 logits；
   - 替换 `h_blind`（patching）→ 几乎不改变路由 logits，但改变最终输出（"改内容不改路由"）。
3. **内存可行**：bf16 全精度（约 13.8 GB）在 18 GB 统一内存的 MPS 上 OOM；量化专家后 MPS 可加载并可跑前向。

## 2. 实现结构

| 文件 | 内容 |
|---|---|
| `src/moe_steering/model.py` | 模型加载：`load_model(model_id, dtype, device, quantize)`，支持 `none / int8 / int4`；`_move_to_device` 逐模块搬移；`get_moe_blocks` / `get_router_weights` 取每层 MoE 块与路由器权重 |
| `src/moe_steering/decompose.py` | SVD 分解：`decompose_router`（截断到非零奇异值）、`project` / `split`（h_vis / h_blind）、`router_residual`（正交性数值检查） |
| `src/moe_steering/hooks.py` | forward 钩子：`register_capture_hooks`（捕获激活 + 断言 `R h_blind ≈ 0`）、`register_gate_logits_capture`（抓每层路由 logits）、`Intervention` + `register_intervention_hooks`（h_vis / h_blind / full 通道的 add / set） |
| `scripts/stage0_verify.py` | 端到端验证脚本：4 个 prompts（中英）、16 层逐层正交性报告、layer 8 干预 smoke test，输出 JSON |
| `commands.md` | 环境、模型下载、各运行模式的命令速查 |

## 3. 关键设计决策

### 3.1 路由器保持原始 dtype，量化只作用于专家

OLMoE 在 transformers 4.49 中每层 MoE 块为 `gate`（`nn.Linear(hidden, num_experts)`，路由器）+ `experts`
（64 个 `OlmoeMLP`，各含 gate/up/down 三个线性层）。量化的目标是专家 MLP，路由器必须保持 bf16，
否则分解不再针对真实路由器权重。

实现上用 `BitsAndBytesConfig(llm_int8_skip_modules=["gate"])`：

- **int8**：`load_in_8bit=True`；
- **int4**：`load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype`。

该参数名虽带 `int8`，但 transformers 4.49 的 4-bit 替换分支同样检查 `llm_int8_skip_modules`，因此对 int4 同样生效
（已核对 `transformers/integrations/bitsandbytes.py::_replace_with_bnb_linear` 与 `quantizer_bnb_4bit.py`）。

### 3.2 MPS 加载策略：CPU 先加载，再逐模块搬移

bnb 的量化发生在权重加载时；`PreTrainedModel.to()` 会拒绝 8-bit / 4-bit 模型，而 `device_map` 分发对 8-bit 模型
也不支持。因此统一走：CPU 上 `from_pretrained`（`low_cpu_mem_usage=True`）→ `_move_to_device` 逐模块
`.to(device)`。对 4-bit 模型，`Params4bit.to` 会连同 `quant_state` 一起搬移，MPS 前向正常。

### 3.3 MoE block 前向是 3D 输入

OLMoE 的 `OlmoeSparseMoeBlock` 接收 `(batch, seq, D)` 隐藏状态。hooks 与 `router_residual` 统一先把输入
展平成 `(N, D)` 再投影 / 断言，避免 `R @ h.T` 在 3D 张量上触发批量 matmul 崩溃（该问题对所有量化模式都存在，
与量化无关，已修复）。

### 3.4 干预的 `set` 语义

- 单向量 `(D,)`：广播到该层全部 token；
- 矩阵 `(N, D)`：按 token 对齐替换（形状不符时报清晰错误）；
- smoke test 中两个 prompt token 数不同，替换时按重叠前缀对齐，其余 token 保持原样。

### 3.5 为什么 MPS + int4 可行而 int8 不行

bnb 0.50 的 MPS 后端对 4-bit GEMM 提供纯 PyTorch 回退（反量化 + 矩阵乘），且 4-bit 的量化状态
（`Params4bit.quant_state`）会随模块 `.to(device)` 一起搬移；而 int8 的 CB/SCB 状态未随模块搬移，
MPS 前向报错。因此 int4 成为 MPS 上的可行量化路径。

## 4. 运行方式

模型加载与 MPS 相关命令须在非沙箱（escalated）环境执行：

```bash
# CPU + int8 专家量化
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python scripts/stage0_verify.py \
  --model models/OLMoE-1B-7B-0924 --device cpu --quantize int8 \
  --out results/stage0/stage0_verify_int8_cpu.json

# CPU + int4 专家量化（nf4 + double quant）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python scripts/stage0_verify.py \
  --model models/OLMoE-1B-7B-0924 --device cpu --quantize int4 \
  --out results/stage0/stage0_verify_int4_cpu.json

# MPS + int4（当前可跑通）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python scripts/stage0_verify.py \
  --model models/OLMoE-1B-7B-0924 --device mps --quantize int4 \
  --out results/stage0/stage0_verify_int4_mps.json
```

## 5. 结果汇总

### 5.1 运行总览

| 运行 | 量化 | 设备 | 路由器 dtype | 最差 fp32 正交比 | 最差 bf16 正交比（信息项） | h_vis add→路由变化 | h_blind 替换→路由变化 | h_blind 替换→输出变化 | 总耗时 |
|---|---|---|---|---|---|---|---|---|---|
| int8_cpu | int8 | cpu | bf16 | 2.92e-6 | 5.00e-3 | 9.88e-2 | 3.88e-3 | 1.21e-1 | 40.5 s |
| int4_cpu | int4 | cpu | bf16 | 3.05e-6 | 5.89e-3 | 9.96e-2 | 3.91e-3 | 1.36e-1 | 40.3 s |
| int4_mps | int4 | mps | bf16 | 1.48e-6 | 5.74e-3 | 9.96e-2 | 3.91e-3 | 1.39e-1 | 41.9 s |

正交性断言阈值 `tol = 1e-4`，三组均 PASS；模型 16 层、hidden_dim 2048。

### 5.2 逐层分解（三组运行一致）

- 每层路由器秩 `rank = 64`，控制子空间占比 `control_dim_share = 3.125%`（64 / 2048）；
- fp32 正交比 `max|R h_blind| / max|R h|` 逐层在约 7.8e-7 ~ 3.1e-6 之间（远低于阈值）；
- 重建误差 `|h − h_vis − h_blind|` 为 0（浮点精确分解）；
- bf16 正交比（路由计算 dtype 舍入）约 3e-3 ~ 5.9e-3，三种量化之间无差异，说明该残差只来自 dtype 舍入，与专家量化无关。

### 5.3 内存（MPS + int4）

`/usr/bin/time -l` 记录：peak memory footprint ≈ 6.96 GB，max RSS ≈ 7.57 GB。
对比 bf16 全精度（约 13.8 GB）在 18 GB 统一内存上加载 OOM，量化后 MPS 可完整跑通
前向 + 正交性断言 + 干预 smoke test。

## 6. 结果解读

1. **分解的因果保证成立**：fp32 下 `R h_blind ≈ 1e-6 · R h`，是 SVD 投影的机器精度水平，
   意味着"路由器看不见 h_blind"在当前实现中是精确成立而非统计近似。
2. **量化不破坏分解**：int8 / int4 只量化专家权重，路由器保持 bf16，正交性与 bf16 舍入水平均与
   量化方式无关（三组运行的 fp32 残差同量级）。
3. **干预行为符合预期（H1/H2 方向）**：在 `h_vis` 加向量使路由 logits 相对变化 ~1e-1；
   替换 `h_blind` 后路由 logits 相对变化仅 ~4e-3（恰为 bf16 舍入水平），而最终输出相对变化
   ~1.2e-1~1.4e-1——"改内容不改路由"的结构性验证通过。

## 7. 已知问题与后续工作

- **MPS + int8 仍不可用**（CB/SCB 状态未随模块搬移的报错），当前以 int4 绕开；后续若需 int8 需在 bnb 侧
  修复模块搬移逻辑。
- **transformers 5.x 不适用**：其 OLMoE 专家为 3D 参数，无法被 bnb 量化，故锁定 transformers 4.49.0。
- **量化对生成质量的影响尚未评测**：本阶段只验证分解与干预的因果结构不变性；量化后的困惑度 / 路由一致性
  对比属于后续实验内容。
- 原始 JSON 位于 `results/stage0/`（该目录已被 `.gitignore` 忽略，不入库）；本文档是入库的可追溯摘要，
  完整逐层数值见对应 JSON。

## 8. 结果文件

- `../results/stage0/stage0_verify_int8_cpu.json`
- `../results/stage0/stage0_verify_int4_cpu.json`
- `../results/stage0/stage0_verify_int4_mps.json`
