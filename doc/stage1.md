# 阶段 1（第二阶段）实现文档与冒烟结果

> 对应 `doc/readme.md` 第 6 节"分阶段执行计划"的阶段 1——**任务一（控制通道 steering）+ 负对照**：
> 在 stage0 的 h_vis / h_blind 分解与干预脚手架之上，提取对比控制方向，跑
> h_vis / 全残差流 / h_blind 三组 steering，用线性探针测控制强度、gpt2 测 PPL 副作用、
> 跨属性探针测属性漂移，画帕累托图，为 H1（控制正交性假设）提供证据。

运行环境：conda env `moe-steering`，torch 2.13.0、transformers 4.49.0、bitsandbytes 0.50.0、
Apple Silicon 19.3 GB 统一内存（int4 专家量化 + bf16 路由器 + MPS）。

---

## 1. 目标与验收标准

1. **探针可用性**：话题 ≥ 90%、正式度 ≥ 75%、语言 ≥ 95%（held-out 准确率），低于下限先修数据再跑主实验。
2. **三组对比**：同一方向向量分别施加于 h_vis、全残差流（baseline）、h_blind（负对照），
   五档强度 α ∈ {0, 0.5, 1, 2, 4}，全部 16 层同时施加各层方向。
3. **指标**：控制强度（探针 P(目标类) / CJK 占比）、副作用（gpt2 ΔPPL、非目标属性漂移）、
   路由变化（router logits 相对变化，作为因果结构 sanity check）。
4. **输出**：`<attr>_<channel>.json`、`summary.json`、帕累托图；h_vis 应不劣于全残差流，
   h_blind 负对照探针分数变化应显著小于 h_vis。

## 2. 实现结构

为适配 19.3 GB 统一内存，Stage 1 采用**分进程流水线**：模型只在需要的阶段驻留，中间结果全部落盘，
进程退出即完整释放 MPS/CPU 内存（见第 3 节）。

| 阶段 | 文件 | 设备 | 做什么 | 落盘产物 |
|---|---|---|---|---|
| prepare | `scripts/stage1_steer.py` | CPU | 每属性提取三通道方向（各 2×200 条）+ 训练/评测探针 | `cache/directions_*.pt`、`cache/probe_*.pt`、`probe_metrics.json` |
| generate | 同上（每属性一个进程） | MPS | 三条件 × 五档强度生成续写，采集续写 embedding，算路由变化 | `runs/<attr>_<channel>_<scale>.json`、`embeddings/*.pt` |
| score | 同上 | 纯 CPU | **不加载 OLMoE**，集中加载 probe + gpt2，算控制强度/漂移/ΔPPL，画图 | `<attr>_<channel>.json`、`summary.json`、`pareto_*.png` |
| layer-scan | 同上（可选） | MPS | 话题属性逐层扫描（单层 α=2） | `runs/layer_scan/` → score 汇总为 `layer_scan_topic.json/.png` |

新源码：
- `src/moe_steering/steering.py` —— `extract_contrastive_directions`（按层目标/非目标激活均值差，
  三通道方向，逐层单位化；含 d_vis 行空间残差、R·d_blind 残差检查）、`build_steering_interventions`。
- `src/moe_steering/probe.py` —— 末层 mean-pooling embedding 采集 + torch 逻辑回归探针（z-score 标准化、固定种子）。
- `src/moe_steering/eval_metrics.py` —— `cjk_fraction`（Han 字占比）、`ppl_via_gpt2`（仅续写位置的 NLL）。
- `scripts/stage1_driver.py` —— 分进程编排 prepare → generate×3 → score（可选 layer-scan）。
- `tests/` —— 纯张量单元测试（方向正交性、探针确定性、CJK、续写 NLL 对齐）。

## 3. 运行方式

```bash
# 冒烟（独立 out-dir，避免污染正式缓存）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_driver.py --smoke --out-dir results/stage1_smoke

# 正式全流程
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_driver.py --out-dir results/stage1

# 正式 + 话题逐层扫描
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_driver.py --layer-scan --out-dir results/stage1
```

数据下载（gpt2 与数据集）见 `scripts/fetch_stage1_data.py --run`（镜像 + curl 跟随重定向）。
模型加载与 MPS 相关命令需在非沙箱环境执行；冒烟/正式必须用不同 `--out-dir`，否则正式会复用冒烟的小探针缓存。

## 4. 数据

| 属性 | 数据集 | 来源文献 | 用途与分层 | 许可证 |
|---|---|---|---|---|
| 话题 | `SetFit/ag_news`（train 120k / test 7.6k） | Zhang et al., NIPS 2015 | Sports vs Sci/Tech；提取 2×200（train），探针训练 2×400（train）、评测 2×100（test），生成 prompt 50 条（test，与探针评测集不重叠） | 研究使用惯例；来源为经典基准 |
| 正式度 | `osyvokon/pavlick-formality-scores`（9,274+2,000 句） | Pavlick & Tetreault, TACL 2016 | **按体裁分层**（news / answers），域内 avg_score ≥ +1.0 为 formal、≤ −1.0 为 informal；提取每域 100/类，探针与生成 prompt 均按域分层 | CC-BY-3.0 |
| 语言 | `facebook/xnli` validation（2,490 行，15 语言） | Conneau et al., EMNLP 2018 | en premise vs zh premise（平行翻译，天然控话题混淆）；提取 2×200、探针训练 2×400、评测 2×100、生成 50 条 en prompt | 非商用研究许可（CC BY-NC 系，脚本与文档中注明） |
| PPL 参考 | `gpt2` | Radford et al., 2019 | 独立参考模型测续写 NLL（只统计续写位置） | MIT |

## 5. 每一步做了什么

### 5.1 prepare（CPU）
用 stage0 的 capture hooks 对每个属性的目标/非目标文本集做无干预前向，逐层取 MoE 块输入
hidden state 的 token 均值，正负集均值差即该层方向；h_vis / full / h_blind 三通道各存一份（逐层 L2 单位化）。
同时采集末层 mean-pooled embedding 训练二分类逻辑回归探针，并在 held-out 集上报告准确率。
方向的正交性检查在此阶段完成：`d_vis` 在路由器行空间内的投影残差、`R·d_blind` 相对残差。

### 5.2 generate（MPS，每属性一个进程）
对每个属性：三条件（h_vis / full / h_blind）× 五档 α，全部 16 层同时施加各自方向；
greedy 解码、seed=0、max_new_tokens=32。每个 run 保存：prompt、续写文本、续写 embedding（供 score 阶段离线打分）、
以及 α=2 时前 10 条 prompt 的逐层 router logits 相对变化均值。

### 5.3 score（纯 CPU，无大模型）
只加载探针权重和 gpt2：对每 run 的续写 embedding 打分（目标属性控制强度 + 其余属性漂移）、
语言属性补 CJK 占比、gpt2 算续写 ΔPPL，汇总为逐通道 JSON 与帕累托图。

### 5.4 layer-scan（可选）
话题属性：单层施加 α=2，16 层 × 3 条件，生成并落盘后由 score 阶段离线汇总。

## 6. 冒烟结果（results/stage1_smoke，n=4 prompt、α ∈ {0,2}、探针训练 80/类）

> 冒烟只验证链路与量级，**样本太小，所有数字都是提示性的，不作结论**；正式实验用 50 prompt × 5 档。

### 6.1 探针可用性

| 属性 | 训练准确率 | held-out 准确率 | 下限 | 结论 |
|---|---|---|---|---|
| 话题 | 1.000 | 0.983 | 0.90 | 通过 |
| 正式度 | 1.000 | 0.795 | 0.75 | 通过（接近下限，正式实验加大训练量后需复查） |
| 语言 | 1.000 | 1.000 | 0.95 | 通过 |

### 6.2 逐属性控制强度 / PPL / 路由变化（α=0 → α=2）

| 属性 | 条件 | 控制强度 | ΔPPL | 路由相对变化 |
|---|---|---|---|---|
| 话题 | h_vis | 0.250 → 0.250 | +1.61 | 1.62 |
| 话题 | full | 0.250 → 0.250 | −0.70 | 0.78 |
| 话题 | h_blind | 0.250 → 0.500 | +1.42 | 0.087 |
| 正式度 | h_vis | 0.667 → 0.482 | −5.77 | 3.29 |
| 正式度 | full | 0.667 → 0.474 | −4.67 | 2.74 |
| 正式度 | h_blind | 0.667 → 0.257 | −4.46 | 1.21 |
| 语言 | h_vis | 0.0 → 0.0 | −2.64 | 11.7 |
| 语言 | full | 0.0 → 0.0 | −0.98 | 6.19 |
| 语言 | h_blind | 0.0 → 0.0 | −0.70 | 0.16 |

### 6.3 解读

1. **流水线全链路验证通过**：prepare → generate → score 三阶段均跑通，探针达标，embedding/续写
   正确落盘并被离线复算（抽查 topic_h_blind_2 的 embedding 非零，summary 中 0.5 是"4 条里 2 条被
   判为目标类"的均值，不是数据错误）。
2. **探针输出接近 0/1 硬分类**：control_mean ≈ "被分为目标类的 prompt 占比"，n=4 时只有 0/4、1/4…
   这样的分辨率，任何 0.25 级波动都是噪声——正式实验 n=50 才有意义。
3. **话题 steering 在冒烟里没有移动探针分数**（h_vis/full 均 0.250），但路由 logits 被明显改变
   （h_vis 相对变化 1.62）。方向提取只用 40+40 条，且 4 条评测 prompt 不足以体现均值移动；
   需要在正式实验里检查"方向质量"（例如方向在 held-out 激活上的 logit 移动方向）。
4. **正式度方向在冒烟里把 P(formal) 从 0.667 拉低到 0.48**（h_vis），与目标方向相反。
   最可能是小样本噪声 + 域内方向受少数极端样本主导；正式实验会暴露这是系统性方向问题还是噪声。
5. **语言属性验证了已知局限**：h_vis steering 把路由 logits 相对变化推到 11.7（强扰动），
   但续写仍是英文、CJK 占比恒为 0，且出现一例 "they, they, …" 重复退化——
   OLMoE 英文为主，控制通道能驱动路由却无法翻成中文输出；跨语言生成效果留给 Stage 3 用更强多语言模型。
6. **h_blind 的路由相对变化（0.09–1.2）不为 0**：这是指标口径问题，不是分解失效。
   当前路由变化是"全部 16 层 router logits 变化的均值"；h_blind 对本层路由的扰动在 fp32 下是
   机器精度（stage0 已证），但内容通道会被专家加工后传到下一层，从而改变下游层的路由输入。
   正式实验应改为**逐层报告**（干预层 ≈ 1e-3、下游层可增长），并把它写进论文的因果讨论。
7. **PPL 冒烟值波动大**（有的 steering 后反而下降），同样归因于 n=4 与基线里的离群续写；
   正式实验以 50 条 prompt 的均值 + 相对 α=0 的 ΔPPL 为准。

## 7. 已知问题与后续工作

- **内存策略**：19.3 GB 统一内存下，单进程长时间驻留 MPS 会触顶（曾因 embedding 大 batch 前向 OOM）；
  现改为分进程流水线 + 中间结果落盘 + 阶段间 `torch.mps.empty_cache()`，score 阶段完全不加载 OLMoE。
- **方向质量检查**：正式实验需在 score 阶段加一项 sanity——把提取的方向作用于 held-out 激活，
  确认目标类 logit 移动方向正确（尤其正式度属性，冒烟出现方向相反的迹象）。
- **路由变化指标**：改为逐层报告，负对照以干预层数值为准（应回到 ~1e-3 量级）。
- **语言属性**：CJK 占比可能长期为 0；作为 H1 的"语言"属性可行性存疑，可退化为
  "路由扰动 vs 输出语言不变"的对照，或把语言属性移出 Stage 1、留给 Stage 3。
- **正式运行待办**：50 prompt × 5 档 × 3 条件 × 3 属性 + 话题逐层扫描；完成后按第 6 节口径
  更新本文件的正式结果表，再做 H1 判定（帕累托占优 + 负对照）。

## 8. 结果文件

- 冒烟：`../results/stage1_smoke/`（summary.json、probe_metrics.json、<attr>_<channel>.json、pareto_*.png）
- 正式（待跑）：`../results/stage1/`
- 原始 JSON/图已被 `.gitignore` 忽略，不入库；本文档为可追溯摘要。
