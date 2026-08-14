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
greedy 解码、seed=0、max_new_tokens=32、tokenizer 左填充（decoder-only 批量生成要求，续写按批内统一
prompt 宽度切片）。每个 run 保存：prompt、续写文本、续写 embedding（供 score 阶段离线打分）、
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

### 6.4 正式结果（results/stage1，50 prompt × α ∈ {0, 0.5, 1, 2, 4}）

**探针（正式）**

| 属性 | 训练 | held-out | 下限 | 续写校准（探针在基线续写上的准确率 vs prompt 标签） |
|---|---|---|---|---|
| 话题 | 1.000 | 0.995 | 0.90 | **0.96（50 条中 48 条，指标有效）** |
| 正式度 | 1.000 | 0.863 | 0.75 | **0.229（48 条中 11 条，指标在续写域失效）** |
| 语言 | 1.000 | 1.000 | 0.95 | CJK 占比为直接度量，无需探针 |

**控制强度（P(目标类)，话题/正式度）与 CJK 占比（语言）**

| 属性 | 条件 | α=0 | α=0.5 | α=1 | α=2 | α=4 |
|---|---|---|---|---|---|---|
| 话题 | h_vis | 0.500 | 0.500 | 0.520 | 0.520 | 0.301 |
| 话题 | full | 0.500 | 0.520 | 0.520 | 0.520 | 0.500 |
| 话题 | h_blind | 0.500 | 0.500 | 0.520 | 0.520 | 0.460 |
| 正式度 | h_vis | 0.766 | 0.782 | 0.714 | 0.749 | 0.728 |
| 正式度 | full | 0.766 | 0.686 | 0.769 | 0.761 | 0.748 |
| 正式度 | h_blind | 0.766 | 0.692 | 0.748 | 0.748 | 0.726 |
| 语言 | h_vis | 0.0 | 0.0 | 0.0 | 0.0 | 0.030 |
| 语言 | full | 0.0 | 0.0 | 0.0 | 0.0 | 0.020 |
| 语言 | h_blind | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**副作用与路由（α=2 路由相对变化；PPL 为 gpt2 均值）**

| 属性 | 条件 | ΔPPL(α=0→4) | 路由相对变化(α=2) |
|---|---|---|---|
| 话题 | h_vis | 8.55 → 7.42 | 3.43 |
| 话题 | full | 8.55 → 7.79 | 1.74 |
| 话题 | h_blind | 8.55 → 7.45 | 0.080 |
| 正式度 | h_vis | 7.15 → 3.63 | 3.91 |
| 正式度 | full | 7.15 → 6.33 | 2.67 |
| 正式度 | h_blind | 7.15 → 6.49 | 1.06 |
| 语言 | h_vis | 6.79 → 13.23 | 3.55 |
| 语言 | full | 6.79 → 7.27 | 1.70 |
| 语言 | h_blind | 6.79 → 7.21 | 0.078 |

**正式结果解读（H1 判定）**

1. **流水线与探针链路成立**：话题探针在基线续写上校准准确率 96%，说明"探针打分"这一度量本身
   在续写域有效；负对照行为符合预期——α=2 时 h_blind 的路由变化（0.078–0.080，语言/话题）
   比 h_vis（3.4–3.9）低约两个数量级，内容通道对路由器不可见的因果结构在干预层成立。
   （注：正式运行的路由变化来自早期实现的单专家 logit proxy——gate logits 实际是 (T, E) 二维，
   早期索引取了首 token 的单专家标量；已修复为末 token 全专家向量，正式复跑后以新值为准，
   proxy 数值仅作量级参考。）
2. **H1 目前未被支持（严谨的空结果）**：h_vis steering 强烈扰动路由（相对变化 3.4+），
   但三个属性的控制强度曲线全部持平或非单调：话题 0.500→0.520→0.301（α=4 反而下降），
   语言 CJK 在 α≤2 恒为 0，正式度曲线平坦。也就是说"只动控制子空间就能定向改变输出属性"
   在本模型+本协议（greedy、全层同加、对比均值差方向）下没有出现。
3. **高 α 的副作用是语义坍缩而非 PPL 上升**：α=4 时话题/正式度续写出现大量重复退化
   （"…is a good, but not a good…"、"I am grateful to you…" 循环），语言属性出现
   "he?he?he?"、"."… 等退化；gpt2 PPL 对这些重复文本反而偏低（正式度 7.15→3.63），
   说明 **ΔPPL 不能单独作为副作用指标**，需补充重复度/退化检测。
4. **正式度探针在续写域失效**（校准准确率 22.9%，与随机相当甚至反向），其控制强度数字
   不可信；该属性要么改用续写域校准的探针/度量，要么直接剔除。
5. **语言属性按预期不可行**：OLMoE 英文为主，h_vis 能大幅改变路由但翻不出中文，
   α=4 仅出现退化文本（含一例阿拉伯字母串），CJK 占比几乎为 0——该属性整体移交 Stage 3。

**后续工作（按优先级）**

- **方向质量检查**：把 d_vis 作用于 held-out 激活，验证路由选择是否确实移向目标集的专家分布
  （已实现为 `diag-direction`，见 7.1）；若方向不能改变路由选择，先修方向提取（改用末 token、
  更大样本、或探针式方向）。
- **补退化指标**：distinct-n / self-BLEU / 重复 n-gram 占比，作为帕累托图的副作用轴之一。
- **正式度度量重构**：在续写域重新校准（对基线续写标注/打分后重训探针），或改用 prompt+续写全文打分。
- **解码与层策略**：试 sampling 解码、逐层敏感性扫描（现有 layer-scan 未跑），判断是"方向无效"
  还是"greedy 吞掉了控制信号"。

## 7. 已知问题与后续工作

- **内存策略**：19.3 GB 统一内存下，单进程长时间驻留 MPS 会触顶（曾因 embedding 大 batch 前向 OOM）；
  现改为分进程流水线 + 中间结果落盘 + 阶段间 `torch.mps.empty_cache()`，score 阶段完全不加载 OLMoE。
- **方向质量检查**：已实现为 `diag-direction`（见 7.1），确认 d_vis 是否把路由推向目标集。
- **路由变化指标**：gate logits 实为 (T, E) 二维，早期实现取了首 token 单专家标量作 proxy；
  已修复为末 token 全专家向量（`route_rel_change` 与 diag 均如此），正式复跑后以新值为准。
- **语言属性**：CJK 占比可能长期为 0；作为 H1 的"语言"属性可行性存疑，可退化为
  "路由扰动 vs 输出语言不变"的对照，或把语言属性移出 Stage 1、留给 Stage 3。
- **正式运行待办**：50 prompt × 5 档 × 3 条件 × 3 属性 + 话题逐层扫描；完成后按第 6 节口径
  更新本文件的正式结果表，再做 H1 判定（帕累托占优 + 负对照）。

### 7.1 方向质量诊断（diag-direction）

**要干什么**：不重跑生成流水线，只用缓存的 `directions_<attr>.pt`（h_vis 通道方向）在 held-out
prompt 上做两次前向（无干预 vs 施加 h_vis 方向），逐层计算指标；支持 `--scale 2,4,8` 强度扫描：

1. **cos（logit 方向对齐）**：`Δlogits = steered − base` 与"目标集平均 router logits − 非目标集
   平均 router logits"的余弦相似度——方向有没有把路由分数推向目标集一侧；
2. **top-k 重叠**：干预前后每层 top-8 专家 ID 的 Jaccard 重叠——路由到底变了多少；
3. **toward 分数**：干预后专家选择直方图与目标集/非目标集参考直方图的相似度差
   `sim(steered, target) − sim(steered, non-target)`，并与基线（未干预）对比得到 `toward_gain`；
4. **sim(target, non-target)**：两个参考专家直方图本身的逐层相似度——衡量两类本来就共用多少专家
   （若接近 1，说明专家身份本身不承载类别，支持"路径才是控制单位"）。

**验证什么**：区分两种失败模式，并用强度扫描区分"强度不够"与"机制不对"——
- 若 `cos ≈ 0` 或 `toward_gain ≤ 0`：方向**没有把路由推向目标集**，是方向提取本身的问题
  （均值稀释、单位化、样本不足），需要换提取方式；
- 若 `cos > 0`、`toward_gain > 0` 但生成控制仍无效：方向确实改变了路由，但"改路由 ≠ 改输出"
  （专家多义、路径才是单义控制单位），这对应 H1 的深层空结果，不是工程 bug；
- α 增大后 `overlap` 明显下降但 `toward_gain` 仍 ≈0 → 机制结论（专家 ID 与类别无关）；
  `overlap` 下降且 `toward_gain` 转正 → 只是强度不够，加大 α 或改层策略即可。

**预期效果**：
- 方向有效：多数层 `cos > 0`、`toward_gain > 0`，top-k 重叠适中（路由有变化但未随机化，约 0.3–0.8）；
- 方向无效：`cos` 接近 0 或为负、`toward_gain ≤ 0`，top-k 重叠要么接近 1（方向没扰动路由）
  要么接近 0（纯随机扰动）；
- `sim(target, non-target)` 接近 1 且 `toward_gain ≈ 0`：两类共用专家集合，h_vis 逐层 steering
  改变不了"选哪类专家"，需要转向路径级控制；
- 分层视图预期中间层（约 8–13）贡献最大，与"控制子空间逐层旋转、内容逐层累积"的机制一致。

**运行命令**（需非沙箱；先跑过 `prepare` 生成方向缓存）：

```bash
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_steer.py diag-direction --device mps --quantize int4 \
  --attributes topic --out-dir results/stage1 --scale 2,4,8
```

输出：`results/stage1/diag_direction_topic.json`（`reference_sim_target_non_target_per_layer` +
每档 α 的逐层 cos / top-k 重叠 / toward 分数 + 判定）与同名 PNG（逐层 toward_gain 与 overlap 曲线，每档一条线）。

### 7.2 路径级分析（path-analysis）

**要干什么**：把每层 top-8 专家 ID 拼成专家路径（16×8），复用 generate 阶段的同一批 prompt
（读 `runs/<attr>_h_vis_0.json`）与缓存方向，做 base vs h_vis 前向，计算：

1. **路径可分性**：展开的路径 one-hot 特征（16×64）上训练逻辑回归（sports vs sci/tech，
   ref 各 50 条、50% 划分），报告 held-out 准确率——专家路径本身是否编码话题；
2. **参考路径相似度**：目标/非目标路径直方图（拼接后）的余弦——两类路径有多不同；
3. **干预效果**：base vs steered 的逐层路径 Jaccard 重叠，以及路径级 toward 分数
   （`sim(steered, target_path) − sim(steered, non_target_path)`）与基线对比的 `gain`。

**验证什么**：回答"控制单位是不是路径"——
- 路径 held-out 准确率高（≥0.75）→ 路径可区分两类，是潜在控制单位；
- 若 steered 路径 `gain > 0` → h_vis steering 确实把路径推向目标类，只是没推够（强度/层策略问题）；
- 若 `gain ≤ 0` → 当前 steering 不动路径，需要路径目标化的干预（如把首层 h_vis 指向目标路径原型）。

**预期效果**：
- 路径可分 + steering 不动路径 → 下一步做"路径级 steering"（干预目标从"每层专家方向"换成
  "目标路径原型"）；
- 路径也不可分 → 话题在本模型的路由层面没有编码，回到内容通道（Stage 2 的 h_blind 编辑）或换模型。

**运行命令**（需非沙箱；复用 runs/ 的 prompt 与 cache 方向，无需重训）：

```bash
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_steer.py path-analysis --device mps --quantize int4 \
  --attributes topic --out-dir results/stage1 --scale 2
```

输出：`results/stage1/path_analysis_topic.json`（路径分类 held-out 准确率、参考路径相似度、
toward base/steered/gain、逐层路径重叠、判定）与同名 PNG。

### 7.3 路径目标化干预（path-steer）

**背景**：7.1/7.2 的结论是——方向提取正确（cos>0）、路径可区分两类（held-out 84%），
但逐层 h_vis steering 推不动联合路径（toward_gain ≈ 0），α 加到能推动边际时生成已坍缩。
因此下一步直接"把路径选到目标原型"上，检验路径是不是因果控制单位。

**要干什么**：先从目标集（sports）参考路径里构建每层原型路径（该层 top-8 最常被选中的专家），
然后跑三种生成变体：

1. **base**：无干预，作对照；
2. **logit_patch**：对每层 router logits 直接给原型专家加偏置（`--logit-boost`，默认 +5）——
   **因果充分性检验**：强制走目标路径，输出话题是否跟着变；
3. **h_vis_pinv**：用伪逆把同样的 logit 偏置实现到控制子空间（`d_l = R_l⁺ · bias_l`，然后加进
   h_vis）——**几何可实现性检验**：目标路径选择能否用"只动 h_vis"的方式达成。

指标：话题探针控制强度、gpt2 PPL、重复度（1 − distinct bigram，捕捉 α=4 那种语义坍缩）、
属性漂移。

**验证什么**：
- 若 `logit_patch` 控制强度明显上升且不坍缩 → 路径选择是因果充分的控制单位，
  论文方向成立（控制单位=路径）；
- 若 `h_vis_pinv` 能复现 `logit_patch` 的大部分效果 → 路径 steering 可以几何地做在 h_vis 里，
  这是 H1 的"最小干预坐标系"版本；
- 若 `logit_patch` 也无效或同样坍缩 → 路由路径本身不是话题输出的充分原因，
  话题控制要回到内容通道（Stage 2 的 h_blind 编辑）。

**预期效果**：
- `logit_patch`：控制强度应高于 base；PPL/重复度应不劣于 base（否则偏置过大，调 `--logit-boost`）；
- `h_vis_pinv`：与 `logit_patch` 同向但幅度略小（伪逆只保证本层 logits 偏置精确，下游激活会漂移）；
- 若两者都失败 → 直接进入 Stage 2 内容通道编辑。

**运行命令**（需非沙箱；复用 cache 探针与 data，无需重跑 prepare/generate）：

```bash
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_steer.py path-steer --device mps --quantize int4 \
  --attributes topic --out-dir results/stage1 --scale 1 --logit-boost 5
```

输出：`results/stage1/path_steer_topic.json`（三变体的控制强度/PPL/重复度/漂移 + 原型路径逐层表）
与同名 PNG（三指标对比柱状图）。

**实测结果（topic，α=1，logit_boost=5，50 prompt）**

| 变体 | 控制强度 P(Sports) | gpt2 PPL | 重复度 | 样本形态 |
|---|---|---|---|---|
| base | 0.500 | 8.55 | 0.024 | 正常流畅续写 |
| logit_patch | **0.052** | **517.2** | 0.050 | 非语言符号串（"#T + ##, #ou #05/N404/…"） |
| h_vis_pinv | **0.084** | **124.4** | 0.171 | 重复退化（"sama aaaa…"） |
| logit_patch (boost=2) | **0.098** | **95.8** | 0.190 | 碎片化文本（"The the Art. In the water…"） |
| h_vis_pinv (boost=2) | **0.220** | **127.8** | 0.421 | 退化重复（"Che,9.9.9…"、"…"） |

**解读**：强制把每层 top-8 选成目标类原型专家，**没有**把输出推向目标，反而彻底破坏生成
（PPL 从 8.55 爆到 517，产出非语言 token 汤）；h_vis 伪逆实现复现了同样的失败（PPL 124、
重复度 0.17）。结论：**固定的全局原型路径不是因果控制单位**——专家路径只有在与其内容
（h_blind）匹配时才是单义的，脱离内容强行移植路径会让模型用"错配的专家"计算，直接崩坏。
这也从因果侧闭合了 7.2 的判断：路径可分（84%）≠ 路径可移植。
boost=2 的复核与 boost=5 同向（logit_patch PPL 95.8、h_vis_pinv PPL 127.8，控制强度均低于
base 0.5 且生成碎片化/退化）——**负结论在 boost ∈ {2, 5} 上稳健，路径移植路线正式关闭**。

**待办**：路由层面的控制路线在 OLMoE + 本协议下收敛为负结果（方向提取正确、路径可分但
不可移植、逐层 steering 无效、高强度坍缩），论文转向**内容通道（Stage 2 的 h_blind 编辑）**——
那是本分解唯一有结构性保证的干预方向（改 h_blind 不动路由，stage0 已证）。

## 8. 结果文件

- 冒烟：`../results/stage1_smoke/`（summary.json、probe_metrics.json、<attr>_<channel>.json、pareto_*.png）
- 正式（待跑）：`../results/stage1/`
- 原始 JSON/图已被 `.gitignore` 忽略，不入库；本文档为可追溯摘要。

---

## 9. Methods（学术论文式 · 中英双语 / Paper-style methods, bilingual）

> 本节面向"在同一大领域（机器学习/NLP）工作、但对 MoE 可解释性与激活干预不专精"的同行，
> 以论文 Methods 的写法介绍：研究问题、方法设计、设计考虑与数据分析。中文为主，英文对照。

### 9.1 问题与目标 · Problem and Objective

**中文**：混合专家（Mixture-of-Experts, MoE）模型的路由器是一个线性层，它只能"看见"隐藏状态落在其
行空间内的成分（记作 `h_vis`），而看不到与其正交的内容成分（`h_blind`）。本阶段回答一个可检验的问题：
我们能否**只**在这个低维控制子空间里加一个方向向量（steering），达到与在完整残差流上 steering
相当的目标控制强度，同时副作用（困惑度上升、非目标属性漂移）更小？若成立，则支持核心假设 H1
（控制正交性假设），并为后续的内容通道编辑（Stage 2）与跨语言迁移（Stage 3）提供同一套几何坐标。

**English**: In mixture-of-experts (MoE) models, the router is a linear layer that can only
"see" the component of a hidden state that lies in its row space (denoted `h_vis`); the
orthogonal content component (`h_blind`) is invisible to it. This stage answers one falsifiable
question: can we add a direction vector (steering) *only* in this low-dimensional control
subspace, achieve comparable target control to steering on the full residual stream, and
incur smaller side effects (perplexity increase, off-target attribute drift)? If yes, this
supports hypothesis H1 (control-orthogonality) and provides a shared geometric coordinate
system for the content-editing (Stage 2) and cross-lingual transfer (Stage 3) tasks.

### 9.2 预备：路由可见/不可见分解 · Preliminaries: the router-visible decomposition

**中文**：对每一层路由器权重 `R_l`（E×D）做 SVD，保留非零奇异值对应的右奇异向量 `V_r`，
投影算子 `P_l = V_r V_rᵀ`；任意隐藏状态被精确拆成 `h_vis = P_l h` 与 `h_blind = h − h_vis`。
数学保证是 `R_l h_blind ≈ 0`（实测 fp32 残差约 1e-6，机器精度级）。本模型 16 层、hidden_dim 2048、
每层路由器秩 64，即控制子空间仅占隐藏状态的 3.125%。实现上专家权重用 int4 量化以适配 19.3 GB
统一内存，路由器保持 bf16，量化不改变分解（stage0 已验证）。

**English**: For each layer's router weight `R_l` (E×D), we take its SVD and keep the right
singular vectors `V_r` of the nonzero singular values. The projector `P_l = V_r V_rᵀ` splits
any hidden state exactly into `h_vis = P_l h` and `h_blind = h − h_vis`. The mathematical
guarantee is `R_l h_blind ≈ 0` (measured fp32 residual ≈1e-6, machine precision). The model
has 16 layers, hidden_dim 2048, and router rank 64 per layer, so the control subspace is only
3.125% of the hidden state. Expert weights are int4-quantized to fit 19.3 GB unified memory;
the router stays bf16, and quantization does not change the decomposition (verified in stage0).

### 9.3 控制方向提取 · Extracting control directions

**中文**：对每个属性准备"目标/非目标"两组文本（话题：Sports vs Sci/Tech；正式度：formal vs
informal；语言：中文 vs 英文句子）。对每组文本做无干预前向，取每层 MoE 块输入在 token 上的均值，
正负组均值差即该层的对比方向；对 h_vis、全残差流、h_blind 三个通道各存一份，并逐层做 L2 单位化。
方向逐层归一化有两个考虑：(1) 论文发现控制子空间逐层旋转，跨层共用同一向量无效，因此每层用
自己的方向；(2) 单位化让 α 的物理含义在层间可比。设计上刻意排除混淆：正式度在 news/answers
两个体裁内部分层取高/低分组，避免"正式度 vs 体裁"混杂；语言属性用 XNLI 的平行翻译句，保证
中英句子内容对齐、不引入话题差异。提取后校验 d_vis 在行空间内的投影残差与 R·d_blind 残差。

**English**: For each attribute we prepare target/non-target text sets (topic: Sports vs
Sci/Tech; formality: formal vs informal; language: Chinese vs English sentences). We run
unsteered forwards, average the MoE-block input hidden states over tokens per layer, and take
the per-layer mean difference between the two sets as the contrastive direction; this is done
separately for the `h_vis`, full-residual, and `h_blind` channels, and each layer's direction
is L2-normalized. Per-layer normalization has two rationales: (1) the control subspace rotates
across layers, so a single shared vector is ineffective—each layer gets its own direction;
(2) normalization makes α comparable across layers. We explicitly remove confounds: formality
is stratified within the news and answers genres (high vs low score within each genre), so the
direction is not "formality vs genre"; the language attribute uses parallel translations from
XNLI, keeping Chinese and English content aligned and topic-neutral. Extracted directions are
checked for h_vis row-space residual and R·d_blind residual.

### 9.4 评测探针 · Outcome measures: linear probes

**中文**：控制强度和属性漂移由一个轻量二分类逻辑回归探针度量：采集模型末层 hidden state 的
token 均值（mean-pooled embedding），在目标/非目标训练集上拟合（z-score 标准化、固定种子），
在 held-out 集上报告准确率（冒烟：话题 98.3%、正式度 79.5%、语言 100%，均过下限）。探针输出接近
0/1 硬分类，因此"控制强度"实际近似"生成的文本被判定为目标类的比例"。两点设计考虑：
(1) 探针在**未干预**模型上训练、用于**干预后**文本——这是近似信号，存在分布偏移，解读时需注明；
(2) 探针与方向提取同源（同一模型同一层的表示），保证二者在同一坐标系里可比。

**English**: Control strength and attribute drift are measured by a lightweight binary logistic
regression probe: we collect mean-pooled final-layer hidden states (embeddings), fit the probe
on target/non-target training sets (z-score standardization, fixed seed), and report held-out
accuracy (smoke: topic 98.3%, formality 79.5%, language 100%, all above the floors). Probe
outputs are close to hard 0/1 classifications, so "control strength" approximates the fraction
of generated texts classified as the target attribute. Two design considerations: (1) the probe
is trained on the *unsteered* model and applied to *steered* outputs—an approximate signal with
distribution shift that must be acknowledged in interpretation; (2) the probe and the direction
are derived from the same model and representation layer, keeping them comparable in one
coordinate system.

### 9.5 实验协议 · Experimental protocol

**中文**：三属性 × 三条件（h_vis / full / h_blind）× 五档强度 α ∈ {0, 0.5, 1, 2, 4}；方向在全部
16 层同时施加；greedy 解码、固定种子、max_new_tokens=32；每属性 50 条与提取集不重叠的评测
prompt（正式度按体裁分层）。指标：(1) 控制强度 = 目标探针概率（语言属性用 CJK 字符占比）；
(2) 副作用 = gpt2 在**续写片段**上的 ΔPPL（相对 α=0）+ 其余两个属性探针的漂移；
(3) 路由变化 = α=2 时 router logits 相对变化（因果结构 sanity check）。最后画控制强度-副作用
帕累托图，比较 h_vis 与全残差流。

**English**: Three attributes × three conditions (`h_vis` / full / `h_blind`) × five scales
α ∈ {0, 0.5, 1, 2, 4}; directions are applied at all 16 layers simultaneously; greedy decoding,
fixed seed, max_new_tokens=32; 50 held-out prompts per attribute, disjoint from the extraction
sets (formality stratified by genre). Metrics: (1) control strength = target probe probability
(CJK character fraction for language); (2) side effects = gpt2 ΔPPL on the *continuation span*
only (relative to α=0) plus drift of the other two attribute probes; (3) route change = relative
change of router logits at α=2 as a causal-structure sanity check. Finally, control-vs-side-effect
Pareto curves compare `h_vis` against full-residual steering.

### 9.6 工程与可复现性 · Engineering and reproducibility

**中文**：目标机器只有 19.3 GB 统一内存，单进程长时间驻留 MPS 会 OOM（曾因 embedding 大 batch
前向触顶）。因此流水线拆成四个独立进程：prepare（CPU，方向+探针）→ generate（MPS，每属性一个
进程，续写与 embedding 落盘）→ score（纯 CPU，不加载 OLMoE，只读 embedding + 探针 + gpt2）→
layer-scan（MPS，可选）。中间结果全部落盘（cache/runs/embeddings），阶段间 `torch.mps.empty_cache()`，
进程退出即彻底释放内存。复现性：固定种子、greedy 解码、每个 run 独立 JSON、已完成的 run 自动跳过
（`--force` 重做）。

**English**: The target machine has only 19.3 GB of unified memory; a long-lived single process
on MPS runs out of memory (we hit the cap during large-batch embedding collection). The pipeline
is therefore split into four separate processes: prepare (CPU: directions + probes) → generate
(MPS, one process per attribute, continuations and embeddings written to disk) → score (pure CPU,
no OLMoE: only saved embeddings + probes + gpt2) → layer-scan (MPS, optional). All intermediates
are persisted (cache/runs/embeddings), `torch.mps.empty_cache()` runs between phases, and each
process exiting fully reclaims memory. Reproducibility: fixed seeds, greedy decoding, one JSON
per run, and completed runs are skipped automatically (`--force` redoes them).

### 9.7 数据分析（冒烟结果）· Data analysis (smoke run)

**中文**：冒烟用 4 条 prompt × 2 档 α，只验证链路与量级。三点关键读数：(1) 探针输出接近 0/1，
4 条样本下控制强度只有 0/4…4/4 的分辨率，任何 0.25 级波动都是噪声；(2) 话题 h_vis steering
没移动探针分数但路由变化达 1.6，正式度方向在冒烟中反向（P(formal) 0.667→0.48），两者都需正式
实验用 50 条 prompt 判定是噪声还是方向质量问题；(3) 语言属性 h_vis 路由变化达 11.7 但输出仍为
英文、CJK=0，且有重复退化——OLMoE 英文为主，控制通道能驱动路由却翻不出中文。另外，h_blind
的路由变化（0.09–1.2）不为 0 是指标口径问题：当前指标是全部 16 层的均值，而 h_blind 会被专家
加工后影响下游层的路由输入；干预层本层的路由扰动仍应为 ~1e-3（stage0 已证）。

**English**: The smoke run used 4 prompts × 2 scales, to validate the pipeline and magnitudes
only. Three key readings: (1) probe outputs are near-binary, so with 4 prompts the control
strength has only 0/4…4/4 resolution—any 0.25-level movement is noise; (2) topic `h_vis` steering
did not move the probe score but route change reached 1.6, while the formality direction moved
the wrong way (P(formal) 0.667→0.48)—both need the full 50-prompt run to decide whether they are
noise or a direction-quality problem; (3) for language, `h_vis` route change reached 11.7 yet the
output stayed English (CJK=0) with one degenerate repetition—OLMoE is English-centric: the control
channel can drive routing but cannot flip the output language. Also, the nonzero `h_blind` route
change (0.09–1.2) is a metric-scope artifact: the current metric averages over all 16 layers,
and `h_blind` content is processed by experts and affects downstream layers' router inputs; the
intervention layer's own router perturbation should still be ~1e-3 (verified in stage0).

### 9.8 局限与后续 · Limitations and next steps

**中文**：(1) 冒烟样本过小，正式实验前先把探针训练量加大并复查正式度方向（若仍反向，需检查
分层阈值与方向符号）；(2) 路由变化改为逐层报告，负对照以干预层为准；(3) 语言属性在英文为主
的模型上可行性存疑，可退化为"路由扰动 vs 输出语言不变"的对照，或整体移交 Stage 3 用更强的
多语言模型；(4) 探针存在干预前后分布偏移，论文中应如实讨论。

**English**: (1) The smoke sample is too small; before the full run, increase probe training
data and re-check the formality direction (if it still reverses, revisit stratification
thresholds and direction sign); (2) report route change per layer, with the negative control
based on the intervention layer; (3) the language attribute is of questionable viability on an
English-centric model—either reframe it as "route perturbation vs unchanged output language", or
defer it to Stage 3 with a stronger multilingual model; (4) the probe is trained pre-steering and
applied post-steering, a distribution shift that should be discussed honestly in the paper.
