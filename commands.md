# 常用命令速查

本仓库（MoESteering，阶段 0 开发）运行过的关键指令，按用途整理。

## 1. 环境管理（conda）

```bash
# 创建环境
conda create -n moe-steering python=3.11 -y
conda activate moe-steering

# 环境内 Python / pip 路径
/opt/anaconda3/envs/moe-steering/bin/python
/opt/anaconda3/envs/moe-steering/bin/pip

# 安装/降级依赖（外网需走代理）
HTTPS_PROXY=http://localhost:7897 HTTP_PROXY=http://localhost:7897 \
  /opt/anaconda3/envs/moe-steering/bin/pip install \
  torch transformers accelerate safetensors huggingface_hub numpy tqdm bitsandbytes

# transformers 必须用 4.49.0（5.x 的 OlmoeExperts 是 3D 参数，无法被 bitsandbytes 量化）
HTTPS_PROXY=http://localhost:7897 HTTP_PROXY=http://localhost:7897 \
  /opt/anaconda3/envs/moe-steering/bin/pip install "transformers==4.49.0"
```

当前关键版本：torch 2.13.0、transformers 4.49.0、bitsandbytes 0.50.0、huggingface_hub 0.36.2。

## 2. 模型下载（HuggingFace）

HF 下载一律走 hf-mirror 镜像（临时环境变量），不要走代理：

```bash
# 镜像下载（推荐）
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  /opt/anaconda3/envs/moe-steering/bin/hf download \
  allenai/OLMoE-1B-7B-0924 --local-dir models/OLMoE-1B-7B-0924

# 校验完整性（应为 3 个分片共约 13.84GB：5.00 + 5.00 + 3.84 GB）
du -sh models/OLMoE-1B-7B-0924
ls -la models/OLMoE-1B-7B-0924
stat -f "%N: %z bytes" models/OLMoE-1B-7B-0924/model-0000*-of-00003.safetensors
```

其他外网访问（PyPI、GitHub 等）走代理 `http://localhost:7897`，同样用临时环境变量。

## 3. 阶段 0 验证

```bash
# CPU + int8 专家量化（当前可跑通；路由器保持 bf16 精确分解）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python \
  scripts/stage0_verify.py \
  --model models/OLMoE-1B-7B-0924 \
  --device cpu --quantize int8 \
  --out results/stage0/stage0_verify_int8_cpu.json

# CPU + int4 专家量化（nf4 + double quant；路由器保持 bf16）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python \
  scripts/stage0_verify.py \
  --model models/OLMoE-1B-7B-0924 \
  --device cpu --quantize int4 \
  --out results/stage0/stage0_verify_int4_cpu.json

# MPS + int4（当前可跑通；绕开 int8 在 MPS 的 CB/SCB 报错）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python \
  scripts/stage0_verify.py \
  --model models/OLMoE-1B-7B-0924 \
  --device mps --quantize int4 \
  --out results/stage0/stage0_verify_int4_mps.json

# MPS + int8 不可用（--device mps；见下方已知问题）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python \
  scripts/stage0_verify.py \
  --model models/OLMoE-1B-7B-0924 \
  --device mps --quantize int8 \
  --out results/stage0/stage0_verify_int8_mps.json
```

注意：加载模型和 MPS 相关命令必须在非沙箱（escalated）环境执行。

## 4. 诊断

```bash
# MPS 可用性（沙箱内会误报 False，必须在非沙箱跑）
/opt/anaconda3/envs/moe-steering/bin/python -c \
  "import torch; print(torch.backends.mps.is_built(), torch.backends.mps.is_available())"

# 查看模型配置
cat models/OLMoE-1B-7B-0924/config.json
```

## 5. 已知问题

- 18GB 统一内存下，bf16 全精度（13.8GB）在 MPS 上加载会 OOM。
- 方案：bitsandbytes 只量化专家（`llm_int8_skip_modules=["gate"]`，int4 分支同样生效），路由器保持 bf16。
- CPU + int8、CPU + int4、MPS + int4 均已跑通 stage0 验证（正交性断言 + 干预 smoke test）；int4 峰值内存约 7.0GB（`/usr/bin/time -l` peak memory footprint）。
- bnb 的 MPS int8 前向仍有状态（CB/SCB）未随模块搬移的报错；改用 int4（走 MPS 纯 PyTorch 回退路径）可绕开，MPS + int4 已跑通。
- MoE block 的 pre-hook 收到的隐藏状态是 3D（batch, seq, D），hooks/decompose 已按 2D 展平处理；早期版本会在 `R @ h.T` 处因 3D 批量 matmul 报错（所有 quantize 模式都会踩到，与量化无关）。
- transformers 5.x 的 OLMoE 专家为 3D 参数、无法 bnb 量化，故锁定 4.49.0。

## 6. 阶段 1（控制通道 steering）

阶段 1 用分进程流水线（19.3 GB 统一内存下模型按阶段装载/卸载，中间结果落盘），
详见 `doc/stage1.md`。数据下载命令用 `--run` 打印并执行；模型/MPS 命令需非沙箱运行：

```bash
# 数据 + gpt2 下载（打印命令；gpt2 需自行 curl，见脚本输出）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python scripts/fetch_stage1_data.py --run

# 冒烟（独立 out-dir）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_driver.py --smoke --out-dir results/stage1_smoke

# 正式（prepare CPU → generate MPS×3 → score CPU）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_driver.py --out-dir results/stage1

# 话题逐层扫描（可选，需先跑正式）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_driver.py --layer-scan --out-dir results/stage1

# 方向质量诊断（不重跑生成；验证 d_vis 是否把路由推向目标集；--scale 2,4,8 强度扫描）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_steer.py diag-direction --device mps --quantize int4 \
  --attributes topic --out-dir results/stage1 --scale 2,4,8

# 路径级分析（专家路径是否可分、steering 是否推动路径；复用 runs/ 与 cache，无需重训）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_steer.py path-analysis --device mps --quantize int4 \
  --attributes topic --out-dir results/stage1 --scale 2

# 路径目标化干预（base vs logit 直推原型专家 vs h_vis 伪逆实现；因果充分性+可实现性检验）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python -u \
  scripts/stage1_steer.py path-steer --device mps --quantize int4 \
  --attributes topic --out-dir results/stage1 --scale 1 --logit-boost 5
```

阶段要点：
- 冒烟与正式必须用不同 `--out-dir`，否则正式会复用冒烟的小探针缓存。
- `score` 阶段不加载 OLMoE，只读落盘的 embedding + 探针 + gpt2，出指标与图。
- 单阶段可断点续跑（已存在的 run 自动跳过，`--force` 重做）。
