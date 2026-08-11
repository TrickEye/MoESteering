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
  --out results/stage0_verify.json

# 试图跑 MPS（--device mps；见下方已知问题）
PYTHONPATH=src /opt/anaconda3/envs/moe-steering/bin/python \
  scripts/stage0_verify.py \
  --model models/OLMoE-1B-7B-0924 \
  --device mps --quantize int8 \
  --out results/stage0_verify.json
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
- 方案：bitsandbytes int8 只量化专家（`llm_int8_skip_modules=["gate"]`），路由器保持 bf16，加载后 RSS 约 5.5GB。
- CPU + int8 已跑通前向；bnb 的 MPS int8 前向仍有状态（CB/SCB）未随模块搬移的报错，待修复。
- transformers 5.x 的 OLMoE 专家为 3D 参数、无法 bnb 量化，故锁定 4.49.0。
