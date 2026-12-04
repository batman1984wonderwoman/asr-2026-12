# ASR Benchmark v2（基于 Kaggle CLI 的离线可复用评测框架）

本目录为面向 **企业微信中文单人语音消息（≤60 秒）转录与下游合规质检** 的标准化离线 ASR 评测工程。所有基础数据集、模型权重与离线 `.whl` 依赖均已在 Kaggle 云端冻结，后续评测新算法/新模型时**零重复下载、零重复构建**。

---

## 1. 目录结构

```text
asr-benchmark-v2-kaggle/
├── config.json                  # G1 冻结参数（时长阈值 35s，VAD 15-25s，滚动 context<=120字）
├── kaggle_resources.json        # 已冻结的 Kaggle 资源 ID、版本号、挂载路径与 SHA-256 校验索引
├── data/
│   ├── manifest.jsonl           # 996 条 Benchmark v2 冻结清单
│   ├── smoke_ids.json           # 20 条全场景/全长段冒烟子集 ID
│   ├── dataset_summary.json     # 各子集统计、SpeechIO 历史锚点核验与 FIN-CH 池隔离详情
│   ├── audio_hashes.json        # 996 条音频文件 SHA-256 与 PCM_16 采样 SHA-256
│   ├── model_manifest.json      # 离线依赖 wheel（25 个）与模型文件哈希清单
│   └── aishell4_test_manifest.jsonl  # AISHELL-4 36 条固定回归集清单
├── src/
│   ├── metrics.py               # Strict CER 与 NormNum CER v2（保护小数点/百分比/正负号/单位/否定词）
│   ├── metrics_bcer.py          # GigaSpeechBench@5f59505d 官方 CHN.py + hotword_wer.py B-CER 封装
│   ├── semantic_audit.py        # 合规敏感差异自动筛查规则
│   ├── g1_adaptive.py           # 冻结版 G1 自适应分段 + 局部 VAD + 单遍滚动 Context 实现
│   ├── firered_wrapper.py       # FireRedASR2-AED 严格 1:1 sample_id 对齐与异常捕获封装
│   ├── kaggle_paths.py          # /kaggle/input 自动寻址、SHA-256 校验与纯离线 wheel 安装器
│   ├── bundle_job.py            # 单文件打包器（含源码树 SHA-256 校验）与 Kaggle CLI 封装
│   ├── analyze_results.py       # Step 7 本地全量统计、B-CER、语义核查与图表生成脚本
│   └── jobs/                    # Kaggle 云端任务入口脚本
│       ├── prepare_models.py    # （已冻结）CPU 模型与增量离线 wheel 准备
│       ├── build_benchmark.py   # （已冻结）CPU Benchmark v2 构建
│       ├── smoke_test.py        # GPU 纯离线 9 项门禁冒烟
│       ├── eval_qwen.py         # Qwen3-ASR-1.7B 原生 (A) 与 +G1 (B) 全量评测
│       ├── eval_firered.py      # FireRedASR2-AED (C) 全量评测
│       └── eval_special.py      # RMS 音量归一化与 Batch 吞吐量专项实验
├── jobs/                        # 由 bundle_job.py 生成的可直接 push 的单文件任务目录
├── results/                     # 从 Kaggle 拉回的逐条 JSONL、汇总 CSV、语义案例与图表
├── tests/                       # 本地全链路单元测试
└── EXPERIMENT_REPORT.md         # 最终选型分析与部署建议报告
```

---

## 2. 已冻结的云端持久化资源（请勿覆盖）

详见 [kaggle_resources.json](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/kaggle_resources.json)：

| 资源类型 | Kaggle 标识 | 冻结版本 | 说明 |
|---|---|---|---|
| **Benchmark v2 数据集** | `hitwanghaofan/asr-build-benchmark-v2` | `v2` | 996 条 16kHz mono `PCM_16` WAV + `manifest.jsonl` + `audio_hashes.json` |
| **模型与离线依赖包** | `hitwanghaofan/asr-prepare-models` | `v2` | `FireRedASR2-AED@2304afed`、`FireRedASR2S@4e7d9aaf`、25 个 Python 3.13 离线 `.whl` |
| **Qwen3-ASR-1.7B** | `qwen-lm/qwen3-asr/transformers/qwen3-asr-1.7b/1` | `v1` | Kaggle 官方模型挂载（Apache-2.0） |

> **安全红线**：`asr-build-benchmark-v2` 与 `asr-prepare-models` 已永久冻结，严禁再次对其执行 `kaggle kernels push`。如需扩展新数据或新依赖，请新建带 `-v3` 后缀的新 Kernel。

---

## 3. 零重复下载评测新算法（标准操作指南）

### 3.1 环境前置（本地 `uv` 与 Kaggle CLI）

- 本地 Python 严格复用公共虚拟环境 `/Users/bo/6/py/.venv`：
  ```bash
  uv run --project /Users/bo/6/py pytest -v tests/test_metrics_and_audit.py
  ```
- 若 Kaggle CLI OAuth 会话过期，先在终端刷新登录（切勿将凭据写入任何代码或日志）：
  ```bash
  /Users/bo/.local/bin/kaggle auth login
  ```

### 3.2 编写新算法任务入口

在 `src/jobs/eval_custom.py` 中直接复用 `src.kaggle_paths` 自动挂载与离线安装：

```python
import torch
from src.kaggle_paths import (
    find_benchmark_dir,
    find_models_prepare_dir,
    find_qwen_model_dir,
    install_offline_wheels,
    load_jsonl,
)
from src.metrics import eval_sample_metrics

def main():
    assert torch.cuda.is_available()
    bench_dir = find_benchmark_dir()
    prep_dir = find_models_prepare_dir()
    qwen_dir = find_qwen_model_dir(prepare_dir=prep_dir)

    # 纯离线安装增量 wheel，不改动预装 torch / torchaudio / CUDA
    install_offline_wheels(prep_dir / "wheels")

    manifest = load_jsonl(bench_dir / "manifest.jsonl")
    # 对每条样本计算推理与 eval_sample_metrics(ref, pred)，每条 flush 至 /kaggle/working/custom_per_sample.jsonl
```

### 3.3 单文件打包与提交（强制纯离线单卡 T4）

> **注意**：`kaggle kernels push` 对 `script` 类型任务仅上传 `code_file` 单个 `.py` 文件。务必通过 `src/bundle_job.py` 内联打包全部依赖模块与配置：

```python
from pathlib import Path
from src.bundle_job import build_bundled_job, kaggle_push

root = Path("/Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle")
build_bundled_job(
    project_root=root,
    entry_script=root / "src/jobs/eval_custom.py",
    out_job_dir=root / "jobs/asr-custom-eval",
    kernel_metadata={
        "id": "hitwanghaofan/asr-custom-eval",
        "title": "asr-custom-eval",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [
            "hitwanghaofan/asr-build-benchmark-v2",
            "hitwanghaofan/asr-prepare-models",
        ],
        "model_sources": ["qwen-lm/qwen3-asr/transformers/qwen3-asr-1.7b/1"],
    },
    include_rel_paths=[
        "src/__init__.py",
        "src/metrics.py",
        "src/g1_adaptive.py",
        "src/kaggle_paths.py",
        "config.json",
    ],
)
print(kaggle_push(root / "jobs/asr-custom-eval", accelerator="NvidiaTeslaT4"))
```

### 3.4 状态查询、拉取日志与回传结果

```bash
# 1. 查询运行状态（终止态为 KernelWorkerStatus.COMPLETE / ERROR / CANCEL_ACKNOWLEDGED）
/Users/bo/.local/bin/kaggle kernels status hitwanghaofan/asr-custom-eval

# 2. 任务 COMPLETE 后第一时间拉回输出（避免仅停留在临时工作区）
/Users/bo/.local/bin/kaggle kernels output hitwanghaofan/asr-custom-eval -p results/custom_eval -o

# 3. 若需仅拉取部分文件（例如跳过大体积文件），务必加 --file-pattern
/Users/bo/.local/bin/kaggle kernels output hitwanghaofan/asr-custom-eval -p results/custom_eval --file-pattern "^(.*\.jsonl|.*\.json|.*\.log)$" -o
```

### 3.5 与本轮基线横向对比

将新方案输出的 `custom_per_sample.jsonl` 按 `sample_id` 与 [per_sample.jsonl](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/per_sample.jsonl) 对齐，即可使用本地 `src/metrics.py`（`Strict CER` & `NormNum CER v2`）、`src/metrics_bcer.py`（官方 `B-CER`）和 `src/semantic_audit.py` 生成同口径对比表。
