# ASR Research v3

面向 60 秒以内的普通话单人语音，研究冻结 Qwen3-ASR-1.7B 和 G1 还能否在推理阶段改善关键语义保真。历史源码、模型资源和 GPU 输出保持原样。本目录包含研究实现、私有任务打包件及实验数据。

## 研究主线

**Counterfactual Acoustic Verification（CAV，反事实声学验真）** 从整段与分段转录抽取有定位的局部候选。在同一模型、提示、上下文和位置下测真实音频对替换文本的优势，再测等长扰动音频上的优势。以两者差值筛选有额外声学支持的修改。模型和编辑均未训练，参考答案不进入任何推理路径。

[研究配置与对照设计](RESEARCH_PLAN.md) · [过程与失败记录](RESEARCH_LOG.md) · [报告](EXPERIMENT_REPORT.md) · [面试讲解](INTERVIEW.md)

## 本地复现

以下命令从本目录运行。复用公共 uv 环境。临时缓存解决 Codex 沙箱对用户缓存目录写入的限制。

```bash
export UV_CACHE_DIR=/private/tmp/asr-v3-uv
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=../asr-benchmark-v2-kaggle:src
uv run --no-sync python src/history.py
uv run --no-sync python src/lattice_oracle.py
uv run --no-sync python src/compare.py results/screen/per_sample.jsonl --out results/screen
uv run --no-sync python src/cav_diagnostics.py results/cav_screen/per_sample.jsonl --out results/cav_screen
```

最后两条需要对应任务的完整 GPU 输出。CAV 筛选结果从以下命令生成 996 条长触发策略全集。940 条短语音以原历史输出透传，56 条长语音用 GPU 筛选结果。独立验证使用新的完整音频。

```bash
uv run --no-sync python src/extend_full.py   results/cav_screen/per_sample.jsonl results/cav_full_v2.jsonl   --methods cav teacher_real cav_silence
uv run --no-sync python src/compare.py results/cav_full_v2.jsonl --out results/cav_full_v2
```

## 私有 Kaggle 资源

| 资源 | 用途 |
|---|---|
| [screen-1204](https://www.kaggle.com/code/hitwanghaofan/asr-research-v3-codex-screen-1204) | 160 条探索集，重叠窗、无提示、融合、beam 和变速 |
| [cav-1204](https://www.kaggle.com/code/hitwanghaofan/asr-research-v3-codex-cav-1204) | 160 条探索集，复用旧候选的反事实验真及对照 |
| [cav-cpu-1204](https://www.kaggle.com/code/hitwanghaofan/asr-research-v3-codex-cav-cpu-1204) | 6 条 Linux CPU 兼容性冒烟 |
| [independent-1204](https://www.kaggle.com/datasets/hitwanghaofan/asr-research-v3-codex-independent-1204) | 60 条分轨普通话对话录音，固定清单与波形 |

产物的前置路径可见 `jobs/*/kernel-metadata.json`。`build_job.py` 将历史指标、G1、离线准备器与 v3 脚本直接打成含 SHA-256 的单文件。监控器只接受已知状态，有限重试，终止后下载并检查确切输出条数。Kaggle CLI 可能在推送失败时返回 0，确认输出明确表示成功。

```bash
uv run --no-sync python src/monitor.py   hitwanghaofan/asr-research-v3-codex-cav-1204   --version 1 --out results/cav_screen --expected 160
```

## 三种成本口径

- 单条延迟从已加载模型、已解码的 16 kHz 单声道数组开始。首轮部分融合时间为各实际推理阶段之和，短场景跨模型使用历史 FireRed 计时。
- 额外音频比例是候选实际读取并执行 ASR 的音频秒数除以原长再减一。CAV 的额外编码包括所用对照音频，decoder 候选批次数单独留档。Beam 的内部搜索有额外计算，即使输入音频秒数相同。
- 重叠窗口和 CAV 分支支持同一条或多条按时长分桶的批处理。候选分支实现同一音频下共享编码的批处理。原生 v2 的 batch=8 测试不能外推为这套系统的吞吐量。

## 文本模型迁移

`src/llm_lattice.py` 中 `review_transcript(base, alternate, service, request_key)` 接受两份已生成的 ASR 文本。将 `service.complete(system, payload, cap)` 接到内部 DeepSeek 客户端，返回 `{"response": text, "stop": "stop"}`。返回结果的 `guarded` 为最终文本，附有争议片段、两次选择和语义门记录。此入口不执行实验用的直接纠错基线。未在 DeepSeek-V4-Flash 模型上测量过。

```bash
uv run --no-sync python src/llm_report.py results/llm_gemini_screen/per_case.jsonl
uv run --no-sync python src/llm_report.py results/llm_gemini_screen/per_case.jsonl --extend-v2-long-only
```

## 固定降速候选

冻结设置为 `jobs/speed_confirm_freeze.json`。私有 T4 任务 `asr-research-v3-codex-speed-medium-1204` 把 43 条 v2 中时长语音和 24 条独立中时长原录音在同卡进行原生与单遍固定降速对照。下载后先按原始 GPU 明细分析两种来源，再拼接长短两端的历史透传，计算整体指标。

```bash
uv run --no-sync python src/monitor.py   hitwanghaofan/asr-research-v3-codex-speed-medium-1204   --version 1 --out results/speed_confirm --expected 67
uv run --no-sync python src/compare.py results/speed_confirm/per_sample.jsonl --out results/speed_confirm
uv run --no-sync python src/extend_full.py results/speed_confirm/per_sample.jsonl   results/speed_medium_full_v2.jsonl --policy medium_speed --methods speed
uv run --no-sync python src/compare.py results/speed_medium_full_v2.jsonl --out results/speed_medium_full_v2
```
