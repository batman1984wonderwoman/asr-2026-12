# ASR Research v4 (`asr-research-v4`)

面向冻结 `Qwen/Qwen3-ASR-1.7B + G1` 的纯推理阶段新算法研究与生产级封装（零模型训练、零外部权重）。

详细实验结论、图表与全量 996 + 84 未见集指标请见 [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md)。

## 快速上手（生产模块 `adaptive_asr_v4.py`）

```python
from adaptive_asr_v4 import AdaptiveASRv4Config, transcribe_v4

# 默认推荐：80Hz HP + RMS -20dBFS + 同批次 2 视角 MSLE [1.00x, 0.92x]
# Full 996: Strict 3.329% (-65 vs G1, CI [-0.208, -0.044]), P95=6.15s (低于 G1 6.30s)
cfg = AdaptiveASRv4Config(mode="balanced")
res = transcribe_v4("path/to/audio.wav", cfg=cfg, asr_model=model, vad=vad)
print(res["text"], res["latency_seconds"], res["rtf"])
```

### 支持的 6 种预设模式

- `"balanced"`（**默认推荐**）：`msle_hp_100_092`，全场景无短板，996 全集 `-65` 错，P95 低于 G1。
- `"max_accuracy"`：`msle_hp_100_092_backctx`，在 >35s 长语音上自动叠加零 LLM 首段倒推上下文，996 全集 `-67` 错，FIN-CH Long 实体 B-CER `4.36% → 3.33%`。
- `"fast"`：单遍 `0.92×` 重采样，比 G1 更快（`1.80s` vs `1.89s`），996 全集 `-56` 错。
- `"conversational"`：双向原始 `[0.92×, 1.067×]` MSLE + 首段倒推，84 条未见自然对话 `-21` 错（CI `[-0.484, -0.023]`）。
- `"rms_universal"`：纯 RMS -20dBFS（无高通）+ `[1.00×, 0.92×]` + 首段倒推，996 与 84 双集同时严格显著。
- `"g1"`：冻结 v2 生产基线。

## 本地验证与绘图复现

```bash
# 运行 CPU 单元测试（信号处理、长度护栏、模式构造与全目录编译检查）
uv run --project /Users/bo/6/py python tests/test_v4_ops.py

# 重新汇总全量 996 / 84 未见集 / 86 长语音指标并重绘 4 张图表（需本地已有 per_sample.jsonl）
uv run --project /Users/bo/6/py python src/full_report_eval.py
uv run --project /Users/bo/6/py python src/eval_holdout_and_long.py
uv run --project /Users/bo/6/py python src/plot_v4.py
```

## 目录结构

- [`adaptive_asr_v4.py`](adaptive_asr_v4.py)：开箱即用的生产推理封装。
- [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md)：完整实验报告（直白解读 + 全部 13 套系统全量 996/84/86 数据）。
- [`src/logit_algorithms.py`](src/logit_algorithms.py)：同批次多倍速 Logit 融合（`MultiViewLogitFusionProcessor`）与音频前端实现。
- [`src/dir2_llm_prompter.py`](src/dir2_llm_prompter.py)：方向 2 零泄露 LLM 热词提示器。
- [`src/dir3_audio_judge.py`](src/dir3_audio_judge.py)：方向 3 多模态音频裁判探测脚本（负结果留档）。
- [`src/monitor_v4.py`](src/monitor_v4.py)：带 OAuth 自动刷新与 25 分钟 token 缓存的 Kaggle 事件监控脚本。
- [`results/figures/`](results/figures/)：4 张汇总可视化图表。
- [`tests/test_v4_ops.py`](tests/test_v4_ops.py)：单元测试套件。
