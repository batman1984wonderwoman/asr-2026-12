# ASR v3 接续摘要

截至 2026-12-04 18:53 JST，用户要求暂停新增任务，保留已提交任务，并保全结果。仅继续状态查询、下载与离线分析。已停止等待独立 GPU 结果后自动创建 GPT Benchmarks 任务的进程。其他正在运行的监控只负责下载。

## 已完成

- 历史 996 条与 56 条长语音原始转录、段级差异、S/D/I 及真实语义个案已复算。56 条长语音 G1 375 错，整句 Oracle 349，局部编辑 Oracle 324。后两者使用参考，只衡量互补性。
- T4 初筛 160 条完整归档。同边界去 Context 371 错，重叠 368，三视角 360，对比长语音 G1 375。重叠法的单例「承销」贡献 −10 错，多于全组净收益。Beam、MBR 和变速跨模型融合也已归档。0.92 固定降速单遍在 104 条降 15 错，预先冻结的中时长路由待验证。
- T4 CAV 160 条归档。长语音 G1 375、真实音频打分 385、反转 CAV 402、静音 CAV 405。联用文本模型没有超过单独受限选择。冻结 CAV 的全集对照与极性探针已归档。
- GPT-5.4 mini 用 Kaggle Benchmarks 实测 `reasoning=none`。56 条回归集直接纠错 416、受限候选 369、原 G1 375。Gemini 3.5 Flash-Lite minimal 受限候选为 357。11 条独立长录音上，两种代理的最终受限方法均与 G1 同为 63 错。没有 DeepSeek-V4-Flash 实测。
- 报告在 `EXPERIMENT_REPORT.md`，面试讲解在 `INTERVIEW.md`，研究失败与账单单独记在 `RESEARCH_LOG.md`。当前证据不足以替换生产 G1。

## 已提交、待下载的私有 Kaggle 版本（20:20 JST 已更新终态）

| 阶段 | Kernel | 版本 | 终态 | 预计行数 | 本地目录 |
|---|---|---:|---|---:|---|
| 自然对话 T4 对照 | `hitwanghaofan/asr-research-v3-codex-holdout-1204` | 1 | `ERROR`（10.7s 触发轮子挂载路径硬校验 `/kaggle/input/asr-prepare-models`） | 60 | `results/holdout` |
| 中时长固定降速 | `hitwanghaofan/asr-research-v3-codex-speed-medium-1204` | 1 | **`COMPLETE`**（67/67 完整取回并完成评估） | 67 | `results/speed_confirm` |

### 补记：`speed-medium-1204` 确认结果（20:20 JST）
- **全部 67 条（43 v2 + 24 独立 MagicData）**：G1 288 错（3.832%）→ 0.92× 降速 **256 错（3.407%，-32 错，19 胜 43 平 5 负，95% 聚类 CI `[-0.682, -0.189]` pp）**，延迟 3.26s → 3.29s。
- **24 条独立未见 MagicData（18–34s）**：G1 98 错（4.003%）→ 0.92× 降速 **88 错（3.595%，-10 错，7 胜 16 平 1 负，95% CI `[-0.592, -0.214]` pp）**，延迟 2.86s → 2.88s。
- **43 条 v2 15–35s**：G1 190 错（3.750%）→ **168 错（3.316%，-22 错，12 胜 27 平 4 负，95% CI `[-0.806, -0.120]` pp）**，全量 996 条 Strict CER 从 3.454% 降至 **3.412%**（95% CI `[-0.082, -0.009]` pp，RTF 0.1798 → 0.1799）。

中时长任务的 67 条含 v2 的 43 条实际触发录音和 24 条固定独立录音。新方法只对 15 < T ≤ 35 秒使用 0.92 倍速单遍，其他时长透传 G1。冻结清单与配置分别见 `jobs/speed_confirm_freeze.json`、`data/independent_medium/independent_manifest.jsonl`。

这两个任务已有固定、已提交的私有 Notebook 版本。本地监控可以中断或跨会话重启。成功完成后可按版本取回输出，失败则取回 Kaggle 日志及可用的部分输出。未将运行中的临时工作目录当作持久成果。

## 恢复下载和分析

```bash
cd /Users/bo/6/py/agy/daily/asr-research-v3-codex
export UV_CACHE_DIR=/private/tmp/asr-v3-uv
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=../asr-benchmark-v2-kaggle:src

uv run --no-sync python src/monitor.py hitwanghaofan/asr-research-v3-codex-holdout-1204 \
  --version 1 --out results/holdout --expected 60
uv run --no-sync python src/monitor.py hitwanghaofan/asr-research-v3-codex-speed-medium-1204 \
  --version 1 --out results/speed_confirm --expected 67

uv run --no-sync python src/compare.py results/holdout/per_sample.jsonl --out results/holdout
uv run --no-sync python src/compare.py results/speed_confirm/per_sample.jsonl --out results/speed_confirm
uv run --no-sync python src/extend_full.py results/speed_confirm/per_sample.jsonl \
  results/speed_medium_full_v2.jsonl --policy medium_speed --methods speed
uv run --no-sync python src/compare.py results/speed_medium_full_v2.jsonl --out results/speed_medium_full_v2
```

这些命令只查询、下载、校验和统计。独立结果公布后保持已冻结配置。
