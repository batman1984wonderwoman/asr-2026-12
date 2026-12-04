# Mandarin ASR Research & Optimization (2026-12)

面向企业微信单人中文语音消息（≤60s）与合规质检场景的端到端 ASR 选型、基准构建、长语音自适应增强与纯推理算法探索全记录。

## 项目演进目录

| 阶段 | 目录 | 核心内容与关键结论 |
|---|---|---|
| **Stage 1** | [`frontend-and-models/`](frontend-and-models/) | 模型冒烟选型（Qwen3-ASR-1.7B / 0.6B / Fun-ASR-Nano）与音频前端预处理（RMS -20dBFS 归一化保留，GTCRN 降噪伤精度弃用） |
| **Stage 2** | [`asr-benchmark/`](asr-benchmark/) | v1 600 条 SpeechIO + MUSAN 基准构建 |
| **Stage 3** | [`adaptive-asr/`](adaptive-asr/) | 长语音自适应分段滚动上下文算法 **G1**（`adaptive_asr.py`）：≤35s 透传，>35s 局部 Silero VAD 切分 + 滚动 `context` |
| **Stage 4** | [`asr-benchmark-v2-kaggle/`](asr-benchmark-v2-kaggle/) | 冻结 **996 条**多场景 Kaggle 纯离线评测（SpeechIO+MUSAN、FIN-CH 短/长、AISHELL-4）：Qwen3-ASR-1.7B + G1 在长语音精度、RTF 与 batch 吞吐上综合胜出 |
| **Stage 5** | [`asr-research-v3-codex/`](asr-research-v3-codex/) | 纯推理算法系统探索：局部重叠窗、Beam Search、反事实声学验真（CAV，已证伪）、文本 LLM 受限复核（GPT-5.4 mini / Gemini 3.5 Flash-Lite），以及**中时长（15–35s）固定 0.92× 单遍降速**（在 v2 与独立未见 MagicData 集上均显著降错且几乎零额外延迟） |
| **Archive** | [`notebooks-archive/`](notebooks-archive/) | 早期交互式探索 Notebook 归档 |

## 核心成果速览

- **冻结生产基线（`Qwen3-ASR-1.7B + G1`）**：996 条全集 Strict CER **3.454%**（1794 错），T4 平均延迟 **1.89s**（RTF `0.1828`），4.25 GB 显存，支持 `batch_size=8` 线性提速。
- **v3 关键新发现（中时长 0.92× 固定降速单遍推理）**：
  - 仅对 `15 < T ≤ 35s` 语音做 0.92× 重采样单遍识别，其余透传 G1；
  - **24 条独立未见 MagicData 自然对话**：Strict CER `4.003% → 3.595%`（98 → 88 错，7 胜 16 平 1 负，95% 聚类 CI `[-0.592, -0.214]` pp），平均延迟 `2.86s → 2.88s`；
  - **43 条 v2 15–35s 全量**：Strict CER `3.750% → 3.316%`（190 → 168 错，12 胜 27 平 4 负，95% CI `[-0.806, -0.120]` pp）；
  - **合并回 996 条全集**：Strict CER `3.454% → 3.412%`（-22 错，95% CI `[-0.082, -0.009]` pp），RTF `0.1798 → 0.1799`。
- **高质量负结果记录**：
  - 纯文本 LLM 直接纠错会严重破坏口语保真（GPT-5.4 mini 长语音错数 `375 → 416`）；
  - 同模型 teacher-forcing 反事实声学验真（CAV）受同源偏好与分布偏移影响，长语音错数反而升至 `402/405`；
  - 受限双路 LLM 复核在开发集略有效，但尾延迟翻倍且跨模型采纳一致率仅 Jaccard `0.25`，独立 11 条长语音与 G1 持平。

## 说明

- 大体积 `.wav` 音频和 Kaggle 上传压缩包托管于私有 Kaggle Datasets，未纳入本仓库；全部评测代码、配置、清单哈希、实验报告与汇总指标均已完整保留。
