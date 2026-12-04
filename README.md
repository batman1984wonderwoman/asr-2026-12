# Mandarin ASR Research & Optimization (2026-12)

面向企业微信单人中文语音消息（≤60s）与合规质检场景的端到端 ASR 选型、基准构建、长语音自适应增强与纯推理算法探索全记录。

## 项目演进目录

| 阶段 | 目录 | 核心内容与关键结论 |
|---|---|---|
| **Stage 1** | [`frontend-and-models/`](frontend-and-models/) | 模型冒烟选型（Qwen3-ASR-1.7B / 0.6B / Fun-ASR-Nano）与音频前端预处理（RMS -20dBFS 归一化保留，GTCRN 降噪伤精度弃用） |
| **Stage 2** | [`asr-benchmark/`](asr-benchmark/) | v1 600 条 SpeechIO + MUSAN 基准构建 |
| **Stage 3** | [`adaptive-asr/`](adaptive-asr/) | 长语音自适应分段滚动上下文算法 **G1**（`adaptive_asr.py`）：≤35s 透传，>35s 局部 Silero VAD 切分 + 滚动 `context` |
| **Stage 4** | [`asr-benchmark-v2-kaggle/`](asr-benchmark-v2-kaggle/) | 冻结 **996 条**多场景 Kaggle 纯离线评测（SpeechIO+MUSAN、FIN-CH 短/长、AISHELL-4）：Qwen3-ASR-1.7B + G1 在长语音精度、RTF 与 batch 吞吐上综合胜出 |
| **Stage 5** | [`asr-research-v3-codex/`](asr-research-v3-codex/) | 纯推理算法系统探索：局部重叠窗、Beam Search、反事实声学验真（CAV，已证伪）、文本 LLM 受限复核，以及**中时长（15–35s）固定 0.92× 单遍降速** |
| **Stage 6** | [`asr-research-v4/`](asr-research-v4/) | **纯推理突破与全量 996/84 验证**：同批次多倍速 Logit 融合（MSLE）、80Hz 高通+RMS 前端、>35s 零 LLM 倒推上下文（Back-Context）、LLM 热词提示器，以及生产级封装 [`adaptive_asr_v4.py`](asr-research-v4/adaptive_asr_v4.py) |
| **Archive** | [`notebooks-archive/`](notebooks-archive/) | 早期交互式探索 Notebook 归档 |

## 核心成果速览

- **冻结生产基线（`Qwen3-ASR-1.7B + G1`）**：996 条全集 Strict CER **3.454%**（1794 错），T4 平均延迟 **1.89s**（P95 `6.30s`，RTF `0.1828`），4.25 GB 显存。
- **v4 生产级突破（零训练、零外挂权重、全量 996 实测零外推，详见 [`asr-research-v4/EXPERIMENT_REPORT.md`](asr-research-v4/EXPERIMENT_REPORT.md)）**：
  - **默认推荐 `msle_hp_100_092`（80Hz 高通 + RMS -20dBFS + 同批次 2 视角 `[1.00×, 0.92×]` Logit 实时融合）**：996 全集 Strict CER **`3.454% → 3.329%`**（**-65 错，95% CI `[-0.208, -0.044]` 严格显著**），NormNum CER **`3.328%`**（基本追平 `FireRedASR2-AED` 的 `3.320%`），平均延迟仅 **`1.94s`**、P95 **`6.15s`**（比 G1 更低、比 FireRed 低 3.9× 且带标点），所有时长与 10dB/5dB 噪声分层全面改善。
  - **极致精度 `msle_hp_100_092_backctx`（叠加 >35s 零 LLM 首段倒推上下文）**：996 全集 Strict CER **`3.325%`**（**-67 错，CI `[-0.216, -0.047]`**），并将 `FIN-CH Long` 金融实体错字率 **B-CER 从 `4.36%` 降至 `3.33%`**（热词召回 `96.67%`，反超 FireRed `3.44%`）。
  - **极致吞吐 `resample_092`（单遍 0.92×）**：996 全集 **`3.346%`**（**-56 错，CI `[-0.212, -0.006]`**），延迟反而降至 **`1.80s`**（P95 `5.67s`）。
  - **84 条完全未见 MagicData 自然对话**：`msle_092_106_backctx` 降至 **`3.769%`**（**-21 错，CI `[-0.484, -0.023]`**）；纯 RMS 变体 `msle_rms_100_092_backctx` 在 996 全集（`-42`）与 84 未见集（`-16`）上**双集同时严格显著**。
  - **金融长语音可选外挂 `g1_llm_ctx_full`**：用轻量 LLM（约 \$0.0007/条）提炼领域热词注入 Qwen `context`，`FIN-CH Long >35s` 降至 **`1.623%`**（-20 错 = 相对降错 11.2%，8W/1L，CI `[-0.447, -0.046]`）。
- **高质量负结果记录（v3 + v4）**：
  - 纯文本 LLM 直接纠错会破坏口语保真（GPT-5.4 mini 长语音错数 `375 → 416`）；轻量多模态 LLM（`gemini-3.5-flash-lite` `input_audio`）独立听写 CER 高达 `9.19%`，不适合做音频裁判；
  - 同模型反事实声学验真（CAV）受同源偏好影响失效；保调变速 WSOLA 因帧拼接伪影在 183 条 v2 上多错 `+22` 字；
  - 纯低通对照 `kaiser_lp_100` 78/84 条输出一致（-2 错），从反面证明多倍速 Logit 融合收益确由声学多样性驱动。

## 说明

- 大体积 `.wav` 音频和 Kaggle 上传压缩包托管于私有 Kaggle Datasets，未纳入本仓库；全部评测代码、配置、清单哈希、实验报告与汇总指标均已完整保留。
