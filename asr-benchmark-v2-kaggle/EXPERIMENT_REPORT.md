# ASR Benchmark v2 正式选型实验报告

> **实验日期**：2026-12-04  
> **硬件与环境**：Kaggle Cloud `NvidiaTeslaT4`（14.56 GB 显存），全部 GPU 评测均在 **`enable_internet: false`** 纯离线单卡（`CUDA_VISIBLE_DEVICES=0`）下运行；PyTorch `2.11.0+cu130`、CUDA `13.0`、Python `3.13.18`。  
> **独立工程目录**：`/Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/`

---

## 一、执行摘要与最终部署推荐

面向 **企业微信客户经理 ≤60 秒单人中文语音消息转录 $\rightarrow$ 下游 LLM 合规质检** 场景，在固定 **996 条** Benchmark v2（总时长 `10,308.73s` ≈ 2.86 小时）上对三套方案完成全量对照评测与两项专项实验：
- **方案 A（`qwen_native`）**：`Qwen/Qwen3-ASR-1.7B`（FP16）整段原生识别；
- **方案 B（`qwen_g1`）**：`Qwen/Qwen3-ASR-1.7B`（FP16）+ 冻结 `G1`（`<=35s` 复用 A，`>35s` 局部窗口 Silero VAD 切分 + 单遍滚动 `<=120` 字 `context`）；
- **方案 C（`firered_aed`）**：`FireRedTeam/FireRedASR2-AED`（官方默认 FP32 `use_half=False`、`decode_max_len=0`、`beam_size=3`，不外挂 VAD/Punc/LID）。

### 核心选型结论与部署推荐

1. **首推生产部署方案：`Qwen3-ASR-1.7B + G1`（`qwen_g1`，FP16，建议在线批处理上限 `batch_size <= 8`）**
   - **长语音质量与端到端稳定性占优**：虽然全集 996 条 Micro `NormNum CER v2` 上 `firered_aed`（**`3.32%`**）略低于 `qwen_g1`（`3.47%`）和 `qwen_native`（`3.51%`），但在 **`>35s` 长语音（56 条）** 上 `qwen_g1` 取得 **`3.04%`**（相对 `qwen_native` `3.22%` 改善 **27 胜 / 18 平 / 11 负**，净减 `22` 错），显著优于 `firered_aed`（`3.52%`）；在 **`45–60s` 最长档** `qwen_g1` 为 **`3.23%`**，相比 `firered_aed`（`4.19%`）错误率低 **`23.0%`**；在 **`FIN-CH` 长语音（60 条）** 上 `qwen_g1` 为 **`1.79%`** vs `firered_aed` `2.48%`。
   - **推理速度、尾延迟与批处理扩展性压倒性领先**：T4 单卡上 `qwen_g1` 平均延迟 **`1.89s`**（`P95 = 6.30s`，等效 `RTF = 0.1828`），而 `firered_aed` 平均延迟 **`4.38s`**（`P95 = 24.11s`，`RTF = 0.4234`），在 **`45–60s` 档达到 `49.56s`（`RTF = 0.9555`）**——比 `qwen_g1`（`9.47s`）慢 **`5.2×`**。批处理专项实测 `Qwen3-ASR-1.7B` 从 `bs=1 -> 4 -> 8` 吞吐由 **`6.20×` 线性提升至 `24.64×`**（`VRAM=6.03 GB`，CER `3.21%` 零损失）；而 `firered_aed`（FP32）在 `bs=4` 反而**降速**（`1.85× -> 1.26×`，`VRAM=12.34 GB`），在 **`bs=8` 触发两次 CUDA OOM 导致 16/32 条静默返回空列表**。
   - **合规质检链路开箱可用**：`Qwen3-ASR-1.7B` 原生输出带标点与大小写英文混合文本（`4.25 GB` 分配显存），无需再外挂 `FireRedPunc`；而 `FireRedASR2-AED` 输出为全小写无标点文本，若直接送入下游 LLM 合规质检会增加长句断句歧义成本。

2. **高精度短噪语音备选方案：`FireRedASR2-AED`（FP32，`batch_size=1`）**
   - 若业务流明确以 **`<=35s` 强噪声/远场短语音** 为主、对实时延迟（`RTF 0.28–0.50`）不敏感且可独立接入标点模型，`FireRedASR2-AED` 在 **`SpeechIO+MUSAN` 600 条**（`4.06%` vs `4.57%`，尤其 `5dB` 强噪 `5.10%` vs `5.60%`）、**`FIN-CH` 短语音官方 `B-CER`**（`4.39%` vs `5.10%`）及 **`AISHELL-4` 远场回归集**（`6.28%` vs `7.29%`）上精度领先，但必须部署强制 `1:1 sample_id` 对齐校验封装以防异常吞样本。

---

## 二、Benchmark v2 数据集构建与冻结核验

| 子集名称 | 条数 | 总时长 (s) | 时长分布 | 来源与隔离/核验情况 |
|---|---:|---:|---|---|
| **`speechio_musan`** | 600 | 3,775.29 | 全部 `<=35s`（1–18.7s） | `yuekai/speechio_test@bdba6aa3`（400 原生：`104 dev / 296 test`）+ `corypaik/musan@76f9882c`（100 组 `10dB` + `5dB` 配对）。V1 Cell 7 5 条锚点 **5/5 完全一致**，P0 60 条配对集总时长 **`450.1s`（锚点 `450.1s`）**、总参考字数 **`2250` 字（锚点 `2250` 字）** 100% 精确复现。 |
| **`finch_short`** | 300 | 2,917.34 | 全部 `1–20s` | `speechcolab/GigaSpeechBench@55ce5222` `FIN-CH/test/{00000,00001}.tar`（49 场录音按 `seed=2026` 隔离：34 场短语音专属池）。108 条含实体标注，共 144 个实体词次。 |
| **`finch_long`** | 60 | 2,359.74 | `20–35s`: 20 / `35–45s`: 20 / `45–60s`: 20 | 来自剩余 **15 场长语音专属池**（与短语音 **0 共用录音**）；从同一说话人连续区间直接截取，子集内同录音严格 `>=2.0s` 间隔且 0 重叠；经 Silero VAD 间隙筛查剔除 83/2,553 候选区间。48 条含实体标注，共 146 个实体词次。 |
| **`aishell4_test36`** | 36 | 1,256.36 | `<=35s`: 20 / `>35s`: 16 | 复用 `adaptive-asr/data/test_manifest.jsonl`，锁定 `AISHELL/AISHELL-4@aada7272` `ch0` 切片。**明确标注为固定回归评测集（非全新盲测集）**。 |
| **全集总计** | **996** | **10,308.73** | `<=35s`: 940 / `>35s`: 56 | 统一 `16kHz` 单声道 `PCM_16` WAV；`asr-smoke-v2` 对全部 **996/996** 文件 SHA-256 与 PCM_16 采样哈希校验通过。 |

---

## 三、全量主实验选型总表（996 条 × 3 方案）

指标口径说明：`Strict CER` 沿用全角转半角 + 小写 + 去除空白与全部 `P*` 标点；`NormNum CER v2` 通过全链路单元测试（保留 `{"%", ".", "+", "-"}` 与 `万/亿`/否定词）；`FIN-CH` 短语音 `B-CER` 采用官方 `CHN.py + hotword_wer.py` 口径，长语音 `B-CER` 明确标为**衍生指标**。

| 核心选型指标 | 方案 A：`qwen_native` | 方案 B：`qwen_g1` | 方案 C：`firered_aed` |
|---|---:|---:|---:|
| **1. 全集 Micro Strict CER (%)** | 3.50% (`1819/51938`) | 3.45% (`1794/51938`) | **3.31%** (`1720/51938`) |
| **2. 全集 Micro NormNum CER v2 (%)** | 3.51% (`1819/51837`) | 3.47% (`1797/51837`) | **3.32%** (`1721/51837`) |
| **3. `SpeechIO+MUSAN` (600) NormNum CER v2** | 4.57% | 4.57% | **4.06%** |
| **4. `FIN-CH` 短语音 (300) NormNum CER v2** | 2.35% | 2.35% | **2.22%** |
| **5. `FIN-CH` 短语音官方 `B-CER` / Recall** | 5.10% / 94.90% | 5.10% / 94.90% | **4.39%** / **95.61%** |
| **6. `FIN-CH` 长语音 (60) NormNum CER v2** | 1.91% | **1.79%** | 2.48% |
| **7. `FIN-CH` 长语音衍生 `B-CER`** | **2.52%** | 4.36% *(注1)* | 3.44% |
| **8. `AISHELL-4` 回归集 (36) NormNum CER v2** | 7.45% | 7.29% | **6.28%** |
| **9. 全集平均延迟 / P95 延迟 (s)** | **1.86s / 5.83s** | 1.89s / 6.30s | 4.38s / 24.11s |
| **10. 全集部署等效 RTF (`>35s` 独立 RTF)** | **0.1798** (**0.1680**) | 0.1828 (0.1800) | 0.4234 (0.8539) |
| **11. 独立运行峰值显存 分配 / 预留 (GB)** | **4.25 / 4.49** | **4.25 / 4.49** | 5.84 / 7.80 |
| **12. 工程异常 (`missing/empty/trunc/exc`)** | **0 / 0 / 0 / 0** | **0 / 0 / 0 / 0** | **0 / 0 / 0 / 0** |

> *注 1*：`qwen_g1` 在 `FIN-CH` 长语音上整体 `NormNum CER v2` 更低（`1.79%` vs `1.91%`）、非热词 `U-CER` 更低（`1.51%` vs `1.66%`），衍生 `B-CER` 升高主要由单条长样本 `finch_long_036` 的滚动上下文错误传播（`承销 -> 成交` 重复 4 次，+10 字全落在实体词上）所致，详见第五节案例剖析。

### 3.1 `Strict CER` 误差结构（S / D / I）

- **`qwen_native`**：`1819` 错（`S=1056 / D=535 / I=228`）
- **`qwen_g1`**：`1794` 错（`S=1044 / D=516 / I=234`）
- **`firered_aed`**：`1720` 错（`S=931 / D=391 / I=398`）——`FireRed` 替换与删除明显更少，但插入错误偏多（`398` vs `228/234`，含较多无标点口语语气词/叠字）。

---

## 四、分维度深入对比

### 4.1 按音频时长分层（`duration_breakdown.csv`）

| 时长区间 | 样本数 | 总时长 (s) | `qwen_native` CER v2 / 均耗 | `qwen_g1` CER v2 / 均耗 | `firered_aed` CER v2 / 均耗 (RTF) |
|---|---:|---:|---:|---:|---:|
| **`1–15s`** | 897 | 6,643.24 | 3.58% / **1.39s** | 3.58% / **1.39s** | **3.25%** / 1.83s (`0.2466`) |
| **`15–35s`** | 43 | 1,127.46 | 3.73% / **4.20s** | 3.73% / **4.20s** | **3.34%** / 13.01s (`0.4962`) |
| **`35–45s`** | 29 | 1,137.53 | 2.98% / **6.54s** | 2.81% / 6.94s | **2.66%** / 28.59s (`0.7288`) |
| **`45–60s`** | 27 | 1,400.51 | 3.42% / **8.77s** | **3.23%** / 9.47s | 4.19% / **49.56s** (`0.9555`) |
| **`<=35s` 合计** | 940 | 7,770.69 | 3.60% / **1.52s** | 3.60% / **1.52s** | **3.26%** / 2.34s (`0.2828`) |
| **`>35s` 合计** | 56 | 2,538.04 | 3.22% / **7.61s** | **3.04%** / 8.16s | 3.52% / **38.70s** (`0.8539`) |

- **关键发现 1（`FireRedASR2-AED` 长语音计算瓶颈）**：由于 Conformer 注意力与自回归束搜索（`beam_size=3`）在 FP32 下随音频帧长呈超线性增长，`firered_aed` 的 RTF 从 `1–15s` 的 `0.25` 恶化至 `45–60s` 的 **`0.96`**（单条 52 秒音频耗近 50 秒），且 `45–60s` 精度从 `35–45s` 的 `2.66%` 骤退至 `4.19%`。
- **关键发现 2（`G1` 在 `>35s` 触发子集上的净收益）**：在全部 56 条 `>35s` 样本上，相比 `qwen_native`，`qwen_g1` 达到 **改善 27 条 / 持平 18 条 / 变差 11 条（`2.45 : 1` 胜负比，净减少 `22` 个编辑错误，相对 CER 降幅 `5.57%`）**，平均仅增加 `+0.54s`（`7.61s -> 8.16s`），全集等效仅增 `+0.03s`。

### 4.2 声学条件与 100 组 MUSAN 配对加噪退化（`condition_breakdown.csv`）

| 数据组与声学条件 | 样本数 | `qwen_native` CER v2 | `qwen_g1` CER v2 | `firered_aed` CER v2 |
|---|---:|---:|---:|---:|
| `SpeechIO` 400 原生 | 400 | 4.19% | 4.19% | **3.81%** |
| `SpeechIO` 100 配对 · 原生 (`original`) | 100 | **3.95%** | **3.95%** | 4.14% |
| `SpeechIO` 100 配对 · `10 dB` 噪声 | 100 | 5.04% (`+1.09pp`) | 5.04% | **4.04%** (`-0.10pp`) |
| `SpeechIO` 100 配对 · `5 dB` 噪声 | 100 | 5.60% (`+1.65pp`) | 5.60% | **5.10%** (`+0.96pp`) |

`FireRedASR2-AED` 在中强环境噪声（10dB / 5dB）下抗噪稳健性显著优于 Qwen（10dB 几乎无退化，5dB 仅增 `+0.96pp` vs Qwen `+1.65pp`）。

### 4.3 `FIN-CH` 专业实体 `B-CER` 详细分母与召回率（`bcer_breakdown.csv`）

| 评价子集与口径 | 方案 | 含实体样本数 | 总实体词次数 | 热词字数分母 `b_ref_chars` | 非热词分母 `u_ref_chars` | `Giga-CER` | `U-CER` | **`B-CER`** | **Hotword Recall** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FIN-CH` 短语音（官方 `B-CER`）** | `qwen_native` / `qwen_g1` | 108 / 300 | 144 | 706 | 14,704 | 2.15% | 2.01% | 5.10% | 94.90% (`TP=670, FN=36`) |
| **`FIN-CH` 短语音（官方 `B-CER`）** | `firered_aed` | 108 / 300 | 144 | 706 | 14,704 | **1.91%** | **1.80%** | **4.39%** | **95.61%** (`TP=675, FN=31`) |
| **`FIN-CH` 长语音（衍生 `Derived B-CER`）** | `qwen_native` | 48 / 60 | 146 | 872 | 11,755 | 1.72% | 1.66% | **2.52%** | **97.48%** (`TP=850, FN=22`) |
| **`FIN-CH` 长语音（衍生 `Derived B-CER`）** | `qwen_g1` | 48 / 60 | 146 | 872 | 11,755 | **1.70%** | **1.51%** | 4.36% | 95.64% (`TP=834, FN=38`) |
| **`FIN-CH` 长语音（衍生 `Derived B-CER`）** | `firered_aed` | 48 / 60 | 146 | 872 | 11,755 | 2.41% | 2.33% | 3.44% | 96.67% (`TP=843, FN=29`) |

---

## 五、可视化趋势

| 子集与时长对比 | `FIN-CH` B-CER 与抗噪对比 | 专项实验（Batch 与 RMS） |
|---|---|---|
| ![CER by Dataset](results/figures/cer_by_dataset.png) | ![FIN-CH B-CER](results/figures/finch_bcer.png) | ![Batch Throughput](results/figures/batch_throughput.png) |
| ![CER by Duration](results/figures/cer_by_duration.png) | ![Noise Robustness](results/figures/noise_robustness.png) | ![RMS Effects](results/figures/rms_effects.png) |

---

## 六、两项专项实验结果

### 6.1 RMS 音量归一化专项（30 条非 P1 父样本：15 正常音量 + 15 自然偏低音量）

显式排除了 `frontend-and-models` P1 已使用的 10 条 SpeechIO 父样本（`speechio_zh00007_029` 等），从剩余基准集中抽取 15 条正常音量样本（均值 `-17.20 dBFS`）与 15 条自然偏低音量样本（AISHELL-4 远场，均值 `-42.12 dBFS`），并构造 `-25 dB` 衰减版本；对比 `Raw`（与主实验逐条 30/30 完全一致）与 `RMS Normalization`（目标 `-20 dBFS`，峰值限幅 `0.98`，CPU 前端均值仅 `0.40–1.29 ms`）：

| 样本组与声学条件 | 均值输入 dBFS $\rightarrow$ 输出 dBFS（增益） | `Qwen` Raw $\rightarrow$ RMS CER v2 | `FireRed` Raw $\rightarrow$ RMS CER v2 | 空输出数 |
|---|---|---|---|---:|
| 正常音量 · 原声 | `-17.20 -> -20.07 dBFS` (`-2.87 dB`) | `1.34% -> 1.34%`（无退化） | `1.17% -> 1.17%`（无退化） | 0 |
| 正常音量 · `-25dB` 衰减 | `-42.20 -> -20.07 dBFS` (`+22.13 dB`) | `1.17% -> 1.34%` | `1.17% -> 1.17%`（完全不变） | 0 |
| 自然低音量（远场）· 原声 | `-42.12 -> -20.58 dBFS` (`+21.54 dB`) | **`7.06%`** $\rightarrow$ `7.42%`（`+0.36pp`） | **`6.12%`** $\rightarrow$ `6.48%`（`+0.36pp`） | 0 |
| 自然低音量（远场）· `-25dB` 极弱 | `-67.12 -> -20.58 dBFS` (`+46.54 dB`) | `7.78%` $\rightarrow$ **`7.42%`**（`-0.36pp`） | `7.42%` $\rightarrow$ **`6.48%`**（`-0.94pp`） | 0 |

**专项结论**：
- `FireRedASR2-AED` 因内部执行 `CMVN`，在干净正常音频即使衰减 25dB（`-42.2 dBFS`）也保持 `1.17%` 零波动；
- 在 **`-67.1 dBFS` 极端微弱语音**下，RMS 归一化同时显著改善两个模型（FireRed `-0.94pp`、Qwen `-0.36pp`）；但在 **`-42.1 dBFS` 远场混响会议原声**下，强行抬升 `+21.5 dB` 会等比例放大房间底噪与混响尾音，导致两模型均微幅退化 `+0.36pp`。因此线上建议采用**门控式 RMS 归一化（仅当音频均值响度 `< -45 dBFS` 或 `-50 dBFS` 时触发兜底增益）**，而非无条件强拉 `-20 dBFS`。

### 6.2 批处理吞吐量专项（32 条代表性混合时长语音，总时长 `779.15s`，T4 14.56 GB）

| 模型 | `batch_size` | 总耗时 (s) | 吞吐率 (`audio_s / wall_s`) | 等效 RTF | 单条等效延迟 (s) | Peak 显存 分配 / 预留 (GB) | NormNum CER v2 | 异常样本数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-ASR-1.7B` (FP16)** | 1 | 125.67 | `6.20×` | 0.1613 | 3.93 | 4.20 / 4.49 | 3.21% | 0 |
| **`Qwen3-ASR-1.7B` (FP16)** | 4 | 48.24 | `16.15×` | 0.0619 | 1.51 | 4.92 / 7.31 | 3.21% | 0 |
| **`Qwen3-ASR-1.7B` (FP16)** | 8 | **31.62** | **`24.64×`** | **0.0406** | **0.99** | 6.03 / 8.99 | **3.21%** | **0** |
| **`FireRedASR2-AED` (FP32)** | 1 | 420.90 | `1.85×` | 0.5402 | 13.15 | 9.31 / 11.14 | 2.19% | 0 |
| **`FireRedASR2-AED` (FP32)** | 4 | 617.19 | `1.26×` | 0.7921 | 19.29 | 12.34 / 14.04 | 2.19% | 0 |
| **`FireRedASR2-AED` (FP32)** | 8 | 109.34 *(失败提前返回)* | *无效* | *无效* | *无效* | 13.32 / 13.69 | **80.77%** | **16 (`missing_output` / CUDA OOM)** |

**专项结论**：
- `Qwen3-ASR-1.7B` 批处理扩展性优异，`bs=8` 在 T4 上即可达成 **`24.64×` 实时吞吐**、显存仅 `6.03 GB` 且 **CER 完全无损（`3.21%`）**；
- `FireRedASR2-AED`（FP32）不适合在 15 GB T4 上做混合时长批处理：`bs=4` 因短长句 padding 齐步推进自回归解码导致速度反而比 `bs=1` 慢 `46.6%`；`bs=8` 两次发生 `CUDA OutOfMemoryError`，且原生 `FireRedAsr2.transcribe()` 内部 `try...except` 会吞掉 OOM 返回空列表 `[]`（被我们的封装层如实捕获为 `16` 条 `missing_output`）。

---

## 七、合规语义保真人工逐条核查（`semantic_cases.jsonl` 共筛出 136 条）

经自动合规规则筛查出 136 条样本并人工复核代表性案例，关键实质性错误 vs 无害差异如下：

1. **数字 / 金额关键错误（直接影响合规报价判定）**
   - `finch_short_044`（`14.34s`）：原文 `"等于我一百八十万炒股了"`；`qwen_native`/`qwen_g1` 漏掉 `"十"` 字误识为 **`"等于我一百八万炒股了"`**（金额少 `72` 万元！），`firered_aed` 正确识别为 `"一百八十万"`。
2. **否定词反转（直接影响承诺/免责语义）**
   - `finch_long_041`（`33.14s`）：原文 `"这个没问题吧 ... 对不对"`；`qwen_native`/`qwen_g1` 漏 `"没"` 识为 **`"这个问题吧 ... 对的"`**，`firered_aed` 完整保留 `"没问题吧 ... 对不对"`。
   - `test_M_R003S04C01_19`（`58.02s`，口语结巴）：原文 `"销售要去过需要"`；`qwen_native` 识为 `"要需需要"`，`qwen_g1` 与 `firered_aed` 均误插 `"不"` 字为 **`"要需不需要"`**。
3. **金融专业实体识别差异**
   - `finch_short_035`（实体 `寒武纪`）：`Qwen` 误识为 **`"航母机"`**，`FireRed` 正确识别为 **`"寒武纪"`**；
   - `finch_short_103`（实体 `高杠杆`）：`Qwen` 正确识别为 **`"高杠杆"`**，`FireRed` 漏字为 **`"高杠"`**；
   - `finch_short_112`/`113`（实体 `新质生产力`）：`Qwen` 误为 `"心智生产力"`，`FireRed` 误为 `"精致生产力"`/`"新制生产力"`（建议对特定投研/产品词通过 Qwen 原生 `context` 热词词表补充）；
   - `finch_short_011`（人工标注噪声示例）：说话人实际表达宏观经济术语 **"基钦周期"**（43 个月），`Qwen` 正确识别出 **`"基钦周期"`**，而原数据集标注文本错标为 `"基金周期"`（`FireRed` 也输出 `"基金周期"`）。
4. **`G1` 滚动上下文正/负向传播机制剖析（核心发现）**
   - **正向修复（27/56 条改善）**——如 `finch_long_033`（`43.8s`）：`qwen_native` 将 `"token方面的成本优势"` 误听为 **`"偷坑方面的成本优势"`**，`qwen_g1` 正确识别为 **`"token方面的成本优势"`**（编辑错 `10 -> 6`）。
   - **负向锁定传播（11/56 条变差中最突出案例）**——`finch_long_036`（`50.4s`，实体 `承销` 出现多次）：`qwen_native` 整段 0 错全部识对 **`"承销"`**；而 `qwen_g1` 首段误将 `"承销"` 识为 `"成交"` 后，通过滚动 `context` 传入第二段，导致后续所有 `"债券承销规模/承销指数/中资离岸债承销/股权融资业务承销规模"` **全部连锁误识为 `"成交"`**（单个样本 `0 -> 10` 错，几乎解释了全部 `FIN-CH Long` 衍生 `B-CER` 差距）。

---

## 八、局限性与后续上线建议

1. **实验局限性**：`AISHELL-4` 36 条为固定回归集而非盲测集；`FIN-CH` 长语音 `B-CER` 为衍生指标；长语音构建中的 Silero VAD 间隙过滤属启发式筛查，不能保证 100% 无极短漏标；`FireRedASR2-AED` 未启用外部 `FireRedPunc` 标点模块，若进入 LLM 质检需额外评估标点恢复延迟与显存。
2. **推荐落地配置**：
   - 主链路部署 **`Qwen3-ASR-1.7B (FP16) + G1`**：建议启用 `batch_size = 4 ~ 8` 处理 `<=35s` 短中语音以获得 **`16×–24×` 吞吐**，对 `>35s` 音频走 `G1` 分段，并在音频均值响度 `< -45 dBFS` 时按需触发门控式 RMS `-20 dBFS` 归一化；
   - 对固定高频产品名/合规词（如 `承销`、`新质生产力`、`寒武纪` 等），可在 `G1` 首段 `context` 注入精简业务热词词表并限制滚动 `prev_text` 对高风险同音词的覆盖，进一步抑制类似 `finch_long_036` 的上下文锁定风险。

---

## 九、交付产物索引

- 资源台账：[kaggle_resources.json](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/kaggle_resources.json)
- 冻结数据集清单与哈希：[manifest.jsonl](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/data/manifest.jsonl)、[dataset_summary.json](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/data/dataset_summary.json)、[audio_hashes.json](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/data/audio_hashes.json)
- 评测汇总表：[summary.csv](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/summary.csv)、[duration_breakdown.csv](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/duration_breakdown.csv)、[condition_breakdown.csv](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/condition_breakdown.csv)、[bcer_breakdown.csv](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/bcer_breakdown.csv)、[special_rms.csv](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/special_rms.csv)、[special_batch.csv](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/special_batch.csv)
- 逐条明细与语义案例：[per_sample.jsonl](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/per_sample.jsonl)、[semantic_cases.jsonl](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/results/semantic_cases.jsonl)
- 可复用指南：[README.md](file:///Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/README.md)
