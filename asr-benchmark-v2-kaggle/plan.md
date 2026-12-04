# ASR Benchmark v2（基于 Kaggle CLI 的正式选型实验）最终执行计划（v2.1 已批准冻结版）

> **状态**：已审阅批准（含 7 项审查修订 + 8 项补充约束），可直接在新 Session 按本计划从 Step 1 全自动推进至最终报告交付。  
> **独立工作目录**：`/Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/`（严禁修改 `adaptive-asr/`、`frontend-and-models/`、`asr-benchmark/` 等历史目录及其产物）  
> **Kaggle 账户与配额（已实测）**：`hitwanghaofan`（`/Users/bo/.local/bin/kaggle`，CLI `2.2.5`），剩余 GPU 配额 **`30.00h / 30.00h`**  
> **本地 Python 规范**：复用公共虚拟环境 `/Users/bo/6/py/.venv`（使用 `uv run python`；安装本地缺失包用 `uv add --project /Users/bo/6/py <pkg>`；严禁 `pip` 或新建 `venv`）

---

## 一、核心目标与边界约束

1. **业务场景**：企业微信客户经理 60 秒以内中文单人语音消息转录 $\rightarrow$ 下游 LLM 合规质检。
2. **参评方案（仅此 3 项，不扩展新模型、不重调 G1、不做微调/语义切分/置信度门控/GTCRN 降噪）**：
   - **方案 A（`qwen_native`）**：`Qwen/Qwen3-ASR-1.7B` 原生整段识别（中文固定，无 context，无 VAD，无 RMS）。
   - **方案 B（`qwen_g1`）**：`Qwen/Qwen3-ASR-1.7B` + 已冻结 `G1`（`<=35s` 原生整段识别并直接复用 A 结果；`>35s` 局部窗口 Silero VAD `15–25s` 切分 + 单遍滚动末尾 `<=120` 字原生 `context`）。
   - **方案 C（`firered_aed`）**：`FireRedTeam/FireRedASR2-AED`（小红书第二代 1.1B 级 AED 模型，非第一代、非 8B LLM 版，不外挂 `FireRedVAD` / `FireRedPunc` / `FireRedLID`）。
3. **固定 Benchmark v2 目标规模**：**996 条**（SpeechIO+MUSAN 600 + FIN-CH 短语音 300 + FIN-CH 连续长语音目标 60 + AISHELL-4 远场长语音回归集 36）。
4. **专项实验安排**：因 30 小时 GPU 配额充裕，主实验完成后**正常开展 RMS 音量归一化专项与 Batch 吞吐量专项**。

---

## 二、已批准的工程规范与 8 项强制补充要求

### 2.1 `FireRedASR2-AED` 精度、配置与异常对齐规范（补充要求 1 & 6）
1. **优先采用官方默认 FP32（`use_half=False`）**：
   - 官方文档与推理脚本（`inference_asr_aed.sh`）默认 `use_gpu=True, use_half=False`（权重 `model.pth.tar` 为 `4.73 GB`，单张 15 GB T4 显存充裕）。
   - *注：上游 PR #63（`"%"` 输出修复）实为 RTX 4090 + LLM 版本报告的问题，不得在报告中直接表述为 AED 在 T4 上已证实存在同一问题。* 本次**无需深入研究半精度优化**，Smoke 阶段直接验证官方默认 FP32 在 T4 上的稳定性、耗时与显存即可冻结。
2. **解码与输入量纲配置**：
   - 采用官方 Python API 推荐配置：`beam_size=3, nbest=1, decode_max_len=0`（按编码器帧长动态设上限，避免 shell 示例中 `300` 对 60s 快语速语音造成截断）、`softmax_smoothing=1.25, aed_length_penalty=0.6, eos_penalty=1.0, return_timestamp=False, elm_weight=0.0`。
   - **内存波形幅值对齐**：为满足“从已解码音频开始计时”，注意 `FireRedASR2` 的 `KaldifeatFbank` 读取 16-bit PCM WAV 时预期 `int16` 量纲（`[-32768, 32767]`），不同于 Qwen 的 `float32 [-1.0, 1.0]`。Smoke 阶段必须断言内存 `(16000, wav_int16)` 输入与 `.wav` 文件路径输入的识别文本 **100% 逐字一致**。
3. **严防静默吞异常与丢样本（补充要求 6）**：
   - 源码审查发现，官方 `FireRedAsr2.transcribe()` 内部 `try...except` 在特征提取异常时返回空字符串 `""`，在 `model.transcribe` 异常时令 `hyps = []` 从而返回**空列表 `[]`**（直接导致输出条数少于输入条数）。
   - **强制措施**：推理封装层必须按 `sample_id` 做严格 **1:1 对齐校验**，显式捕获并区分记录 `missing_output`（返回空列表）、`empty_output`（文本为空）、`truncation`（解码长度触及编码帧上限）与 `exception`，**严禁静默剔除失败样本**（异常样本保留在全集分母中按空输出计编辑错误，并计入“工程异常数”）。

### 2.2 Kaggle 资源冻结、打包范围与离线环境兼容规范（补充要求 2, 7 & 8）
1. **确认 `kaggle kernels push` 真实上传范围（补充要求 2）**：
   - **关键机制说明**：对于 `kernel_type: "script"` 的任务，`kaggle kernels push -p <job_dir>` **仅上传 `kernel-metadata.json` 中 `code_file` 指定的单个 `.py` 文件**，不会自动上传同目录下的其他子文件夹、配置文件或上级 `src/` 目录！
   - **可靠打包方案**：本地代码按清晰的模块化结构维护在 `src/`、`config.json` 及必要清单（如 `adaptive-asr/data/test_manifest.jsonl`）中；编写本地轻量构建脚本 `src/bundle_job.py`，在每次提交前将任务入口与所需 `src/*.py`、`config.json`、必要小型元数据自动内联/打包生成无外部本地路径依赖的单文件 `jobs/<job_name>/run_job.py`（并在文件头写入源码树 SHA-256 校验码），彻底杜绝云端 `ModuleNotFoundError` 或缺失本地文件。
2. **Smoke 通过后永久冻结持久化资源（补充要求 2）**：
   - `hitwanghaofan/asr-build-benchmark-v2`（Benchmark 数据）与 `hitwanghaofan/asr-prepare-models`（模型权重 + 离线依赖）一旦通过 `asr-smoke-v2` 验证，**立即冻结对应 Kaggle Kernel，后续绝不再对其执行 `push` 覆盖或重跑**。若未来确需变更，必须新建带新后缀的资源名（如 `-v3`）。
   - 在 `kaggle_resources.json` 中完整记录：资源 ID、成功运行的版本号（version number）、挂载路径、数据/权重 SHA-256 哈希、上游仓库 commit 及依赖版本。
3. **离线 `.whl` 必须精确匹配 Kaggle GPU Runtime ABI，且不破坏预装 PyTorch/CUDA（补充要求 7）**：
   - Kaggle 镜像已预装经过验证的 GPU 版 `torch`、`torchaudio`、`numpy`、`scipy`、`pyarrow` 等核心库。若盲目 `pip download` 全量依赖，会拉取数 GB 的 `torch`/`nvidia-*` wheel 并在离线安装时覆盖破坏 Kaggle 原生 CUDA 环境。
   - **稳妥做法**：
     1. 先用极轻量探测（或在 `asr-prepare-models` 前置检查）确认 Kaggle 当前容器的精确 Python ABI（如 `cp310`/`cp311`/`cp312`、`manylinux` 平台标签）及预装 `torch` / `torchaudio` / `transformers` 版本；
     2. 在 `asr-prepare-models` 中使用 `--platform` / `--python-version`（或直接在相同基础镜像环境中）拉取增量依赖 wheel（`qwen-asr`、`silero-vad`、`kaldiio`、`kaldi_native_fbank`、`kaldialign`、`zhconv`、`whisper_normalizer`、`jiwer`、`cn2an`、`sentencepiece` 等），**显式排除/约束 `torch`、`torchaudio`、`torchvision`、`triton`、`nvidia-*` 不被替换**；若 `qwen-asr` 对 `transformers`/`accelerate` 有严格版本要求，在离线 wheel 中备齐并在 Smoke 中验证与预装 `torch` 零冲突。
     3. 自 `asr-smoke-v2` 起，所有 GPU 任务一律设置 **`enable_internet: false`**，通过 `--no-index --find-links` 离线安装并从 `/kaggle/input/...` 加载全部模型与数据。
4. **会话边界与结果及时回传（补充要求 8）**：
   - 运行中 `flush` 到 `/kaggle/working/` 仅作任务内日志与防缓冲保护，**只有 Kernel 状态变为 `COMPLETE` 后输出才会跨会话持久化保存**。
   - 每个评测任务控制在 **20–40 分钟**内完成提交，状态变为 `COMPLETE` 后**第一时间执行 `kaggle kernels output` 下载结果至本地 `results/` 并校验完整性**。

### 2.3 评价指标体系：`Strict CER` + `NormNum CER v2` + 官方 `B-CER`（补充要求 3 & 4）
1. **`Strict CER`（保持历史原口径不变）**：
   - `NFKC` 标准化 $\rightarrow$ 转小写 $\rightarrow$ 去除全部空白字符与 Unicode `P*` 标点，使用 `jiwer.process_characters` 计算字级 `S / D / I` 与 `Micro Strict CER`。
2. **`NormNum CER v2`（修复小数百分比与单字“十”，全链路单元测试）**：
   - 明确标记为 **`NormNum CER v2`**（如需与历史实验对比 `NormNum CER`，使用历史保存的原始转录文本按 `v2` 重新评分，不混用旧版数值）。
   - 转换流程：`NFKC` + 小写 $\rightarrow$ 清理数字间儿化音（如 `二十二点儿三 -> 二十二点三`）$\rightarrow$ 中文小数 `X点Y -> X.Y` $\rightarrow$ 明确中文整数（含单字 `十` 如 `十元 -> 10元`、`百分之十 -> 10%`，排除 `一下/一起/一定/十分/万一` 等非数词习语，保留 `万/亿` 数量级字不合并）$\rightarrow$ `百分之X -> X%` $\rightarrow$ **标点清洗阶段显式白名单保留 `{"%", ".", "+", "-"}`，仅剔除其余 `P*` 标点与空白**。
   - **全流水线单元测试（强制门禁）**：直接针对端到端评价函数 `eval_sample_metrics(ref, hyp)` 编写测试集并断言：
     - 等价豁免（`edits_normnum_v2 == 0`）：`"三百六十五元"` vs `"365元"`、`"二零二四年"` vs `"2024年"`、`"百分之八十"` vs `"80%"`、`"百分之二十二点儿三"` vs `"22.3%"`、`"百分之十"` vs `"10%"`、`"十块钱"` vs `"10块钱"`；
     - 合规红线绝不掩盖（`edits_normnum_v2 > 0`）：小数点（`"3.5%"` vs `"35%"`、`"3.5元"` vs `"35元"`）、百分号（`"80%"` vs `"80"`）、正负号（`"-5%"` vs `"5%"`、`"+3.2%"` vs `"-3.2%"`、`"负百分之五"` vs `"百分之五"`）、数量级与单位（`"200万元"` vs `"200元"` vs `"200"`）、否定词（`"不保本"` vs `"保本"`、`"没有风险"` vs `"有风险"`），且夹杂句号/逗号等常规标点时上述断言依然全部成立。
3. **`FIN-CH` 专业实体 `B-CER`（官方口径 + 长语音衍生标注）**：
   - 集成 `SpeechColab/GigaSpeechBench@5f59505d` 官方 `text_norm/CHN.py` 与 `scripts/hotword_wer.py`（`kaldialign` 字级对齐）；
   - **`FIN-CH` 短语音（300 条）**：作为**官方标准 `B-CER`** 主指标填入最终选型总表；
   - **`FIN-CH` 长语音（目标 60 条）**：明确标记为**衍生指标（Derived Long-Audio B-CER）**，与短语音分开报告；两者均同时披露**含实体样本数、总实体词次数、评价字数分母（`b_ref_chars`）及热词召回率（`Recall`）**。

### 2.4 Benchmark v2 四大子集构建细则（补充要求 4 & 5）
统一音频规格：**16kHz、单声道、无损 16-bit PCM WAV（`PCM_16`）**，构建完成后立即冻结 `manifest.jsonl` 与 `audio_hashes.json`（文件 SHA-256 + PCM 采样 SHA-256）。

1. **Dataset 1：`speechio_musan`（600 条：400 原生 + 100×10dB + 100×5dB）**
   - 锁定 `yuekai/speechio_test@bdba6aa3daeddb2996eaa31c44bbdf633a07a31f` 与 `corypaik/musan@76f9882cfa4475efe11508ac9aa32722f84ca5b7`，严格复用 `asr-benchmark-v1.ipynb` 的 `random.Random(42)` 构建与加噪代码，保存 100 组 `parent_sample_id` 配对关系。
   - 对照历史锚点自动核验（5 子集 dev/test 条数 `104/296` 与均长、V1 Cell 7 的 5 条样本原文/时长、P0 60 条配对集总时长 `450.1s` / 总参考字数 `2250` 字）。**若出现任何不一致，先排查代码或上游版本原因，严禁人为篡改抽样逻辑去凑历史统计量；如确无法精确复原，如实记录差异原因并直接冻结干净的 v2 数据**。
2. **Dataset 2：`finch_short`（300 条，`1–20s`）** & **Dataset 3：`finch_long`（目标 60 条：`20–35s` / `>35–45s` / `>45–60s` 各 20 条）**
   - 数据源：`speechcolab/GigaSpeechBench@55ce5222f21f314759f5bfe8212eff34cd730aa2` 下 `Vertical-Domain/data/FIN-CH/test/{00000,00001}.tar`（共 49 场完整录音、3,859 条人工标注段；严禁读取 `Vertical-Domain/results/` 模型预测目录）。
   - **子集间录音级隔离**：固定 `seed=2026` 将 49 场录音划分为 **15 场长语音专属池**与 **34 场短语音专属池**，实现长短子集间 **0 共用录音、0 时间重叠**。
   - **长语音构建与子集内防重叠（补充要求 4）**：
     - 直接从原始 `<aid>.wav` 截取同一 `speaker`、与其他说话人零重叠、内部相邻标注段间隙 `0 <= gap <= 1.0s` 的连续区间；
     - **同一录音内入选的长语音样本之间必须时间区间严格不重叠（且至少保留 `>=2.0s` 间隔）**，单场录音入选数设上限以保证主题与说话人多样性；
     - 对区间内 `>0.25s` 的标注间隙执行 Silero VAD 辅助质量筛查（剔除检出明显人声的区间；报告中如实说明 VAD 复核仅为启发式质量过滤，不代表绝对无漏标）；
     - **若严格筛选后合格长语音不足 60 条，如实采用实际合格数量并记录各档条数，绝不拼接独立短句或放宽标准凑数**。
   - **短语音均衡抽样（300 条）**：从 34 场专属录音的 `1.0–20.0s` 官方原生片段中按 `(recording_id, speaker)` 分层均衡抽样（`seed=2026`），完整保留官方 `sid`、时间戳与 `entities` 列表。
3. **Dataset 4：`aishell4_test36`（36 条远场长语音回归集）**
   - 直接读取本地 `/Users/bo/6/py/agy/daily/adaptive-asr/data/test_manifest.jsonl`，锁定 `AISHELL/AISHELL-4@aada72727856313b19d4a030383c426364931dbf` 下载对应 11 场 `.flac` 取 `ch0` 按原 `start_s`/`end_s` 精确切片，保持原 `sample_id` 与参考文本不变，报告中明确标注为**固定回归评测集（非全新盲测集）**。

---

## 三、分阶段实施路线图（新 Session 全流程执行清单）

### Step 1：本地工程搭建与离线单元测试（Mac 本地，`uv`）
1. 在 `/Users/bo/6/py/agy/daily/asr-benchmark-v2-kaggle/` 下创建 `src/`、`jobs/`、`data/`、`results/`、`config.json`。
2. 完整复用（只读拷贝，不改原目录）`/Users/bo/6/py/agy/daily/adaptive-asr/adaptive_asr.py` 与 `config.json` 中的 G1 冻结实现及 `test_manifest.jsonl`。
3. 实现并运行本地单元测试：
   - `src/metrics.py`：`Strict CER` + `NormNum CER v2`（跑通全部等价与合规红线端到端单元测试）；
   - `src/metrics_bcer.py`：封装 GigaSpeechBench 官方 `CHN.py` + `hotword_wer.py`；
   - `src/semantic_audit.py`：合规敏感差异定位规则（金额/收益率/小数/百分比、否定词反转、金融实体错漏、整句/尾句遗漏、G1 上下文传播案例）；
   - `src/kaggle_paths.py` & `src/bundle_job.py`：Kaggle `/kaggle/input` 自动寻址校验器 + 单文件任务打包器（确保 `kaggle kernels push` 上传完整代码与配置）+ CLI 状态监控/日志拉取工具。

### Step 2：CPU 数据构建与模型/离线依赖准备（Kaggle CPU 任务）
1. **环境探测与模型准备（`hitwanghaofan/asr-prepare-models`，CPU，`enable_internet: true`，`is_private: true`）**：
   - 记录 Kaggle 容器 Python 版本、平台 ABI 与预装 `torch`/`torchaudio` 版本；
   - 下载并校验 `FireRedTeam/FireRedASR2-AED@2304afed` 权重、`FireRedTeam/FireRedASR2S@4e7d9aaf` 推理源码及 `Silero VAD` 权重；
   - 校验 Kaggle 官方模型 `qwen-lm/qwen3-asr/transformers/qwen3-asr-1.7b/1` 挂载文件完整性与权重哈希（若可直接通过 `model_sources` 挂载一致权重则直接复用，否则一并落盘）；
   - 下载与当前 Kaggle Python ABI 匹配、**不覆盖预装 `torch`/`torchaudio`/CUDA** 的增量离线 `.whl` 包至 `/kaggle/working/wheels/`，输出 `model_manifest.json`。
2. **Benchmark v2 构建（`hitwanghaofan/asr-build-benchmark-v2`，CPU，`enable_internet: true`，`is_private: true`）**：
   - 构建全部 4 个子集的 16kHz `PCM_16` WAV 文件、`manifest.jsonl`、`smoke_ids.json`（固定 18–20 条覆盖全场景/全长段的冒烟集）、`dataset_summary.json`、`audio_hashes.json`；
   - 任务 `COMPLETE` 后立即通过 `kaggle kernels output --file-pattern` 将 `manifest.jsonl`、`smoke_ids.json`、`dataset_summary.json`、`audio_hashes.json` 拉回本地 `data/`（无需下载数 GB WAV 音频）。

### Step 3：GPU 冒烟与真离线持久化验证（`hitwanghaofan/asr-smoke-v2`）
- **配置**：`enable_gpu: true`, `machine_shape: "NvidiaTeslaT4"`, **`enable_internet: false`**, `is_private: true`；入口首行强制 `os.environ["CUDA_VISIBLE_DEVICES"] = "0"` 锁定单卡 T4；挂载 `model_sources` 与上述两个 CPU `kernel_sources`。
- **9 项冒烟门禁核查**（在固定 18–20 条 Smoke 样本上）：
  1. 纯离线（Internet Off）wheel 安装成功且未改动预装 PyTorch/CUDA；
  2. 新任务成功挂载 Benchmark 与模型资源，manifest 与音频 SHA-256 校验通过；
  3. `Qwen3-ASR-1.7B`（FP16）与 `FireRedASR2-AED`（官方默认 FP32）均正常离线加载；
  4. 输入采样率与内存波形量纲正确（断言 FireRed 内存 `int16` 输入与 WAV 路径输入输出 100% 一致）；
  5. 35–60s 长语音无截断、无乱码；
  6. 断言 `<=35s` 样本上方案 A 与方案 B 输出 100% 一致；
  7. `>35s` 样本上 G1 正常触发局部 VAD 分段、100% 覆盖 `[0, T]` 且滚动注入 `context`；
  8. `Strict CER`、`NormNum CER v2`、`B-CER`、同步计时、峰值显存（allocated / reserved）及异常计数器输出正常；
  9. 任务 `COMPLETE` 后 `kaggle kernels output` 成功拉回结果。
- **冻结动作**：Smoke 全部通过后，**正式冻结 `asr-build-benchmark-v2` 与 `asr-prepare-models` 版本，写入 `kaggle_resources.json`，立即自动进入全量评测**。

### Step 4：Qwen 原生（A）与 Qwen + G1（B）正式全量评测（`hitwanghaofan/asr-qwen-eval-v2`）
- 单张 T4、`batch_size=1`、`enable_internet: false`；
- 按实验优先级顺序执行：① `FIN-CH` 短语音 + 长语音 $\rightarrow$ ② `AISHELL-4` 36 条 $\rightarrow$ ③ `SpeechIO` 600 条；
- 全量运行方案 A；`<=35s` 样本直接复用 A 结果生成方案 B 记录（标记 `reused_from_a=True`），**仅对全部 `>35s` 样本实际运行 G1**（效率统计明确区分“`>35s` 独立实测”与“全集部署等效”）；
- 每条推理后 `flush` 写入 JSONL，任务 `COMPLETE` 后立即拉回本地 `results/qwen_eval/`。

### Step 5：FireRedASR2-AED（C）正式全量评测（`hitwanghaofan/asr-firered-eval-v2`）
- 独立 GPU 会话（单张 T4、`batch_size=1`、`enable_internet: false`），避免多模型同进程显存/缓存干扰；
- 按完全相同的样本顺序完成全集评测，严格执行 1:1 `sample_id` 对齐与空输出/截断/异常记录；
- 任务 `COMPLETE` 后立即拉回本地 `results/firered_eval/`。

### Step 6：两项专项实验（`hitwanghaofan/asr-special-v2`）
在单张 T4、`enable_internet: false` 下执行（完成后立即拉回 `results/special_eval/`）：
1. **RMS 音量归一化专项**：
   - 从固定数据中选取 **30 条未参与此前低音量实验**（显式排除 `frontend-and-models` P1 用过的前 10 条 SpeechIO 样本）的父样本：15 条正常音量语音 + 15 条自然偏低音量语音，并构造 `-25 dB` 衰减模拟版本；
   - 对 `Qwen3-ASR-1.7B` 与 `FireRedASR2-AED` 对比 `Raw`（原始样本直接复用主实验结果）与 `RMS Normalization`（目标 `-20 dBFS`，峰值限幅 `0.98`），记录实际 dBFS、增益、前端耗时及正常/低音量下的精度变化。
2. **批处理吞吐量专项**：
   - 固定抽取 32 条代表性语音（覆盖短中长时长），测试两个基础模型在官方支持的 `batch_size = 1 / 4 / 8` 下的总吞吐量（音频时长/总耗时）、单条等效延迟、峰值显存（allocated / reserved）及 CER 变化（G1 不开发额外批处理优化）。

### Step 7：本地综合评估、语义案例核查与最终交付（Mac 本地，`uv`）
运行本地汇总脚本生成全部交付物：
1. **核心数据表与图表（`results/`）**：
   - `per_sample.jsonl`（全样本 × 三方案完整明细）、`summary.csv`（12 项核心指标选型总表）、`duration_breakdown.csv`、`condition_breakdown.csv`（含 100 组加噪父子配对退化对比）、`bcer_breakdown.csv`（FIN-CH 短语音官方 B-CER 与长语音衍生 B-CER）、`special_rms.csv`、`special_batch.csv`、`semantic_cases.jsonl` 及 `figures/` 可视化图表。
2. **合规语义保真深度分析**：
   - 人工逐条核查规则筛出的代表性差异样本（金额/数字/百分比/小数点、否定词反转、基金/股票/宏观实体、关键风险提示遗漏、整句缺失、G1 滚动上下文正负传播），严格区分无害语气词差异与影响下游 LLM 合规判定的实质性错误。
3. **长期复用资产与报告**：
   - `kaggle_resources.json`：完整归档所有冻结资源 ID、版本号、挂载路径、SHA-256 及各评测 Kernel 运行记录；
   - `EXPERIMENT_REPORT.md`：包含规定选型总表、分维度客观对比、G1 触发子集胜负比（改善/持平/变差）、RMS 与 Batch 专项结论及明确部署推荐（如 FireRed 更优则如实推荐 FireRed）；
   - `README.md`：手把手说明如何直接挂载已冻结 Benchmark 与模型、如何用 `bundle_job.py` + Kaggle CLI 提交新算法评测、查询日志、下载结果并与本轮基线横向对比，彻底告别重复下载与重建。

---

## 四、已核实上游精确版本与本地复用索引（供执行直接引用）

| 资源项 | 精确路径 / 仓库标识 | 已核实 Commit / 版本 |
|---|---|---|
| G1 冻结代码与配置 | `/Users/bo/6/py/agy/daily/adaptive-asr/adaptive_asr.py` & `config.json` | 本地只读复用 |
| AISHELL-4 36 条清单 | `/Users/bo/6/py/agy/daily/adaptive-asr/data/test_manifest.jsonl` | 本地只读复用 |
| SpeechIO + MUSAN 历史脚本与锚点 | `/Users/bo/6/py/agy/daily/asr-benchmark/asr-benchmark-v1.ipynb` & `frontend-and-models/前端处理+model选型.ipynb` | 本地只读参考 |
| SpeechIO 数据源 | `yuekai/speechio_test` (HF Dataset) | `bdba6aa3daeddb2996eaa31c44bbdf633a07a31f` |
| MUSAN 噪声源 | `corypaik/musan` (HF Dataset) | `76f9882cfa4475efe11508ac9aa32722f84ca5b7` |
| GigaSpeechBench 数据源 | `speechcolab/GigaSpeechBench` (HF Dataset, `FIN-CH`) | `55ce5222f21f314759f5bfe8212eff34cd730aa2` |
| GigaSpeechBench 官方评测代码 | `SpeechColab/GigaSpeechBench` (GitHub, `CHN.py` + `hotword_wer.py`) | `5f59505deca717ebfd168a4938f55e3443236c9d` |
| AISHELL-4 音频源 | `AISHELL/AISHELL-4` (HF Dataset) | `aada72727856313b19d4a030383c426364931dbf` |
| Qwen3-ASR-1.7B 权重 | Kaggle Model `qwen-lm/qwen3-asr/transformers/qwen3-asr-1.7b/1` / HF `Qwen/Qwen3-ASR-1.7B` | Version `1` / `7278e1e70fe206f11671096ffdd38061171dd6e5` |
| FireRedASR2-AED 权重 | `FireRedTeam/FireRedASR2-AED` (HF Model) | `2304afed56eacfee6256dee5937ed22ffa0b64ec` |
| FireRedASR2S 推理源码 | `FireRedTeam/FireRedASR2S` (GitHub) | `4e7d9aaf4482a47cec1724807026b9b151926eb5` |
