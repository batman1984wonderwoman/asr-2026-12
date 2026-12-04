# 实际参考资料

- Qwen3-ASR 技术报告。核对 ASR 与 ForcedAligner 的目标、架构与评估边界。ForcedAligner 的时间戳任务以已给定文本为条件，未作为本研究的词正确性打分器。[Shi 等，Qwen3-ASR Technical Report](https://arxiv.org/abs/2601.21337)
- Qwen3-ASR Transformers 官方源码。外层 `generate` 把共享生成参数传给 Thinker，并固定返回结构化生成结果。包内默认 ASR 解码器没有逐条筛选 n-best，实际版本支持性由 Kaggle 样本首测。[Thinker 生成实现](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py) [推理封装](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py)
- Transformers 4.57.6。核对 beam 分数、扩批、生成序列与停止条件。长度惩罚下的 beam 分数仅在同一音频及提示内部用于排序和启发式风险加权。[GenerationMixin 源码](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/utils.py)
- 近期 MBR 复核。用候选集和编辑距离解释首选、候选分布及 Oracle 的区别，中文 Qwen 结果须独立测量。[Re-evaluating Minimum Bayes Risk Decoding for Automated Speech Recognition Tasks](https://arxiv.org/html/2510.19471v2)
- WhisperX。语音活动稳定切分、时间对齐和分窗批处理为本研究记录边界消融提供依据。本文算法从共享音频窗口输出提取字符锚点，未训练模型。[Bain 等，WhisperX](https://www.isca-archive.org/interspeech_2023/bain23_interspeech.html)
- Partial Hypothesis Selection。相邻音频视角的文字一致性可以作为稳定性判断，本文在离线片段上要求双边锚点或独立第三视角。[Liu 等，Low-Latency Sequence-to-Sequence Speech Recognition and Translation by Partial Hypothesis Selection](https://www.isca-archive.org/interspeech_2020/liu20s_interspeech.html)
- MagicData 分轨普通话自然对话，独立验证来源。每说话人独立声道、时间标注和显式重叠或无法转写标记。[固定数据版本](https://huggingface.co/datasets/MagicDataTech/multi-stream-spontaneous-conversation-training-datasets_chinese/tree/156a68949f65c084ea04710825d21dbdb4ae6519)
- Kaggle Notebook 技术规格及脚本执行。GPU 账户余额与刷新时间通过已登录 CLI 另行查询。[Kaggle Notebooks 官方文档](https://www.kaggle.com/docs/notebooks)
- Whisper-CD 提供无训练多声学负例解码参考。原论文逐 token 在线调整 Whisper 的解码分布，本研究的 Qwen 实现限定既有假设的局部 edit 验证，并显式测量拒绝与接受。[Ahn 等，Whisper-CD](https://www.isca-archive.org/interspeech_2026/ahn26b_interspeech.html)
- Kaggle CLI Benchmarks 与 Model Proxy SDK。核对账户额度和文本请求的身份验证、API 端点及已注册模型清单。[CLI Benchmarks 参考](https://github.com/Kaggle/kaggle-cli/blob/main/docs/benchmarks.md) [Model Proxy 官方 SDK](https://github.com/Kaggle/kaggle-benchmarks/blob/ci/src/kaggle_benchmarks/kaggle/model_proxy.py)
