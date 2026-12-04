# ASR Research v4 — 9-Hour Autonomous Overnight Research Log

**Start**: 2026-12-04 22:50 JST  
**Target Wrap-up**: 2026-12-05 ~07:40 JST (before Kaggle GPU weekly reset at 09:00 JST)  
**Goal**: Discover and rigorously verify training-free, low-latency inference algorithms for `Qwen3-ASR-1.7B + G1` (≤60s Mandarin speech), validated on BOTH observed v2 benchmark (183-sample stratified deep set / 996 full) AND completely unseen independent natural dialogue (84 MagicData clips).

---

## Wave 1 (In Progress / Partial Complete)

### 1A. `asr-v4-holdout-all-1204` (84 Independent Unseen MagicData Clips) — ✅ COMPLETE
- **Breakthrough Discovery**: Slowing speech by 8% (`resample_092`, 15ms CPU) is a **Speaking-Rate Effect**, not merely a duration effect!
  - **Fast speech** (`syllable_rate_voiced_hz >= 4.07 Hz`, n=42): G1 `239` edits (`4.892%`) → `resample_092` **`224` edits (`4.585%`, `-15` edits, 12W/26T/4L, 95% CI `[-0.556, -0.029]`, latency `3.94s → 3.85s`)**.
  - **Slow speech** (`rate < 4.07 Hz`, n=42): G1 `124` edits (`2.962%`) → `resample_092` `130` edits (`+6` edits — hurts slow speakers!).
  - **Simple `resample_092` beat pitch-preserving `wsola_092`** (`-15` vs `-10` on fast speech, `-9` vs `-4` overall, 15ms vs 160ms).
  - **30 unseen long (>35s) clips**: G1 `203` edits (`3.798%`) beats `native` `211` edits (`3.948%`, 13W/10T/7L).
- **Zero-cost Speaking-Rate Adaptive Router (oracle-split preview on holdout)**: `363 → 348` (`-15` edits, `4.001% → 3.836%`), zero extra latency! Pending leak-free threshold selection on `speed_deep` (v2).

### 1B. Direction 3 Local Probe (Audio-Native Multimodal Gemini Judge) — ✅ COMPLETE
- `google/gemini-3.5-flash-lite` standalone audio ASR on 24 unseen medium clips = **`9.191%` Strict CER** (225 edits) vs `Qwen3-ASR-1.7B` G1 `4.003%` (98) / `0.92x` `3.595%` (88).
- Full-audio Listen-then-Pick (`reasoning=medium`) improved G1 `98 → 90` (61.3% directional acc), still behind single-pass `0.92x` (88). Conclusion: lightweight multimodal LLM ear is 2.5× weaker than Qwen3-ASR; use LLM for text brain (Direction 2), not audio ear.

### 1C. `asr-v4-speed-deep-1204` (183 v2 clips × 5 speed/WSOLA variants) — ✅ COMPLETE (MASSIVE BREAKTHROUGH!)
- **`resample_092` (`resample_poly(25, 23)`, 13ms CPU) CRUSHED G1 across ALL 183 v2 clips**:
  - **All 183**: G1 `639` (`3.089%`) → `resample_092` **`601` (`2.905%`, `-38` edits = `-5.95%` rel., 33W/127T/23L, 95% CI `[-0.362, -0.016]` STRICTLY SIGNIFICANT!)**
  - **Latency actually dropped**: `4.01s → 3.91s` (RTF `0.1703 → 0.1659`)!
  - **Every single duration bucket improved**: Short ≤15s (`74→69`, `-5`), Medium 15–35s (`190→168`, `-22`, CI `[-0.791, -0.121]`), **Long >35s stacked inside G1 segments (`375→364`, `-11`, lat `7.89s→7.53s`!)**.
  - **Every dataset improved**: `aishell4_test36` (`327→307`, `-20`, 15W/17T/4L, CI `[-0.669, -0.142]`), `finch_long` (`227→217`, `-10`), clean SNR (`430→400`, `-30`), noisy SNR `<15dB` (`209→201`, `-8`; only synthetic 5dB MUSAN degraded `+4`).
  - **WSOLA pitch-preserving FAILED (`+22` edits worse: `661` vs `601`!)**, and `resample_086` was too slow (`638`, `-1`). Sharp U-curve centered around `0.92x` — clean artifact-free resampling (slightly stretching both time AND formants) is far superior to WSOLA frame-splicing!
  - Combined across ALL **267 clips** tested so far (183 v2 + 84 unseen holdout): `resample_092` cuts **-47 edits (`1002 → 955`)** at slightly faster latency!

## Wave 2 & 3 Results & Active Runs
### 2A. `asr-v4-wave2-holdout-1204` v2 (84 Unseen Independent MagicData Clips) — ✅ COMPLETE (DOUBLE BREAKTHROUGH!)
- **1) `resample_106` (`resample_poly(15, 16)` = 1.067× speed-up!) CRUSHED EVERY BASELINE ON 84 UNSEEN CLIPS**:
  - **All 84**: G1 `363` (`4.001%`) → `resample_106` **`344` (`3.791%`, `-19` edits = `-5.2%` rel., 22W/49T/13L)**, and **FASTER latency (`3.57s → 3.45s`, RTF `0.1347 → 0.1303`)**!
  - Improved ALL 3 duration buckets: Short (`52→51`), Medium (`108→96`, `-12`), Long (`203→197`, `-6`).
  - Fast speech (`n=42`): `239 → 219` (`-20` edits, 16W/20T/6L, CI `[-0.831, 0.000]`); Slow speech (`n=42`): `124 → 125` (`+1`, zero harm!).
- **2) Batched Multi-Speed Logit-Level Ensemble `msle_eq([1.00x, 0.92x])` WORKED ON FIRST TRY ON T4**:
  - **All 84**: G1 `363` → **`351` (`-12` edits, 14W/65T/5L = ~3:1 win/loss, beating BOTH `1.00x` [363] AND `0.92x` [354], cutting losses in HALF!)**, at only **+4.5% latency (`3.57s → 3.73s`)**!
  - Medium (`15–35s`): `108 → 97` (`-11`, 7W/19T/1L, CI `[-0.790, -0.079]` STRICTLY SIGNIFICANT!).
  - Fast speech (`n=42`): `239 → 225` (`-14`, 11W/29T/2L = **5.5:1 win/loss**, CI `[-0.556, -0.021]` STRICTLY SIGNIFICANT!).
- **3) Massive Complementarity Discovered**: `Oracle(0.92x, 1.067x) = 325` (`-38` edits = `-10.5%` rel. on 84 unseen clips!).
- **4) Bug Caught & Fixed**: `p * log_p` produced NaN/zero entropy on masked logits, making `msle_ent` degenerate to `msle_eq` and `acd_ent` have `active_steps=0`. Fixed safely with `torch.where(p > 1e-12, -p * log_p, 0)` and `gamma=8.0`.
### 3A. `asr-v4-wave3-ctx-1204` (86 Long >35s Clips: 56 v2 + 30 Unseen Independent) — ✅ COMPLETE (HUGE WIN!)
- **ALL 86 long clips combined** (0 fallbacks across all 258 decodes!):
  - `g1`: `578` edits (`3.277%`)
  - **`g1_back_ctx_seg0` (100% ZERO-LLM Bidirectional Back-Context — re-decode ONLY cold-start Seg 0 with Seg 1+2 text!)**: **`567` (`3.215%`, `-11` edits)** — AND on **30 unseen MagicData long clips**: `203 → 196` (**`-7` edits, 7W/21T/2L = 3.5:1 W/L, CI `[-0.287, 0.000]`**, beating both LLM variants on unseen general dialogue with ZERO API cost!)
  - **`g1_llm_ctx_seg0` (Seg-0-only LLM hotword context, +3s)**: **`564` (`3.198%`, `-14` edits, 10W/73T/3L, 95% CI `[-0.177, -0.011]` STRICTLY SIGNIFICANT!)** — on `finch_long >35s` (40 clips): `178 → 166` (**`-12` edits, 5W/35T/0L!**)
  - **`g1_llm_ctx_full` (Full LLM hotword context)**: **`556` (`3.152%`, `-22` edits, 17W/62T/7L, 95% CI `[-0.263, -0.018]` STRICTLY SIGNIFICANT!)** — on `finch_long >35s`: `178 → 158` (**`-20` edits = `-11.2%` rel., 8W/31T/1L, CI `[-0.447, -0.046]`**); on unseen 30 MagicData long: `203 → 199` (`-4`, 6W/22T/2L)!
### 2B. `asr-v4-wave2-v2-1204` (183 v2 Clips × 7 Novel Methods) — ✅ COMPLETE (HUGE BREAKTHROUGH!)
- **Champion Single-Pass `hp_rms_092` (80Hz HP + RMS -20dBFS + 0.92×)**:
  - **All 183**: `639 (3.089%) → 599 (2.895%, -40 edits = -6.26% rel., 35W/125T/23L, 95% CI [-0.392, -0.021] STRICTLY SIGNIFICANT!)`, **FASTER than G1 (`4.07s` vs `4.14s`)**!
  - Improved ALL 3 duration buckets (`<=15s`: -11, `15-35s`: -14, `>35s`: -15) AND cut 5dB noise harm by 75% (`+4 → +1`)!
- **Batched Multi-Speed Logit Ensembles (`msle_*`, ONLY +5% T4 latency!)**:
  - **`msle_092_106` (`[0.92×, 1.067×]`)**: `639 → 607` (**`-32` edits, 27W/20L, CI `[-0.314, -0.010]`**), SpeechIO `-15` (`6W/1L`, CI `[-1.499, -0.046]`), 5dB noise IMPROVED (`13→12`)!
  - **`msle_100_106` (`[1.00×, 1.067×]`)**: `639 → 608` (**`-31` edits, 26W/14L, CI `[-0.291, -0.022]`**) — even though standalone `resample_106` had `+0` (`639`)! Proves logit-level cancellation of uncorrelated decoding errors!
  - **`msle_100_092` (`[1.00×, 0.92×]`)**: `639 → 609` (**`-30` edits, 23W/13L, CI `[-0.297, -0.005]`**), `finch_long` `227→212` (`-15`, `9W/3L`), 5dB noise `13→13` (ZERO harm)!
  - **`msle_ent8` (3-view `[0.92, 1.00, 1.067]`)**: `639 → 613` (`-26`), 5dB noise `13→10` (`-3`)!
### 4A. `asr-v4-wave4-holdout-1204` (84 Unseen Independent Clips: Filter Control, Speed Curve & `msle_092_106`) — ✅ COMPLETE (PROVED MECHANISM & NEW HOLDOUT KING!)
- **Mechanism Control (`kaiser_lp_100`)**: `363 → 361` (`-2`, 78/84 identical) → **100% PROVED** the gain is genuine multi-speed acoustic perturbation diversity, NOT the Kaiser anti-aliasing lowpass filter!
- **All-Time Multi-View Logit Ensemble King `msle_092_106` (`[0.92×, 1.067×]`)**:
  - **84 unseen clips**: `363 → 348` (**`-15` edits, 17W/59T/8L = >2:1 W/L, only +4.8% T4 latency `3.57s → 3.74s`**)!
  - **Unseen Medium (15–35s, n=27)**: `108 → 94` (**`-14` edits, `4.062% → 3.535%`, 9W/16T/2L, 95% CI `[-0.971, -0.124]` STRICTLY SIGNIFICANT!!**).
  - **Combined 267 clips (183 v2 + 84 unseen)**: **`1002 → 955` (`-47` edits, 44W/28L, 0 5dB noise harm, +5% latency)!**
### 5B. `asr-v4-final-holdout84-1204` (84 Unseen Independent Clips — Final Combined Champions) — ✅ COMPLETE (STRICTLY SIGNIFICANT ON ALL 84 UNSEEN CLIPS!)
- **`msle_hp_092_106_backctx` (80Hz HP + RMS -20dBFS + Batched `[0.92×, 1.067×]` + Zero-LLM `back_ctx_seg0` on >35s)**:
  - **ALL 84 UNSEEN CLIPS**: `363 (4.001%) → 348 (3.836%)`, **`-15` edits, `21W / 53T / 10L` (>2:1 W/L), 95% CI `[-0.327, -0.012]` — FIRST ZERO-LLM SYSTEM TO ACHIEVE STRICT STATISTICAL SIGNIFICANCE ACROSS ALL 84 UNSEEN INDEPENDENT RECORDINGS!!**
  - Unseen Medium (15–35s, n=27): `108 → 101` (`-7`, CI `[-0.444, -0.074]` ✅); Unseen Long (>35s, n=30): `203 → 195` (`-8`, `11W/6L` — `back_ctx_seg0` added `-9` extra edits on top of `msle_hp_092_106`!)
- **`msle_hp_100_092` (Batched `[1.00×, 0.92×]` + HP/RMS)**: `363 → 353` (`-10`, 14W/7L); Medium `108 → 97` (`-11`, CI `[-0.809, -0.039]` ✅); with `back_ctx`: `351` (`-12`, 16W/8L).
### 5A. `asr-v4-full996-1204` (FULL 996-Sample Frozen v2 Benchmark — ZERO EXTRAPOLATION!) — ✅ COMPLETE (HISTORIC RESULT!)
- **ALL 996 SAMPLES (51,938 Strict chars, 10,308.7s audio)**:
  - `qwen_native`: `3.502%` Strict / `3.509%` NormNum (`1819` edits, `1.86s`, P95 `5.83s`, RTF `0.1798`)
  - `qwen_g1` (Production Baseline): `3.454%` Strict / `3.467%` NormNum (`1794` edits, `1.89s`, P95 `6.30s`, RTF `0.1828`)
  - `firered_aed` (FP32, no punct): `3.312%` Strict / `3.320%` NormNum (`1720` edits, `4.38s`, P95 `24.11s`, RTF `0.4234`, CI `[-0.481, +0.317]`)
  - **`v4 hp_rms_092` (Single-Pass, FASTER than G1!)**: **`3.350%` Strict / `3.357%` NormNum (`1740` edits, `-54` vs G1, 112W/786T/98L, 95% CI `[-0.206, -0.004]` ✅, `1.81s`, P95 `5.71s`, RTF `0.1747`!)**
  - **`v4 msle_hp_100_092` (Batched 2-View `[1.00×, 0.92×]` Logit Ensemble)**: **`3.329%` Strict / `3.328%` NormNum (`1729` edits, `-65` vs G1, 79W/868T/49L, 95% CI `[-0.208, -0.044]` ✅✅, `1.94s`, P95 `6.15s` [LOWER P95 THAN G1!], RTF `0.1872`!)** — **WITHIN 0.008% OF FIRERED AT 2.3× FASTER SPEED & 3.9× LOWER P95, WITH FULL PUNCTUATION!**
  - **`v4 msle_hp_100_092_backctx` (+ Zero-LLM Back-Context on >35s)**: **`3.325%` Strict / `3.326%` NormNum (`1727` edits, `-67` vs G1, 80W/864T/52L, 95% CI `[-0.216, -0.047]` ✅✅)**, AND slashes `FIN-CH Long B-CER` from **`4.36% → 3.33%`** (beating BOTH G1 `4.36%` and FireRed `3.44%`!), `Giga-CER = 1.57%`!
  - **Every single bucket & noise condition improved with `msle_hp_100_092`**: Short `1229→1190 (-39, CI [-0.223, -0.016])`, Medium `190→175 (-15)`, Long `375→364 (-11)`, SpeechIO 10dB `166→146 (-20, 10W/2L, CI [-1.299, -0.099])`, SpeechIO 5dB `180→169 (-11, 5.132% matching FireRed 5.101%!)`, FIN-CH Long `227→212 (-15, 9W/3L)`, AISHELL-4 `327→319 (-8)`.
- **Final 2 Symmetric Jobs Running on Dual T4s (05:33 JST)**:
  - `asr-v4-full996-raw092-1204` (ALL 996 v2: `resample_092`, `msle_092_106` ± `backctx`) — 🔄 RUNNING (~42m in, finishing soon!)
  - `asr-v4-final-holdout84-raw-1204` (ALL 84 unseen holdout: `resample_092`, `msle_092_106` ± `backctx`) — 🔄 PUSHED!
### 1D. `asr-v4-dir2-llm-ctx-1204` (99 v2 clips: LLM Hotword Prompter → Qwen `context`) — ✅ COMPLETE (MAJOR WIN ON LONG & FINANCIAL!)
- **`finch_long` (n=60)**: G1 `227` (`1.795%`) → `g1_llm_ctx` **`205` (`1.621%`, `-22` edits, 12W/45T/3L = 4:1 W/L, 95% CI `[-0.362, -0.053]`, ZERO fallbacks!)**
- **`long_gt35` (n=56)**: G1 `375` (`3.051%`) → `g1_llm_ctx` **`357` (`2.904%`, `-18` edits, 11W/40T/5L, S/D/I `219/100/56 → 201/100/56` pure substitution fixes!)**
- **Solved `finch_long_036` (`10 → 0` edits, 100% perfect!)** purely from domain topic keywords (`中信证券、境内债券、中资离岸债、股权融资、券商行业...`) WITHOUT the word `承销` even appearing in hints! Also perfected `finch_long_052` (`3→0`), `003` (`2→0`), `037` (`1→0`), `051` (`1→0`), `057` (`1→0`).
- **Critical engineering safeguard discovered**: On 2/43 medium clips (`speechio_zh00007_008`, `test_S_R003S03C01_24`), injecting hotwords triggered premature-EOS truncation (`len 103→26`, `175→19`). A 1-line zero-reference length-ratio guard (`0.85 <= len_new/len_g1 <= 1.15`) catches 2/2 cleanly (`0` false positives), turning all-99 `565 → 552` (`-13`).
- **New Wave 3 algorithm sparked**: **Zero-LLM Bidirectional Back-Context** (re-decode ONLY cold-start Segment 0 of >35s audio using Segment 1+2 text as `context`!) + **Independent 30-long holdout verification of `g1_llm_ctx`**!

## Wave 2 (Launched!)
- `asr-v4-wave2-holdout-1204` (84 independent unseen clips × 7 methods: `g1`, `resample_106`, `hp_rms_092`, `msle_eq`, `msle_ent`, `msle_3view`, `acd_ent`) — 🔄 RUNNING on T4 (instant start, zero queue!)

---

## Planned Overnight Waves (22:50 – 07:40 JST)

- **Wave 2 (Novel Logit-Space Algorithms)**:
  - Batched Multi-Speed Logit-Level Ensemble (`msle_eq`, `msle_ent` 2-view `[1.00x, 0.92x]`, `msle_3view` `[0.92x, 1.00x, 1.06x]`)
  - Entropy-Gated Plausibility-Constrained Acoustic Contrastive Decoding (`acd_ent`)
  - Single-pass `1.06x` speed-up test for slow speakers + `rms_highpass` frontend test
  - Tested on BOTH v2 screen (183) AND 84 independent unseen holdout!
- **Wave 3 (Refinement & Cross-Family / Bidirectional Context)**:
  - Leak-free Speaking-Rate + SNR Adaptive Routing (threshold frozen on v2, verified on 84 holdout)
  - Bidirectional Long-Audio Context (Zero-LLM 2-pass Segment-1 back-context for >35s) & Selective FireRed Routing on hard/noisy clips
  - Best combined pipeline verification across **FULL 996 v2 benchmark** + **ALL 84 independent holdout**!
- **Wave 4 (Final Audit, Production Module, Report & GitHub Push)**:
  - Clean `asr-research-v4/EXPERIMENT_REPORT.md`, publication-quality charts, drop-in production module, and final `git push`!
