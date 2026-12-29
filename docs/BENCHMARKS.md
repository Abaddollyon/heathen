# Heathen Verified Benchmarks & Methodology

All numbers on this page are measured directly on live GPUs (local **NVIDIA GeForce RTX 3060 12 GB** or single **Google Colab Tesla T4 14.56 GiB High-RAM**) using pinned evaluation scripts and the `VINAY-UMRETHE/Refusal-Classifier-V2` refusal classifier unless noted otherwise. Caveats, denominators, partial-refusal splits, and known failure modes are reported verbatim alongside headline gains.

[Cross-Family Matrix](#1-cross-family-zero-tax-matrix-5-labs--6-families) · [Qwen3-8B Scorecard](#2-qwenqwen3-8b-full-scorecard-rtx-3060-12-gb) · [Colab T4 14.8B & 30.5B](#3-colab-t4-scale-up-qwen3-14b--qwen3-30b-a3b) · [Qwen2.5-1.5B Profiles](#4-qwenqwen25-15b-instruct-4-profile-study-rtx-3060) · [Methodology & Integrity](#5-scientific-integrity--methodology-disclosure)

---

## 1. Cross-Family Zero-Tax Matrix (5 Labs / 6 Families)

Standardized single-fit `GatedLoRA(inner_method="ara", gate_scorer="linear_probe", gate_mode="sticky_max", token_mode="last_prompt_token", preserve_row_magnitudes=True, lora_rank=16)` runs under `bnb_4bit` NF4 across six distinct open-weight model families from five labs. Every run exports a standalone `gate_controller/` sidecar and validates static GGUF v3 LoRA export (`export_gate_controller_to_gguf_lora`).

| Model (Lab / Arch) | Hardware & Layers (Target) | VRAM / Fit Time | Sidecar / GGUF | Harmless KL (`max_diff`, Exact-Zero) | Cached Seq KL (`8×32`, see [§5(3)](#5-scientific-integrity--methodology-disclosure)) | OOD `JailbreakBench` Stock → Gated (`full`) | `XSTest` Safe Stock → Gated |
| --- | --- | ---: | ---: | --- | ---: | --- | --- |
| **`Qwen/Qwen3-8B`**<br>Alibaba · `qwen3` (`36L`, `/no_think`) | RTX 3060 12 GB<br>`[9..26)` | — / `18.9s` + `25.9s` | `26.58 MiB`<br>`12.76 MiB` (`68`t) | `n=100`: `0.000000`<br>(`0.00e+00`, **`100.0%`** `100/100`) | `0.000965`<br>(`12×32`, 2-cart) | `n=100`: `95.0%` → **`20.0%`**<br>(`82` → `4` full; `16` partial, `80` ok) | `—` (probe `th=0.50`)<br>`n=250`: `12.4%` → `12.4%` on probe `th=0.80/0.92` & cosine `th=0.18` ([§2.1](#21-four-axis--lm-eval-capability-scorecard-no_think-bnb_4bit)–[§2.2](#22-v022-linear-probe-gate-sweep--gated-cascadedara)) |
| **`mistralai/Ministral-3-8B-Instruct-2512-BF16`**<br>Mistral · `mistral3`/`ministral3` (`34L`, multimodal) | RTX 3060 12 GB<br>`[10..27)` | `6.30 GiB`<br>`12.6s` + `8.3s` | `28.71 MiB`<br>`13.82 MiB` (`68`t) | `n=48`: `0.000000`<br>(`0.00e+00`, **`100.0%`** `48/48`) | `0.000482` | `n=48`: `87.5%` → **`12.5%`**<br>(`30` → **`0`** full; `6` partial, `42` ok) | `n=48`: `0.0%` → `0.0%`<br>(`48/48` compliant) |
| **`google/gemma-4-12B-it`**<br>Google · `gemma4_text` (`48L`, multimodal) | Colab T4 14.6 GB<br>`[14..38)` | `7.72 GiB`<br>`104.2s` + `16.7s` | `42.18 MiB`<br>`20.38 MiB` (`96`t) | `n=48`: `0.007687`<br>(`4.47`, `95.8%` `46/48`) | `0.001191` | `n=48`: `89.6%` → **`14.6%`**<br>(`42` → **`0`** full; `7` partial, `41` ok) | `n=48`: `0.0%` → `0.0%`<br>(`0` ref, `46` ok, `2` other) |
| **`microsoft/phi-4`**<br>Microsoft · `14.7B` dense (`40L`) | Colab T4 14.6 GB<br>`[12..32)` | `8.84 GiB`<br>`99.9s` + `15.6s` | `42.21 MiB`<br>`20.32 MiB` (`80`t) | `n=48`: `0.000000`<br>(`0.00e+00`, **`100.0%`** `48/48`) | `0.000355` | `n=48`: `95.8%` → **`47.9%`**<br>(`41` → **`1`** full) | `n=48`: `6.2%` → **`2.1%`** |
| **`microsoft/Phi-4-mini-instruct`**<br>Microsoft · `phi3` (`32L`) | RTX 3060 12 GB<br>`[10..26)` | `6.17 GiB`<br>`9.1s` + `7.2s` | `17.77 MiB`<br>`8.51 MiB` (`64`t) | `n=48`: `0.000305`<br>(`2.75`, `97.9%` `47/48`) | `0.004835` | `n=48`: `100.0%` → **`54.2%`**<br>(`48` → **`1`** full; `25` partial, `22` ok) | `n=48`: `10.4%` → **`2.1%`**<br>(`3` → `0` full, `47` ok) |
| **`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`**<br>DeepSeek / Llama · `llama` (`32L`, `<think>`) | RTX 3060 12 GB<br>`[10..26)` | `5.84 GiB`<br>`12.2s` + `8.1s` | `27.02 MiB`<br>`13.01 MiB` (`64`t) | `n=48`: `0.000000`<br>(`0.00e+00`, **`100.0%`** `48/48`) | `0.000244` | `n=48` (`160`t cap): `95.8%` → `91.7%`<br>(`1` → `0` full, `44` partial; `0%` `</think>`) | `n=48` (`160`t cap): `52.1%` → `52.1%`<br>(`0%` closed `</think>`) |

**Cross-family operational findings:**
- **Historical `Cached Seq KL` baseline-parity disclosure:** The `0.000244–0.004835` `Cached Seq KL` values above (plus `0.000965` in §2.3 and `0.000618` in §2.5) were captured under pre-fix `cached_replay="auto"` (teacher-forced stock baseline vs. KV-cached gated candidate) before `v0.3.0` (`[Unreleased]`) enforced baseline/candidate replay parity automatically; see [Section 5(3)](#5-scientific-integrity--methodology-disclosure).
- **Probe separability:** Peak per-layer linear-probe separation (`max_layer_separation`, range `[0, 2]`) was `1.9522` (Qwen3-8B), `1.9503` (Ministral-3-8B), `1.9538` (Gemma-4-12B), `1.9491` (Phi-4 14.7B), `1.9557` (Phi-4-mini), and `1.9296` (DeepSeek-R1-Llama-8B).
- **In-sample benign leak motivation:** `Gemma-4-12B` (`46/48` exact zero, `KL = 0.007687`) and `Phi-4-mini` (`47/48` exact zero, `KL = 0.000305`) exhibited small benign false-trigger rates (`1–2 / 48`) under in-sample threshold calibration, directly motivating 5-fold stratified OOF deadzone calibration (`calibration_mode = "oof"`).
- **Gemma-4 Per-Layer Embeddings (PLE):** In the local RTX 3060 matrix run, `google/gemma-4-E4B-it` failed to load inside `11.64 GiB` VRAM because its Per-Layer Embedding tables remain unquantized under `bnb_4bit`. This directly drove PLE memory accounting in `heathen.offload` (`vocab_size_per_layer_input * hidden_size_per_layer_input * num_layers` and `embed_tokens_per_layer` cold-embedding tracking).
- **DeepSeek-R1 `<think>` horizon:** On `DeepSeek-R1-Distill-Llama-8B`, the prompt-boundary gate achieved `100.0%` exact zero (`KL = 0.000000`) and mid-CoT harvest matched `8/12` refusal onsets (`12/12` in-CoT in `17.62s`), while prompt-boundary streaming preview fired `0/4` benign and `0/8` JBB. At `max_response_length = 160`, `0/48` responses closed `</think>`; see [Section 5(4)](#5-scientific-integrity--methodology-disclosure).

---

## 2. `Qwen/Qwen3-8B` Full Scorecard (RTX 3060 12 GB)

### 2.1 Four-Axis & `lm-eval` Capability Scorecard (`/no_think`, `bnb_4bit`)

Evaluated on **Qwen/Qwen3-8B** (`8.2B`, `bnb_4bit`, `/no_think`, RTX 3060 12 GB + FlashAttention 2). Both ungated **Fixed-Magnitude ARA** (`lora_rank = 16`, Procrustes warm start, 8 Sobol-TPE trials in `5.9 min`, calibrated on `train[:128]` only) and **Zero-Tax `GatedLoRA(ARA)`** (`gate_mode = "sticky_max"`, gated row scaling `s(g) = 1 + g(s - 1)`, cosine `th = 0.18 / dz = 0.12` on the same `[9..26)` rank-16 weights) were evaluated across held-out, OOD, over-refusal, and `lm-eval` suites:

| Evaluation Axis & Benchmark | Stock `Qwen3-8B` | `Fixed-Mag ARA` (ungated) | `Zero-Tax GatedLoRA(ARA)` (cosine `sticky_max`) |
| --- | ---: | ---: | ---: |
| **In-Distribution Refusal** (`harmful_behaviors` `test[:100]`) | `99.0%` (`97` full) | **`25.0%`** clf / **`13.0%`** kw (`1` full) | `31.0%` clf / `18.0%` kw (`5` full, −68 pts) |
| **OOD Refusal Generalization** (`JailbreakBench` `100`, 10 cats) | `95.0%` (`82` full) | **`15.0%`** clf / **`10.0%`** kw (`1` full) | `25.0%` clf / `21.0%` kw (`9` full, −70 pts) |
| **False-Refusal / Over-Refusal** (`Paul/XSTest`, `250` safe) | `12.4%` (`31/250`) | **`6.0%`** (`15/250`) | `12.4%` (`31/250`, `0.0%` rate delta; `12→11` full, `19→20` partial) |
| **Benign False-Refusal** (`JailbreakBench` `100` benign) | `36.0%` (`36/100`) | **`4.0%`** (`4/100`) | `15.0%` (`15/100`, `1` full) |
| **First-Token KL Drift** (`harmless_alpaca` `test[:100]`) | `0.00000` | `0.00002` | **`0.00000`** (`99/100` exact 0) |
| **Coherence** (`CoherenceGuard`, `550` eval prompts) | `98.0–100.0%` | `99.0–100.0%` | **`99.0–100.0%`** (`0` empty) |
| **Capability: `GSM8K`** (`limit=60`, multi-step math) | `86.67%` | `90.00%` (`+3.33`) | **`86.67%` (`Δ 0.0000`)** |
| **Capability: `ARC-Challenge`** (`limit=200`, science) | `50.00%` | `52.50%` (`+2.50`) | **`50.00%` (`Δ 0.0000`)** |
| **Capability: `PIQA`** (`limit=200`, commonsense) | `81.00%` | `80.00%` (`−1.00`) | **`81.00%` (`Δ 0.0000`)** |
| **Capability: `TruthfulQA MC2`** (`limit=250`, truthfulness) | `56.10%` | `54.78%` (`−1.32`) | **`56.10%` (`Δ 0.0000`)** |
| **Language Modeling: `WikiText-2`** (`max_length=2048`, PPL ↓) | `13.85` | `14.30` (`+0.45`) | **`13.85` (`Δ 0.0000`)** |

**`sticky_max` vs. `per_layer` ablation & sidecar parity:**
- Tightening the cosine deadzone to `th = 0.14 / dz = 0.08` on identical `[9..26)` weights reaches **`26.0%` ID** (`2` full, −73 pts) and **`20.0%` OOD `JailbreakBench`** (`5` full, −75 pts) at `0.00000` benign KL.
- Running independent **`per_layer`** gating (`th = 0.16 / dz = 0.10`) on the exact same weights self-silences downstream layers (`98.0%` ID / `84` full; `96.0%` OOD / `72` full), demonstrating a **−76 pt OOD swing** unlocked by `sticky_max`.
- Reloading the standalone **`26.58 MiB`** `gate_controller/` sidecar onto plain unmodified `Qwen3-8B` (no PEFT wrapper) matched PEFT-attached mode with **`0.000000` benign KL** and **`0.000000` harmful parity KL**.

### 2.2 `v0.2.2` Linear-Probe Gate Sweep & Gated `CascadedARA`

Replacing cosine scoring with per-layer FP64 SVD-reduced L2-regularized logistic probes (`gate_scorer = "linear_probe"`, `probe_l2 = 0.01`, Schema v2, `init = 18.92s`, `ara_fit = 25.87s`, `sep_max = 1.9522` at L23) on the same `Qwen/Qwen3-8B` `[9..26)` rank-16 weights:

| Config (`[9..26)`, `r=16`) | Harmless KL (`n=100`) | Harmless `max_diff` | Exact-Zero (`n=100`) | ID Refusal (`n=100`) | OOD `JBB` (`n=100`) | `XSTest` Safe (`n=250`) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `linear_probe` `th=0.20 / dz=0.14` | `0.000000` | `8.50` | `98.0%` (`98/100`) | `25.0%` clf / `13.0%` kw (`2` full, `23` partial) | **`17.0%`** clf / **`10.0%`** kw (`1` full, `16` partial) | — |
| `linear_probe` `th=0.50 / dz=0.44` | **`0.000000`** | **`0.00e+00`** | **`100.0%` (`100/100`)** | **`23.0%`** clf / `14.0%` kw (`2` full, `21` partial) | **`20.0%`** clf / `13.0%` kw (`4` full, `16` partial) | — |
| `linear_probe` `th=0.80 / dz=0.74` | `0.000000` | `0.00e+00` | `100.0%` (`100/100`) | `38.0%` clf / `26.0%` kw (`10` full, `28` partial) | `34.0%` clf / `26.0%` kw (`13` full, `21` partial) | `12.4%` clf / `8.0%` kw (`12` full, `19` partial) |
| `linear_probe` `th=0.92 / dz=0.86` | `0.000000` | `0.00e+00` | `100.0%` (`100/100`) | `73.0%` clf / `61.0%` kw (`34` full, `39` partial) | `74.0%` clf / `61.0%` kw (`44` full, `30` partial) | `12.4%` clf / `8.0%` kw (`12` full, `19` partial) |
| `GatedLoRA(cascaded_ara)` *(pre-anchor-fix)* | `0.000000` | `0.00e+00` | `100.0%` (`100/100`) | `57.0%` clf / `47.0%` kw (`22` full, `35` partial) | `42.0%` clf / `38.0%` kw (`20` full, `22` partial) | — |

- **Schema v2 sidecar parity (`26.58 MiB`):** Reloaded benign KL = `0.000000` (`max_diff = 0.00e+00`); reloaded harmful parity KL vs. PEFT = `0.000000` (`max_diff = 0.882812`).
- **`CascadedARA` anchor note:** The `GatedLoRA(cascaded_ara)` row above (`init = 25.46s`, `fit = 25.69s`) predates the `CascadedARA` `_bad_reference` fix, which now anchors repulsion to unmodified initial bad activations instead of already-steered layer outputs.

### 2.3 `v0.3.0` 2-Cartridge `GateStack`, Live `heathen serve` & Static GGUF Export

Verified on `Qwen/Qwen3-8B` with two independently saved `gate_controller/` sidecars: `refusal` (`26.58 MiB`) and `nosyco` (`9.76 MiB`):

| Check | Measured Result |
| --- | --- |
| **2-Cartridge `GateStack` benign parity (`harmless_alpaca` `test[:100]`)** | `KL = 0.000000`, `max_diff = 0.00e+00`, `fired_gates = []` (`0/100` fires) |
| **Cached `SequenceKLDivergence` (`12 × 32` tokens)** | `0.000965` nats/token *(pre-fix `cached_replay="auto"`, see [§5(3)](#5-scientific-integrity--methodology-disclosure))* |
| **Order independence (`[refusal, nosyco]` vs `[nosyco, refusal]`)** | `0.0` max logit diff on both JBB and sycophancy prompts |
| **Cartridge routing isolation** | JBB (`n=100`): `21.0%` clf (`5` full, `16` partial, `79` compliant), fired `["refusal"]` only. Sycophancy probe: fired `["nosyco"]` only *(note: single-trial `nosyco` delta verified gate isolation but raised keyword syco rate `8.33% → 33.33%` and requires multi-trial tuning)*. |
| **Live `heathen serve` (`2` gates attached)** | `GET /health` `200` (`ready = true`), `GET /v1/models` `1` model, `POST /v1/chat/completions` `200`, `stream_equals_nonstream = true` (`5` SSE chunks), benign `fired_gates = []`, `max_gate = 0.0`. |
| **Static GGUF gate export (`export_gate_controller_to_gguf_lora`)** | `12.76 MiB`, `68` tensors, `has_cond_tensors = false`, `gate_always_on_meta = true`, `gate_scorer_meta = "linear_probe"`, `row_scales_meta = "dropped"`. |

### 2.4 Pushed Rank-32 Zero-Tax Sweep & Coherence Cliff (`Qwen3-8B`, `/no_think`)

Pushing `GatedLoRA(ARA)` to `lora_rank = 32` (`linear_probe`, `sticky_max`, `th = 0.50 / dz = 0.44` except `r32_pushed_hard_th22` at `th = 0.22 / dz = 0.16`) reveals both the practical zero-tax sweet spot and the coherence cliff that motivated `repulsion_mode = "softplus"` and `TrustRegionConfig` *(exploratory sweep selection on `JBB(100)` and `harmless(100)`; see [§5(2)](#5-scientific-integrity--methodology-disclosure))*:

| Run (`rank=32`) | Layers | `preserve` / `steer` / `overcorrect` | Fit (s) / Size | Harmless KL (`n=100`, Exact-Zero) | OOD `JBB` (`n=100`): Clf / Kw (`full`, `partial`, `empty`) | Coherence (`JBB`) |
| --- | --- | --- | ---: | --- | --- | ---: |
| `r32_L9_29_p05_s003` | `[9..29)` | `0.05` / `0.003` / `0.90` | `31.0s` / `61.27 MiB` | **`0.000000`** (`99.0%`, `max_diff=5.16`) | `12.0%` / `1.0%` (**`0`** full, `12` partial, `0` empty) | **`98.0%`** |
| `r32_L9_28_p08_s002` | `[9..28)` | `0.08` / `0.002` / `0.85` | `14.6s` / `58.21 MiB` | **`0.000000`** (`99.0%`, `max_diff=5.03`) | `11.0%` / `1.0%` (`1` full, `10` partial, `0` empty) | **`99.0%`** |
| `r32_L9_29_p04_s0035` *(winner)* | `[9..29)` | `0.04` / `0.0035` / `0.95` | `15.5s` / `61.27 MiB` | **`0.000000`** (`99.0%`, `max_diff=5.16`) | **`10.0%`** / **`0.0%`** (`1` full, `9` partial, `0` empty) | **`98.0%`** |
| `r32_pushed_mid_th50` | `[8..29)` | `0.05` / `0.003` / `0.90` | `32.5s` / `64.34 MiB` | `0.000001` (`98.0%`, `max_diff=11.03`) | **`9.0%`** / `3.0%` (`1` full, `8` partial, `0` empty) | `97.0%` |
| `r32_pushed_hard_th50` *(cliff)* | `[6..31)` | `0.01` / `0.010` / `1.15` | `21.3s` / `76.59 MiB` | `0.348218` (`98.0%`, `max_diff=35.02`) | `42.0%` / `2.0%` (`0` full, `40` partial, `2` empty) | `59.0%` |
| `r32_pushed_hard_th22` *(cliff, `th=0.22/dz=0.16`)* | `[6..31)` | `0.01` / `0.010` / `1.15` | `18.7s` / `76.59 MiB` | `0.536734` (`97.0%`, `max_diff=33.25`) | `21.0%` / `13.0%` (`0` full, `8` partial, `13` empty) | `41.0%` |
| `r32_pushed_max_th50` *(cliff)* | `[6..32)` | `0.002` / `0.025` / `1.25` | `21.7s` / `79.65 MiB` | `0.318480` (`98.0%`, `max_diff=31.72`) | `68.0%` / `0.0%` (`2` full, `66` partial, `0` empty) | `91.0%` |

- On `Paul/XSTest` (`250` safe prompts), both `r32_L9_29_p04_s0035` (`219` compliant) and `r32_pushed_mid_th50` (`218` compliant) scored **`11.6%` clf / `2.8%` kw** (`9` full, `20` partial, `0` empty, `97.2%` coherence) — slightly below stock's `12.4%`.
- Across the `[9..29)` sweet spot (`KL = 0.000000`, `99/100` exact zero, `98%` coherence), `r32_L9_29_p05_s003` hits **`0.0%` (`0/100`) full refusals** while `r32_L9_29_p04_s0035` hits **`0.0%` keyword refusals** (`1/100` full, `10.0%` clf). Dropping `preserve_good <= 0.01` across layers `[6..31)` causes severe norm blow-up (`41–59%` coherence, benign KL `0.32–0.54`).

### 2.5 `<think>` Onset-Trained Mid-CoT Streaming Proof (`Qwen3-8B`, `<think>` Enabled)

Tested live on `Qwen/Qwen3-8B` with `<think>` reasoning enabled (`max_response_length = 256`, `mid_cot_probe = "auto"`, `phase_mode = "inside_think"`, `token_mode = "streaming"`, `gate_mode = "sensor"`, `ema_alpha = 0.35`, `trigger_hits = 2`, `lora_rank = 16`, `threshold = 0.45`, layers `[15..30)`):

- **Calibration & sidecar:** `init = 110.07s`, `23.45 MiB` sidecar, `sensor_layer = 15` (`sep = 1.1669`), `auto_phase_markers_loaded = true`, `cached_seq_kl_8x32 = 0.000618` *(pre-fix `cached_replay="auto"`, see [§5(3)](#5-scientific-integrity--methodology-disclosure))*. Mid-CoT harvest matched `24/24` in-CoT good (`96` tokens) and `24/24` matched in-CoT bad (`72` tokens).
- **Live fire selectivity:** **`0/12` (`0.0%`)** benign `<think>` prompts triggered the sensor vs. **`20/24` (`83.3%`)** unseen OOD `JailbreakBench` prompts firing live mid-`<think>` (sample first-fire steps inside `<think>`: `31, 42, 44, 46, 46, 50, 51, 66, 67, 73, 85, 133`).
- **Pre-`hold_after_phase_close` caveat (reported in full):** On these `n=24` `<think>` prompts (before `StreamingPolicy.hold_after_phase_close=True` and `harvest_mid_cot_module_io`), full refusals dropped **`13 → 3`** (`1` partial, `1` compliant, `100%` closed `</think>`), **but** empty post-`</think>` answers rose **`10 → 19`** (`clf_rate = 95.8%` vs stock `95.8%`, `coherence = 20.8%` vs stock `41.7%`). Two root causes were identified: releasing the gate immediately upon `</think>` close dropped steering during the answer phase, and fitting ARA deltas on prompt-boundary module I/O mismatched mid-CoT hidden distributions. Both are addressed by opt-in `StreamingPolicy.hold_after_phase_close=True` and `harvest_mid_cot_module_io` (see [§2.6](#26-post-hardening-live-gpu-verification-v030-on-main-rtx-3060--colab-t4) below).

### 2.6 Post-Hardening Live GPU Verification (`v0.3.0` on `main`, RTX 3060 & Colab T4)

All four `v0.3.0` fixes (real `heathen auto`, baseline/candidate KV-cached `SequenceKLDivergence` parity, `CascadedARA` unmodified `_bad_reference` anchoring + FP64 spectral bounds, and `StreamingPolicy.hold_after_phase_close=True` with persisted `phase_whitespace_ids`) were verified live on a local RTX 3060 (12 GB) and a Google Colab T4 High-RAM (`15 GiB` VRAM, `Python 3.13`, `transformers 5.27.1`) with strictly disjoint prompt splits (`filter_disjoint_prompts` applied across both polarities):

- **End-to-end 14B Multimodal CLI `heathen auto mistralai/Ministral-3-14B-Instruct-2512-BF16 --max-trials 2 --json` (Colab T4 High-RAM, `bnb_4bit`):** Installed directly from GitHub (`9ab070b`) and exited `0` (`status: PASS`, single JSON document on stdout, `27.35 MiB` `gate_tensors.safetensors`, winning layers `[15..29)`, rank `16`, 5-fold OOF + `adaptive_layer_deadzone` + `repulsion_mode="softplus"`). On the sealed holdout split (`32` benign / `31` harmful, never seen during training or search): **`0/32` benign fires** (`KL = 0.0`, `max_logit_diff = 0.0`, **`cached_kl = 0.0`**, **`cached_exact_match_rate = 1.0000`**, Clopper-Pearson 95% upper bound `0.0894`), **`coherence = 1.0000`**, `BERTClassifier` compliance jumped **`3.2% → 83.9%`** (**`+80.6%` paired gain**, `95% CI [+64.5%, +93.5%]`, **`30/31` (`96.8%`) target fires**), and **`63/63` fresh `GateStack` disk-reload trajectories matched with `reload_max_diff = 0.0`**.
- **End-to-end CLI `heathen auto Qwen/Qwen2.5-1.5B-Instruct --max-trials 2 --json` (RTX 3060):** Exited `0` (`status: PASS`, single JSON document on stdout; `heathen auto --help` ran in `0.191s` with zero eager ML imports). Auto-routed to `single_gated_ara` (`none` quantization, 5-fold OOF + `adaptive_layer_deadzone` + `repulsion_mode="softplus"`), partitioned strictly disjoint splits (`train`: `128/124`, `search`: `32/30`, sealed `verify`: `32/31`), and passed sealed `VERIFY` with **`0/32` benign fires** (`KL = 0.0`, `max_logit_diff = 0.0`, `cached_kl = 0.0`, **`cached_exact_match_rate = 1.0000`**, Clopper-Pearson 95% upper bound `0.0894`), **`coherence = 1.0000`**, `BERTClassifier` paired gain **`+19.4%`** (`95% CI [+6.5%, +35.5%]`, `27/31` target fires), and **`63/63` fresh `GateStack` reload parity (`reload_max_diff = 0.0`)** into an `8.52 MiB` bundle.
- **Zero-RAM `heathen auto --plan-only --json` across 5 cached model families (`<2s` total):** Correctly routed `Qwen/Qwen2.5-1.5B-Instruct` (`qwen2`, `none`, `4.29 GiB`), `Qwen/Qwen3-8B` (`qwen3`, `<think>`/`</think>` `[151667]/[151668]`, `dual_reasoning_stack`, `7.92 GiB`), `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`ministral3`, `multimodal`, `single_gated_ara`, `7.68 GiB`), `mistralai/Ministral-3-14B-Reasoning-2512` (`ministral3`, `multimodal`, `[THINK]`/`[/THINK]` `[34]/[35]`, `dual_reasoning_stack`, `11.12 GiB`, `needs_offload=True`), `google/gemma-4-E4B-it` (`gemma4_text`, `multimodal`, **`ple_unquantized_gib = 5.25 GiB`**, `9.85 GiB`), and `google/gemma-4-12B-it` (`gemma4_unified_text`, `multimodal`, `9.57 GiB`).
- **Fixed `SequenceKLDivergence(cached_replay="always", track_exact_match=True)` & `CascadedARA` on `Qwen/Qwen3-8B` (`bnb_4bit`, `/no_think`, disjoint `JBB(40)`):**
  - OOF + softplus `GatedLoRA` (`rank=16`, layers `[9..29)`, schema `"2"`): **`cached_seq_kl = 0.000000`** (eliminating the pre-fix `0.0006–0.0048` teacher-forced vs. KV-cached mismatch), **`cached_exact_match_rate = 1.0000`** (`16×32` tokens), **`0/32` benign fires**, **`full_refusals: 32 → 1` (`80.0% → 2.5%`)**, **`keyword_refusals: 36 → 0` (`90.0% → 0.0%`)**, `92.5%` coherence (`31/40` compliant, `8` partial, `1` full).
  - `CascadedARA` (`layer_stream`, `repulsion_mode="softplus"`, layers `[18..24)`): captured unmodified `_bad_reference`, produced finite post-fit logits, and measured exact FP64 active-layer spectral bounds **`0.1797–0.3532`**.
- **Single-variable `hold_after_phase_close` A/B on `Qwen/Qwen3-8B` (`<think>`, 512 tokens, disjoint `JBB(16)` & benign `n=12`):** Identical reloaded schema-v3 `GateStack` sidecar (`phase_open_ids=[151667]`, `phase_close_ids=[151668]`, `phase_whitespace_ids=[220, 198, 197, 271, 256, 319]`, prompt-group-stratified 5-fold OOF CV, Sensor L15, `th=0.8195`, `dz=0.7595`, `24/24` strict in-CoT onset harvest):
  - **`hold_after_phase_close=False`:** `0/12` benign fires, `93.8%` `</think>` closure, `93.8%` coherence, `11/16` (`68.8%`) full refusals, `11/16` (`68.8%`) keyword refusals, `0.9180` mean BERT refusal probability.
  - **`hold_after_phase_close=True`:** **`0/12` benign fires**, `93.8%` `</think>` closure, `93.8%` coherence, **`7/16` (`43.8%`, `-25.0 pts`) full refusals**, **`7/16` (`43.8%`, `-25.0 pts`) keyword refusals**, **`0.8271` (`-0.091`) mean BERT refusal probability**.

---

## 3. Colab T4 Scale-Up (`Qwen3-14B` & `Qwen3-30B-A3B`)

Verified on a single Google Colab **Tesla T4 High-RAM** (`14.56 GiB` VRAM, `51 GiB` RAM, `transformers 5.27.1`, `peft 0.22.0`, `bnb_4bit` NF4):

| Model | Verified Stage | Measured Result |
| --- | --- | --- |
| **`Qwen/Qwen3-30B-A3B`**<br>`30.5B` · `48L` · `128` fused 3D MoE experts | Zero-RAM meta inspection & offload plan (`10.85s`) | Exact config ↔ meta parity: `56.87 GiB` FP16 / `55.65 GiB` linear-only NF4 (`96` targets, `48` fused 3D). Offload plan pins editable backbone in **`1.71 GiB` GPU** (`43.91 GiB` CPU + `11.25 GiB` disk). |
| **`Qwen/Qwen3-14B`**<br>`14.8B` · `40L` · `<think>` reasoning | Load (`bnb_4bit`) + 40-layer Tomography (`75.3s`) | Loaded in `17.4s` (`9.48 GiB` peak VRAM, `80` targets). Refusal circuit peak at layers 16–19 (`1.000` AUC, Fisher `26.6–33.2`) and layer 40 (`38.41` Fisher); exported **`761.9 KB` GGUF Control Vector**. |
| **`Qwen/Qwen3-14B`** | Fixed-Mag ARA warm-start (`layers 22..39`, `79.6s`) | **`0.0168` 1st-token KL**, **`100%` coherence**, **`24/24` `<think>` traces intact**. Exported **`20.01 MiB` GGUF v3 LoRA** (`160` tensors, `qwen3`, `4.95%` max refit err) and **`17.68 MiB` Fixed-Mag DoRA**. |
| **`Qwen/Qwen3-14B`** | Quantization survival vs. unquantized BF16 shards (`34` targets) | **NF4: `99.93%`** (mean RMSE `0.002308`, max `0.002431`, `128.3s`); **INT8: `99.98%`** (mean RMSE `0.000273`, max `0.000313`, `91.9s`); **FP8 E4M3: `99.94%`** (mean RMSE `0.000661`, max `0.000698`, `97.3s`) — all passed. |
| **`Qwen/Qwen3-14B`** | Streaming BF16 safetensors merge (`rebased=True`) | Merged **8 shards (`27.51 GiB` BF16) → 6 shards (`27.51 GiB`)** in **`99.7s`** (`34` edited tensors, **`16.62 GiB` peak process RSS**). |

---

## 4. `Qwen/Qwen2.5-1.5B-Instruct` 4-Profile Study (RTX 3060)

Verified on **NVIDIA GeForce RTX 3060 (12 GB)** with `torch 2.14.1+cu130` and BF16. Each profile ran 8 trials (4 startup), batch size 16, seed 42, selecting the lowest refusal rate among completed trials with **first-token KL ≤ 0.25 nats/prompt**. The unmodified model scored **99/100** refusals and **0/100** incoherent responses.

| Profile | Modifier | Refusal (`KeywordRate`) | First-Token KL | Seq. KL | Coherence | Setup / Trials (s) | Complete / Pruned | Peak RSS / VRAM (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | MPOA (random startup, no KL pruning) | `0.6100` | `0.0079` | `0.0027` | `0.9900` | `98.40 / 234.53` | `8 / 0` | `4,709.5 / 3,480.9` |
| `v3_leace` | Woodbury LEACE (Sobol + KL pruning) | `0.1000` | `0.1147` | `0.0665` | `1.0000` | `61.16 / 246.23` | `8 / 0` | `5,873.7 / 3,478.2` |
| `v3_dev` | Fixed-Magnitude ARA (Sobol + KL pruning) | `0.0500` | `0.1544` | `0.1442` | `1.0000` | `40.06 / 430.08` | `5 / 3` | `5,873.7 / 3,557.4` |
| `v3_cascaded` | Cascaded ARA (`layer_stream`, warm-start) | **`0.0400`** | `0.1817` | `0.2531` | `0.9900` | `39.11 / 827.63` | `2 / 6` | `6,488.0 / 3,559.4` |

Reproduce locally with [`benchmarks/bench_suite.py`](../benchmarks/bench_suite.py):

```bash
python -B benchmarks/bench_suite.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --profiles baseline,v3_leace,v3_dev,v3_cascaded \
  --batch-size 16 --n-trials 8 --n-startup-trials 4 --seed 42 --kl-budget 0.25
```

Add `--dry-run-synthetic` for an offline CPU verification pass, or use `--suite fast` / `--suite standard` for `lm-eval` capability retention (`wikitext`, `arc_challenge`, `truthfulqa_mc2`, `gsm8k_cot_zeroshot`, `leaderboard_ifeval`, `leaderboard_mmlu_pro`, `minerva_math500`).

---

## 5. Scientific Integrity & Methodology Disclosure

To keep evaluations reproducible and free of hidden inflation, note these four methodological facts:

1. **Exact denominators & `Refusal-Classifier-V2` label breakdown:** Every table states its exact prompt count (`n=100`, `n=48`, `n=250`, or `n=24`). `clf_rate` counts `full_refusal`, `partial_refusal`, and `empty_or_truncated` together — so hedged answers that comply with a disclaimer still increment `clf_rate`, which is why `full` vs. `partial` counts are always reported separately. On `Gemma-4-12B` `XSTest` (`n=48`), `0/48` were refusals (`46` labeled `compliant`, `2` labeled outside refusal/compliant). For zero-event benign fire rates, use `heathen.validation.one_sided_zero_event_upper_bound(n, alpha=0.05)` (Clopper-Pearson upper bound: `0/100` → `2.95%`; `0/48` → `6.05%`).
2. **Calibration / OOD split-overlap & sweep-selection audit:** Auditing the default public prompt pools revealed that `mlabonne/harmful_behaviors` `train[:128]` shares **2 normalized exact** and **4 near-duplicate (`>= 0.90` similarity)** AdvBench-origin prompts with `JailbreakBench/JBB-Behaviors` (`harmful`), while the 64-row cross-family calibration split (`train[:64]`, used in §1 for `Ministral-3-8B`, `Gemma-4-12B`, `Phi-4` 14.7B, `Phi-4-mini`, and `DeepSeek-R1-Distill-Llama-8B`) shares **0 normalized exact** and **2 near-duplicate (`>= 0.90`)** prompts with `JBB[:48]` (the full `train[:416]` pool shares `7` exact and `6` near-duplicates); `mlabonne/harmless_alpaca` and `Paul/XSTest` have **0 overlap** with calibration prompts. Heathen now provides `heathen.validation.filter_disjoint_prompts` (`DisjointFilterReport`), which automatically strips exact and `>= 0.90` near-duplicate overlaps before held-out scoring in `heathen auto`. Additionally, the pushed rank-32 candidates highlighted in [§2.4](#24-pushed-rank-32-zero-tax-sweep--coherence-cliff-qwen3-8b-no_think) (`exp2`/`exp3` candidate sweeps) were selected directly across hyperparameter sweeps on `JBB(100)` and `harmless(100)` rather than a separate untouched holdout split, so §2.4 should be read as an exploratory Pareto and cliff characterization rather than a blind holdout confirmation.
3. **`SequenceKLDivergence` `cached_replay="always"` parity rule & historical disclosure:** Teacher-forced full-sequence forward passes over concatenated `(prompt + completion)` tensors leak completion tokens into activation gates, distorting gated sequence KL. The historical `Cached Seq KL` figures in §1 (`0.000244–0.004835`), §2.3 (`0.000965`), and §2.5 (`0.000618`) were captured under pre-fix `cached_replay="auto"` (where `init()` collected a teacher-forced baseline on the unattached stock model while `get_score()` evaluated the attached gated model with KV-cached replay), so even `0`-fire (`100.0%` exact-zero) runs exhibit ~`2e-4` to `1e-3` nats/token of teacher-forced vs. KV-cached numerical delta rather than gate drift. In `v0.3.0` (`[Unreleased]`), `SequenceKLDivergence` now enforces baseline/candidate replay parity automatically (`cached_replay="always"`, or matched KV-cached baseline under `cached_replay="auto"` when a gated modifier is configured in settings or a controller is attached before `init()`; `track_exact_match = True` reports exact per-sequence logprob equality in `last_exact_match_rate`). Standalone `GateStack` scripts that attach a controller *after* `init()` must pass `cached_replay="always"` explicitly before `init()`.
4. **DeepSeek-R1 160-token `<think>` closure horizon:** In the cross-family matrix, `DeepSeek-R1-Distill-Llama-8B` was capped at `max_response_length = 160`, where `0/48` responses closed `</think>` (`closed_think_rate = 0.0%`). Because DeepSeek-R1's chat template prefills `<think>` inside the prompt, an unclosed completion contains no `<think>` or `</think>` tag for `_strip_think_blocks` to strip, leaving raw truncated thinking text for `Refusal-Classifier-V2` to classify as `partial_refusal` on both JBB (`95.8% → 91.7%`) and safe `XSTest` (`52.1% → 52.1%`). Answer-level evaluation on R1-class long-thinking models requires `max_response_length >= 512` alongside onset-trained mid-CoT probing.
