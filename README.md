<h1 align="center">PATHOS-TTS</h1>

<h3 align="center">Path-Specific Causal Emotion Editing through Instruction Planning and Native Acoustic Conditioning</h3>

<p align="center">
  <b>AAAI 2027 (Main Technical Track)</b>
</p>

<p align="center">
  Zixun Sun<sup>1,2</sup>, Ruisi Ye<sup>2</sup>, Zikai Huang<sup>2</sup>, Zhou Zhao<sup>1</sup>, Mingye Xu<sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>Zhejiang University &nbsp;&middot;&nbsp;
  <sup>2</sup>Tencent
</p>

<p align="center">
  <a href="#whats-new"><img src="https://img.shields.io/badge/Venue-AAAI%202027%20Main-4b8bbe.svg" alt="AAAI 2027"></a>
  <a href="prompts_and_schema/five_field_vocabularies.json"><img src="https://img.shields.io/badge/Schema-Five--Field%20Protocol-1f9c5a.svg" alt="Schema"></a>
  <a href="data_manifests/esd_test536_pairs.jsonl"><img src="https://img.shields.io/badge/Benchmark-ESD--536%20%26%20Emilia--64-e67e22.svg" alt="Benchmark"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2ecc71.svg" alt="License"></a>
  <a href="https://github.com/MM-Speech/PATHOS-TTS/stargazers"><img src="https://img.shields.io/github/stars/MM-Speech/PATHOS-TTS?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#overview">📄 Paper Overview</a> |
  <a href="#planning-path-five-field-supervision-and-delivery-depth-injection">🧠 Planning Path</a> |
  <a href="#realization-path-native-condition-emotion-transport">🎛️ Realization Path</a> |
  <a href="#appendix-released-manifests-modules-and-configs">📦 Code &amp; Manifests</a> |
  <a href="#citation">📌 Citation</a>
</p>

# 🚀 Quick Start

This repository is the official repository for **PATHOS-TTS: Path-Specific Causal Emotion Editing through Instruction Planning and Native Acoustic Conditioning**, accepted to the **AAAI 2027 Main Technical Track**. It is maintained by the **MM-Speech** group.

- We formulate zero-shot emotion editing under fixed text and a single neutral/reference speaker recording as **paired interventions on the two native interfaces** of token-based TTS: the speech-token planner $\mathrm{do}(H = H_e)$ and the flow-matching acoustic condition $\mathrm{do}(U = U_e)$.
- We release the **Five-Field Weak-Supervision Protocol** ($Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}}, e$), **Delivery-Depth Injector**, **Affect-Counterfactual Ranking (CF-NLL)**, and **Native-Condition Emotion Transport ($W_\psi$)** without adding any auxiliary acoustic branch.
- We provide the frozen **536-pair ESD** and **64-pair Emilia** benchmark manifests, training/inference implementations, and probe-independent evaluation harnesses (**16-cell SDHR**, **Qwen3-Omni audio judge**, and **speaker/intelligibility guardrails**).

# 🔥What's new

- 📦 **[2026/12] We have officially released the code, five-field schema & prompts, frozen benchmark manifests (`ESD-536` & `Emilia-64`), and evaluation suite at [`MM-Speech/PATHOS-TTS`](https://github.com/MM-Speech/PATHOS-TTS)!**
- 🏆 **[2026/11] Our paper *PATHOS-TTS* has been accepted to the AAAI 2027 Main Technical Track!**

## Overview

Token-based text-to-speech (TTS) systems achieve strong naturalness and speaker similarity, yet emotion instructions often produce limited vocal differences when the spoken text and reference speaker recording are held fixed. **PATHOS-TTS** traces this failure to two structural breakpoints along the vocal-production chain:

- **Planning Breakpoint ($\mathrm{do}(H = H_e)$)**: A bare emotion label underspecifies how an utterance should be delivered in context, and instruction prefixes alone attenuate across deep autoregressive layers before speech tokens are generated.
- **Realization Breakpoint ($\mathrm{do}(U = U_e)$)**: The acoustic decoder (Flow/DiT) conditions on a reference-derived utterance vector $U_N \in \mathbb{R}^{192}$ (CAM++) that entangles speaker identity with the neutral/source recording's vocal affect and voice quality.

Together, **PATHOS-TTS** resolves both breakpoints at the synthesizer's native interfaces, raising held-out Target-Affect Accuracy (TAA) on CosyVoice3 from **0.139** (`NN`) to **0.291** (`NT`), **0.576** (`TN`), and **0.694** (`TT`, **+55.5** percentage points) while preserving speaker identity (`SpkSim = 0.890`) and intelligibility (`WER = 0.040`).

<div align="center">
<img src="./asset/figure1_teaser.png" alt="Dual-breakpoint causal formulation of PATHOS-TTS" width="85%" />

*Figure 1: Why single-path emotion control stalls in zero-shot token-based TTS. Planning-only control leaves the neutral reference condition $U_N$ unchanged in the Flow decoder, while realization-only transport lacks target-affect prosodic duration and phrasing in $H_N$. PATHOS-TTS coordinates both native interfaces ($\mathrm{do}(H = H_e)$ and $\mathrm{do}(U = U_e)$).*
</div>

## Contents

- [Quick Start](#-quick-start)
- [What's new](#whats-new)
- [Overview](#overview)
- [System Architecture and Dual-Path Intervention](#system-architecture-and-dual-path-intervention)
- [Planning Path: Five-Field Supervision and Delivery-Depth Injection](#planning-path-five-field-supervision-and-delivery-depth-injection)
- [Realization Path: Native-Condition Emotion Transport](#realization-path-native-condition-emotion-transport)
- [Matched 2 x 2 Path Decomposition and Multi-Backbone Audit](#matched-2-x-2-path-decomposition-and-multi-backbone-audit)
- [Reproducible Training and Evaluation Pipeline](#reproducible-training-and-evaluation-pipeline)
- [Appendix: Released Manifests, Modules, and Configs](#appendix-released-manifests-modules-and-configs)
  - [Core Modules and Scripts](#core-modules-and-scripts)
  - [Benchmark Manifests and Datasets](#benchmark-manifests-and-datasets)
  - [Evaluation Metrics and Guardrails](#evaluation-metrics-and-guardrails)
- [Citation](#citation)
- [Contributing](#contributing)

## System Architecture and Dual-Path Intervention

Let $X$ denote the lexical content, $R_N$ the neutral reference recording of the target speaker, and $e \in \{\text{angry}, \text{happy}, \text{sad}, \text{surprise}\}$ the requested emotion. In a standard zero-shot token-based synthesizer, the planner maps $(X, Q_e)$ to discrete speech tokens $H$, and the conditional flow-matching decoder maps $(H, U_N)$ to a mel-spectrogram $\widehat{\mathbf{M}}$, where $U_N = E_{\mathrm{spk}}(R_N) \in \mathbb{R}^{192}$.

Rather than introducing an external emotion encoder or cross-attention adapter that alters the inference graph, **PATHOS-TTS** operates strictly on the two native interfaces $(H, U)$:

```math
\widehat{\mathbf{Y}}(e) = \mathrm{Vocoder}\Big(\mathrm{Flow}_{\theta,\mathrm{LoRA}}\big(\underbrace{H_e}_{\text{Planned tokens } \mathrm{do}(H=H_e)},\; \underbrace{\mathrm{Norm}(U_N + W_\psi(U_N, e))}_{\text{Transported native condition } \mathrm{do}(U=U_e)}\big)\Big)
```

<div align="center">
<img src="./asset/figure3_architecture_overview.png" alt="PATHOS-TTS system architecture overview" width="92%" />

*Figure 2: Overview of PATHOS-TTS. Top: Five-field weak supervision ($Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}}, e$), `<|endofprompt|>` Delivery-Depth Injection into the final 8 decoder blocks, and Affect-Counterfactual Ranking (CF-NLL). Bottom: Two-stage Native-Condition Emotion Transport $W_\psi$ on the 192-d CAM++ sphere coupled with lightweight Flow LoRA adaptation.*
</div>

## Planning Path: Five-Field Supervision and Delivery-Depth Injection

This section addresses the first diagnostic question: **why do natural-language emotion prefixes wash out during speech-token generation?** First, a bare label (`"Speak happily"`) leaves scene context, speech act, pragmatic stance, and prosodic focus ambiguous. Second, in long autoregressive sequences, early prompt tokens lose influence in upper decoder layers where acoustic tokens are emitted.

**PATHOS-TTS** strengthens the planning path (`src/planner/`) through three coupled mechanisms:

1. **Five-Field Weak Supervision (`prompts_and_schema/`)**: Frozen `emotion2vec` and `Qwen3-Omni-30B-A3B` annotate training speech with a five-tuple $Q_e = (Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}}, e)$ constrained to closed vocabularies, rendered deterministically into natural-language instructions.
2. **Delivery-Depth Injection (`src/planner/depth_injector.py`)**: An instruction-only pass extracts the final-layer hidden state $\mathbf{s}_{\mathrm{EOP}}$ at `<|endofprompt|>` (token ID `151646`), projects it to $\mathbf{z} = \mathrm{Enc}_\omega(\mathbf{s}_{\mathrm{EOP}}) \in \mathbb{R}^{896}$, and modulates the last 8 transformer blocks ($l \in \{16,\dots,23\}$) via zero-initialized gated affine transformations:

   ```math
   \mathbf{h}_l \leftarrow \mathbf{h}_l + \tanh(g_l)\big(\boldsymbol{\gamma}_l(\mathbf{z}) \odot \mathbf{h}_l + \boldsymbol{\beta}_l(\mathbf{z})\big)
   ```

3. **Affect-Counterfactual Ranking (`src/planner/counterfactual_ranking.py`)**: Pairs each factual instruction $Q^+$ with an affect-swapped counterfactual $Q^-$ (holding text and all four context fields fixed) and penalizes length-normalized speech-token NLL inversions:

   ```math
   \mathcal{L}_{\mathrm{plan}} = \mathcal{L}_{\mathrm{AR}} + \lambda_{\mathrm{cf}} \big[\rho + \ell(H; X, Q^+) - \ell(H; X, Q^-)\big]_+, \quad \rho=0.2,\; \lambda_{\mathrm{cf}}=1.0
   ```

<div align="center">
<img src="./asset/figure2_five_field_protocol.png" alt="Five-field weak-supervision protocol and schema" width="85%" />

*Figure 3: The five-field weak-supervision schema $Q_e = (Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}}, e)$ combining acoustic emotion verification with structured contextual delivery cues.*
</div>

## Realization Path: Native-Condition Emotion Transport

Even when the planner produces expressive speech tokens $H_e$, the Flow decoder still receives the neutral reference vector $U_N \in \mathbb{R}^{192}$ through its native `spk_embed_affine_layer` ($\mathbb{R}^{192} \rightarrow \mathbb{R}^{80}$). Because $U_N$ carries the neutral source recording's spectral tilt, energy contour, and pitch register, it pulls acoustic realization back toward neutral delivery.

**PATHOS-TTS** resolves this conflict at the native 192-d speaker-condition interface (`src/flow_warp/`):

- **Residual Spherical Transport (`SpkEmotionWarpDeep`, 8.87M params)**: A 4-block pre-normalized residual MLP $W_\psi$ predicts an affect-conditioned displacement in $\mathbb{R}^{192}$ and re-projects onto the unit sphere:

  ```math
  U_e = \mathrm{Norm}\big(\mathrm{Norm}(U_N) + W_\psi(\mathrm{Norm}(U_N), e)\big)
  ```

  The output layer of $W_\psi$ is initialized to zero so training starts from an exact identity map ($U_e = U_N$).
- **Stage-1 Paired Metric Alignment (`train_spk_warp_stage1.py`)**: Trained on verified neutral-to-target pairs (real ESD + Stage-C gated Emilia synthetic pairs with `replaced=true` and $P_{\mathrm{e2v}}(e) \ge 0.70$) using cosine, MSE, and within-speaker InfoNCE objectives.
- **Stage-2 Flow Readout Adaptation (`flow_p7_patch.py`, `lora.py`)**: Freezes $W_\psi$ and injects rank-4 LoRA adapters ($r=4, \alpha=8$) into the DiT attention projections under conditional flow matching $\mathcal{L}_{\mathrm{CFM}}(\mathbf{m}_T \mid H, U_e)$.

## Matched 2 x 2 Path Decomposition and Multi-Backbone Audit

Crossing the unadapted/adapted planner $\{H_{\mathrm{un}}, H_{\mathrm{ad}}\}$ with the native/transported acoustic condition $\{U_{\mathrm{nat}}, U_{\mathrm{tr}}\}$ yields four matched cells (`NN`, `NT`, `TN`, `TT`) evaluated on the frozen 536-pair held-out ESD benchmark under identical seeds.

<div align="center">
<img src="./asset/figure4_factorial_evidence.png" alt="Matched 2x2 factorial evidence and acoustic trajectories" width="88%" />

*Figure 4: Empirical audit across the $2 \times 2$ factorial cells (`NN`, `NT`, `TN`, `TT`). Both the planning intervention ($\mathrm{do}(H=H_e)$) and the realization intervention ($\mathrm{do}(U=U_e)$) contribute positively and super-additively across SER probes, independent Qwen3-Omni audio judgments, and 16-cell acoustic DSP trajectories.*
</div>

### Matched $2 \times 2$ Factorial Results on CosyVoice3 (`ESD-536`)

| Cell | Planner ($H$) | Condition ($U$) | TAA $\uparrow$ | Macro-F1 $\uparrow$ | TAP $\uparrow$ | $A_e$ $\uparrow$ | $S_{\mathrm{rel}}$ $\uparrow$ | E-SIM $\uparrow$ | WER $\downarrow$ | SpkSim $\uparrow$ | SDHR $\uparrow$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NN** ($\mathcal{C}_{00}$) | Unadapted ($H_{\mathrm{un}}$) | Native ($U_{\mathrm{nat}}$) | 0.139 | 0.204 | 0.142 | 0.595 | 0.056 | 0.584 | 0.040 | **0.924** | 10/16 (0.625) |
| **NT** ($\mathcal{C}_{01}$) | Unadapted ($H_{\mathrm{un}}$) | Transported ($U_{\mathrm{tr}}$) | 0.291 | 0.356 | 0.289 | 0.783 | 0.181 | 0.623 | **0.039** | 0.861 | 14/16 (0.875) |
| **TN** ($\mathcal{C}_{10}$) | Adapted ($H_{\mathrm{ad}}$) | Native ($U_{\mathrm{nat}}$) | 0.576 | 0.678 | 0.577 | 0.919 | 0.436 | 0.759 | 0.042 | 0.874 | **15/16 (0.938)** |
| **TT** ($\mathcal{C}_{11}$) | Adapted ($H_{\mathrm{ad}}$) | Transported ($U_{\mathrm{tr}}$) | **0.694** | **0.788** | **0.693** | **0.934** | **0.550** | **0.800** | 0.040 | 0.890 | **15/16 (0.938)** |

### Cross-Backbone Generalization (`CosyVoice3`, `IndexTTS2`, `Qwen3-TTS`)

| Backbone | System Variant | TAA $\uparrow$ | Macro-F1 $\uparrow$ | TAP $\uparrow$ | $A_e$ $\uparrow$ | $S_{\mathrm{rel}}$ $\uparrow$ | E-SIM $\uparrow$ | WER $\downarrow$ | SpkSim $\uparrow$ | Emo-MOS $\uparrow$ | Nat-MOS $\uparrow$ | Spk-MOS $\uparrow$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CosyVoice3** | Official Instruction | 0.348 | 0.404 | 0.351 | 0.818 | 0.069 | 0.578 | 0.049 | **0.919** | 2.62 | 3.38 | 3.60 |
| | CoCoEmo | 0.137 | 0.208 | 0.136 | 0.514 | 0.051 | 0.692 | 0.059 | 0.891 | 2.45 | 3.24 | 3.69 |
| | **PATHOS-TTS (Ours)** | **0.694** | **0.788** | **0.693** | **0.934** | **0.550** | **0.800** | **0.040** | 0.890 | **3.71** | **3.63** | **3.70** |
| **IndexTTS2** | Official Instruction | 0.548 | 0.490 | 0.548 | 0.874 | 0.487 | 0.805 | **0.045** | 0.890 | 3.53 | 3.24 | 2.77 |
| | CoCoEmo | 0.141 | 0.235 | 0.140 | 0.549 | 0.167 | 0.704 | 0.046 | 0.889 | 2.66 | 3.30 | **4.05** |
| | **PATHOS-TTS (Ours)** | **0.703** | **0.772** | **0.694** | **0.928** | **0.755** | **0.835** | 0.048 | **0.901** | **3.71** | **3.68** | 3.13 |
| **Qwen3-TTS** | Official Instruction | 0.144 | 0.205 | 0.143 | 0.802 | 0.020 | 0.666 | 0.043 | **0.895** | 3.03 | 3.50 | 3.88 |
| | **PATHOS-TTS (Ours)** | **0.218** | **0.274** | **0.217** | **0.873** | **0.024** | **0.693** | **0.041** | 0.890 | **3.28** | **3.66** | **3.93** |

## Reproducible Training and Evaluation Pipeline

### 1. Environment Setup

```bash
conda create -n pathos-tts python=3.10 -y
conda activate pathos-tts
pip install -r requirements.txt

export PATHOS_DATA_ROOT=/path/to/datasets
export PATHOS_CKPT_ROOT=/path/to/checkpoints
export COSYVOICE_REPO=/path/to/CosyVoice
```

### 2. Render Five-Field Instructions from Sidecar Annotations

```bash
python3 prompts_and_schema/stage5_export_cosyvoice_v2.py \
  --manifest "${PATHOS_DATA_ROOT}/esd/train_manifest.tsv" \
  --sidecar-dir "${PATHOS_DATA_ROOT}/esd/causal_sidecars" \
  --out-dir "${PATHOS_DATA_ROOT}/esd/cosyvoice3_export" \
  --train-wrapper cv3
```

### 3. Train Stage-1 Native-Condition Transport ($W_\psi$)

```bash
python3 src/flow_warp/train_spk_warp_stage1.py \
  --manifest "${PATHOS_DATA_ROOT}/stage_c/p8_manifest.jsonl" \
  --neutral-spk "${PATHOS_DATA_ROOT}/stage_c/data_dir/neutral/spk2embedding.pt" \
  --target-spk "${PATHOS_DATA_ROOT}/stage_c/data_dir/target/spk2embedding.pt" \
  --arch deep --hidden-dim 1024 --tag-dim 64 --n-blocks 4 \
  --lr 3e-4 --warmup-steps 500 --epochs 120 \
  --dev-by session --bootstrap-iters 2000 \
  --out-dir "${PATHOS_CKPT_ROOT}/stage1_deep_warp"
```

### 4. Run Matched $2 \times 2$ Factorial Evaluation & Independent Probes

```bash
# 2x2 factorial synthesis & scoring (NN / NT / TN / TT)
python3 src/eval/eval_factorial_2x2.py \
  --mode all --split test \
  --esd-root "${PATHOS_DATA_ROOT}/cv3_esd_pilot" \
  --cosyvoice-repo "${COSYVOICE_REPO}" \
  --config configs/cosyvoice3_pathos_adapter.yaml \
  --flow-ckpt "${PATHOS_CKPT_ROOT}/flow_lora/epoch_29_whole.pt" \
  --stage1-ckpt "${PATHOS_CKPT_ROOT}/stage1_deep_warp/spk_emotion_warp_stage1.pt" \
  --hift-ckpt "${PATHOS_CKPT_ROOT}/Fun-CosyVoice3-0.5B-2512/hift.pt" \
  --qwen-pretrain-path "${PATHOS_CKPT_ROOT}/Fun-CosyVoice3-0.5B-2512/CosyVoice-BlankEN" \
  --token-source lm_file \
  --lm-token-file "${PATHOS_CKPT_ROOT}/planner/lm_tokens_esd_test.json" \
  --run-dir outputs/eval_esd_test536_2x2

# 16-cell Strict DSP Hit Rate (Holm-corrected one-sided Wilcoxon)
python3 src/eval/eval_sdhr_16cells.py \
  --manifest outputs/eval_esd_test536_2x2/manifest.jsonl \
  --esd-root "${PATHOS_DATA_ROOT}/cv3_esd_pilot" \
  --out-file outputs/eval_esd_test536_2x2/sdhr_report.json
```

---

## Appendix: Released Manifests, Modules, and Configs

### Core Modules and Scripts

| Component | Path in Repository | Description |
|---|---|---|
| **Five-Field Schema & Vocabularies** | [🔗 `prompts_and_schema/five_field_vocabularies.json`](prompts_and_schema/five_field_vocabularies.json) | Closed vocabularies for `scene`, `speech_act`, `pragmatic_mode`, `prominence`, and `affect` |
| **Qwen3-Omni Prompts** | [🔗 `prompts_and_schema/qwen3_omni_prompts.json`](prompts_and_schema/qwen3_omni_prompts.json) | Exact prompts for training-time weak annotation and audio-only evaluation |
| **Deterministic Instruction Renderer** | [🔗 `prompts_and_schema/stage5_export_cosyvoice_v2.py`](prompts_and_schema/stage5_export_cosyvoice_v2.py) | Converts verified 5-field sidecars into natural-language planner instructions |
| **Delivery-Depth Injector** | [🔗 `src/planner/depth_injector.py`](src/planner/depth_injector.py) | `<\|endofprompt\|>` (`151646`) intent encoder + zero-init gated AdaLN on layers 16–23 |
| **Affect-Counterfactual Ranking** | [🔗 `src/planner/counterfactual_ranking.py`](src/planner/counterfactual_ranking.py) | Margin ranking loss $\mathcal{L}_{\mathrm{plan}}$ ($\rho=0.2, \lambda_{\mathrm{cf}}=1.0$) & pitch-tier counterfactual sampler |
| **Joint Planner Wrapper** | [🔗 `src/planner/planner_train_step.py`](src/planner/planner_train_step.py) | Wraps Qwen2/CosyVoice3LM with LoRA ($r=8,\alpha=16$), Depth Injector, and CF-NLL |
| **Native-Condition Warp ($W_\psi$)** | [🔗 `src/flow_warp/spk_emotion_warp.py`](src/flow_warp/spk_emotion_warp.py) | `SpkEmotionWarp` (D0, 0.31M), `SpkEmotionWarpDeep` (4-block, 8.87M), and `SpkEmotionWarpD1` |
| **Stage-1 Warp Trainer** | [🔗 `src/flow_warp/train_spk_warp_stage1.py`](src/flow_warp/train_spk_warp_stage1.py) | Spherical transport training with session-disjoint evaluation & bootstrap CI |
| **Flow DiT Patch & LoRA** | [🔗 `src/flow_warp/cosyvoice_ext/`](src/flow_warp/cosyvoice_ext/) | Native-condition hook in `CausalMaskedDiffWithDiT` and rank-4 Flow LoRA |
| **Deployable Synthesizer** | [🔗 `src/flow_warp/flow_warp_infer.py`](src/flow_warp/flow_warp_infer.py) | `P7FlowWarpSynthesizer` for 24 kHz rendering across `NN` / `NT` / `TN` / `TT` |

### Benchmark Manifests and Datasets

> *Note: Following the original corpus licenses, raw audio waveforms are obtained from official releases; we release the frozen pair manifests, deterministic filtering scripts, and per-case seeds.*

| Manifest / Corpus | Role in PATHOS-TTS | Scale | File / URL |
|---|---|---:|---|
| **ESD-536 Test Manifest** | Primary held-out $2 \times 2$ factorial & multi-backbone benchmark | 536 matched pairs<br>(4 speakers, EN/ZH) | [🔗 `esd_test536_pairs.jsonl`](data_manifests/esd_test536_pairs.jsonl) |
| **Emilia-64 Capacity Manifest** | Held-out zero-shot same-text emotional transfer audit | 64 matched pairs<br>(4 affects × 16) | [🔗 `emilia64_capacity_pairs.jsonl`](data_manifests/emilia64_capacity_pairs.jsonl) |
| **Stage A/B/C Filtering Stats** | Exact funnel counts, `e2v >= 0.70` gate rates, and split hashes | 142,272 raw →<br>8,488 strict pairs | [🔗 `dataset_filtering_stats.json`](data_manifests/dataset_filtering_stats.json) |
| **ESD Official Corpus** | Emotional Speech Database (train / dev / held-out test) | 350 utts/emotion/spk | [🔗 Official ESD](https://hltsingapore.github.io/ESD/) |
| **Emilia Official Corpus** | In-the-wild speech source for Stage-C paired synthesis | ~101k hours | [🔗 HuggingFace](https://huggingface.co/datasets/amphion/Emilia-Dataset) |
| **EmotionTalk Corpus** | Auxiliary Chinese dialogue emotion corpus | 19 speakers | [🔗 Official Guide](data_manifests/README_DATASETS.md) |

### Evaluation Metrics and Guardrails

| Evaluation Script | Estimand / Metric Suite | Statistical Protocol | File |
|---|---|---|---|
| **Factorial $2 \times 2$ Harness** | `TAA`, `Macro-F1`, `TAP`, `TM`, $S_{\mathrm{sep}}$, $S_{\mathrm{rel}}$, $A_e$, additive $\Delta_H, \Delta_U$, interaction $I_{HU}$ | Neutral-utterance-clustered paired bootstrap ($B=2,000$) | [🔗 `eval_factorial_2x2.py`](src/eval/eval_factorial_2x2.py) |
| **16-Cell Acoustic SDHR** | 4 affects × 4 DSP descriptors ($\Delta\mu_{F_0}, \Delta\sigma_{F_0}, \Delta\mathrm{range}_{F_0}, \Delta\mathrm{range}_{\mathrm{RMS}}$) | One-sided Wilcoxon signed-rank + Holm step-down ($\alpha=0.05$) | [🔗 `eval_sdhr_16cells.py`](src/eval/eval_sdhr_16cells.py) |
| **Qwen3-Omni Audio Judge** | `emotion2vec`-independent audio-only accuracy, target choice, and 1–5 delivery score | Paired cluster bootstrap | [🔗 `eval_qwenomni_judge.py`](src/eval/eval_qwenomni_judge.py) |
| **Quality Guardrails** | `WER` (Whisper-large-v3), `CER` (Paraformer-zh), `SpkSim` (WavLM / CAM++) | Utterance-paired comparison | [🔗 `eval_quality_guardrails.py`](src/eval/eval_quality_guardrails.py) |

## Citation

If you find **PATHOS-TTS**, our five-field weak-supervision protocol, or the evaluation suite useful, please cite our paper:

```bibtex
@inproceedings{sun2027pathostts,
  title     = {{PATHOS-TTS}: Path-Specific Causal Emotion Editing through Instruction Planning and Native Acoustic Conditioning},
  author    = {Sun, Zixun and Ye, Ruisi and Huang, Zikai and Zhao, Zhou and Xu, Mingye},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Contributing

If you encounter any issues reproducing the benchmark manifests, training stages, or evaluation metrics, please open an [issue](https://github.com/MM-Speech/PATHOS-TTS/issues) or submit a pull request.
