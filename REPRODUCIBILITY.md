# Reproducibility Protocol & Engineering Guide

This document corresponds to **Supplementary Sections 6, 7, 8, and 9** of the AAAI-27 camera-ready paper.

---

## 1. Reproducibility & Hardware Safety Gates (Suppl. Sec. 8)

1. **Artifact Logging**: Every training and evaluation run records split and checkpoint hashes, trainable parameter counts, decoding hyperparameters, append-only raw predictions (`e2v_raw.jsonl`, `qwenomni_raw.jsonl`), and per-seed bootstrap metrics.
2. **DataLoader & Thread Safety Budget**:
   - **2-GPU Smoke Configuration**: `NUM_WORKERS=1` per rank, `PREFETCH=4`, `PIN_MEMORY=False`, and intra-process CPU thread pools capped at 1 (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CV3_CPU_THREADS_PER_PROC=1 CV3_TORCH_INTEROP_THREADS=1`).
   - **8-GPU Full Training**: `NUM_WORKERS=1` per rank, `PREFETCH=2`, enforcing the strict process-queue budget:
     $$N_{\mathrm{GPU}} \times N_{\mathrm{worker}} \times N_{\mathrm{prefetch}} \le 128$$
3. **Main-Table Admission Rule**: The main-table results use a fixed held-out subset sampled from ESD. Compare systems on the same matched pairs, with identical neutral references and case-level seeds, and report paired cluster-bootstrap intervals ($B = 2,000$). See the [dataset preparation guide](data_manifests/README_DATASETS.md) for official access and local setup.

---

## 2. Step-by-Step Reproduction Pipeline

### Step 1: Five-Field Weak Supervision & Instruction Rendering (`prompts_and_schema/`)
- **Input**: `(audio, transcript, speaker_id)`.
- **Affect ($e$)**: Human gold label on ESD; `iic/emotion2vec_plus_large` weak label on unlabeled general-domain speech (gated at $\ge 0.70$ for Stage-C synthetic realization pairs).
- **Contextual Fields** ($`R = (Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}})`$): Extracted by frozen `Qwen3-Omni-30B-A3B-Instruct` under greedy decoding conditioned on `(audio, transcript, supplied affect)` using the exact prompt in `prompts_and_schema/qwen3_omni_prompts.json`.
- **Rendering**: `prompts_and_schema/stage5_export_cosyvoice_v2.py` deterministically formats the five fields in fixed order (*scene*, *affect*, *speech act*, *pragmatic mode*, *prominence*) followed by `<|endofprompt|>`:
  ```text
  You are a helpful assistant. 请根据以下要求表达这句话：场景：<scene>；心理状态：<affect>；言语行为：<speech_act>；语气要求：<prominence>，语用方式<pragmatic_mode><|endofprompt|>
  ```

### Step 2: Planning-Path Adaptation (`src/planner/`)
- **Base Checkpoint**: `CosyVoice3-0.5B` (`Qwen2`-based speech-token planner, 24 decoder blocks, hidden width $896$).
- **LoRA**: Injected into `q_proj, k_proj, v_proj, o_proj` across all 24 blocks with rank $r = 8$, $\alpha = 16$, dropout $0.1$, and instruction dropout $0.1$ (replacing the instruction with a neutral prompt).
- **Delivery-Depth Injector (`src/planner/depth_injector.py`)**:
  - Reads the final-layer hidden state of `<|endofprompt|>` ($\text{token\_id} = 151646$) from an instruction-only forward pass.
  - Projects $\mathbf{s}_{\mathrm{EOP}} \in \mathbb{R}^{896}$ through `LayerNorm -> Linear(896, 896) -> GELU -> Linear(896, 896) -> Linear(896, 896)` to obtain $\mathbf{z}$.
  - Modulates the last 8 transformer blocks ($l \in \lbrace 16, \dots, 23\rbrace$) via $`\mathbf{h}_l \leftarrow \mathbf{h}_l + \tanh(g_l)[\boldsymbol{\gamma}_l(\mathbf{z}) \odot \mathbf{h}_l + \boldsymbol{\beta}_l(\mathbf{z})]`$, with zero-initialized $`\boldsymbol{\gamma}_l, \boldsymbol{\beta}_l`$ and $g_l = 0.1$ ($15.27\text{M}$ parameters; $16.35\text{M}$ total trainable with LoRA).
- **Affect-Counterfactual Ranking (`src/planner/counterfactual_ranking.py`)**:
  - For each factual instruction $Q^+ = Q_{e^+}$, samples a non-ground-truth affect $e^- \neq e^+$ and swaps only the affect slot while keeping text $X$, contextual fields $R$, and target speech tokens $H$ fixed.
  - Minimizes $`\mathcal{L}_{\mathrm{plan}} = \ell(H; X, Q^+) + \lambda_{\mathrm{cf}} \max(0, \rho + \ell(H; X, Q^+) - \ell(H; X, Q^-))`$ with $`\rho = 0.2, \lambda_{\mathrm{cf}} = 1.0`$.
- **Optimization & Decoding**: AdamW ($\text{lr} = 1\times 10^{-5}$, weight decay $0.01$, WarmupLR $2,000$ steps). Inference uses repetition-aware sampling (`ras_sampling`) with $`\text{top-}p = 0.8, \text{top-}k = 25, \text{win\_size} = 10, \tau_r = 0.1`$.

### Step 3: Realization-Path Adaptation (`src/flow_warp/`)
- **Stage-1 Condition Transport (`src/flow_warp/train_spk_warp_stage1.py`)**:
  - Trains `SpkEmotionWarpDeep` ($64$-d affect embedding, width $1024$, $4$ pre-norm residual blocks, zero-initialized $192$-d output layer; $8.87\text{M}$ parameters) or compact `SpkEmotionWarp` (D0, width $384$, $\sim 0.3\text{M}$ parameters) on session-disjoint neutral-to-target CAM++ pairs.
- **Stage-2 Flow Readout Adaptation (`src/flow_warp/cosyvoice_ext/`)**:
  - Freezes $W_\psi$ and injects lightweight LoRA ($r = 4, \alpha = 8$, dropout $0.05$) into `to_q, to_k, to_v, to_out.0, ff.ff.0.0, ff.ff.2, attn_norm.linear` of `decoder.estimator.transformer_blocks` and `decoder.estimator.proj_out`.
  - Trains with conditional flow-matching loss $\mathcal{L}_{\mathrm{CFM}}(\mathbf{m}_T \mid H, U_e)$ at $\text{lr} = 2\times 10^{-5}$ for 30 epochs (`configs/cosyvoice3_pathos_adapter.yaml`).

### Step 4: Matched $2 \times 2$ Evaluation & Independent Probes (`src/eval/`)
- **Primary Affect Space (`src/eval/eval_factorial_2x2.py`)**: Computes TAA, Macro-F1, TAP, TM, $S_{\mathrm{sep}}$, $S_{\mathrm{rel}}$, and $A_e$ across `NN`, `NT`, `TN`, `TT`, with $2,000$-iteration neutral-utterance-clustered paired bootstrap.
- **Audio-Only Qwen3-Omni Judge (`src/eval/eval_qwenomni_judge.py`)**: Evaluates synthesized waveforms without transcripts or target labels.
- **Probe-Independent SDHR (`src/eval/eval_sdhr_16cells.py`)**: Evaluates 16 affect–descriptor cells ($\text{mean } F_0$, $F_0 \text{ std}$, $F_0 \text{ range}$, $\text{RMS range}$ across `angry, happy, sad, surprise`) using one-sided paired Wilcoxon signed-rank tests with Holm step-down adjustment ($\alpha = 0.05$).
- **Fidelity Guardrails (`src/eval/eval_quality_guardrails.py`)**: Computes Whisper WER, Paraformer CER, and WavLM/CAM++ speaker similarity.
