# Five-Field Supervision Protocol & Prompts (`prompts_and_schema/`)

This directory contains the controlled vocabularies, prompts, and deterministic rendering code for the **PATHOS-TTS** five-field weak-supervision protocol (Section 4.1 & Supplementary Section 3).

---

## 1. The Five-Field Specification $Q_e = (Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}}, e)$

Given `(audio, transcript, speaker_id)`:
- **Affect ($e = Q_{\mathrm{aff}}$)**:
  - On **ESD** planner training: uses the original human gold affect label (`neutral`, `happy`, `angry`, `sad`, `surprise`).
  - On the **unlabeled general-domain pool (Emilia)**: supplied by frozen `iic/emotion2vec_plus_large` (with a separate $0.70$ confidence gate for Stage-C synthetic realization pairs).
- **Contextual Delivery Fields ($R = (Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}})$)**:
  - Extracted by frozen `Qwen3-Omni-30B-A3B-Instruct` using greedy decoding (`do_sample=False`), conditioned on `(audio, transcript, supplied affect)`.
  - No confidence threshold excludes a contextual field; malformed JSON outputs are retried or mapped to `"unknown"`.

| Field Symbol | Field Name | Vocal-Production Role | Controlled Vocabulary Values |
|---|---|---|---|
| $Q_{\mathrm{sc}}$ | `scene_domain` | Interaction context $C$ | `workplace`, `family`, `school`, `service`, `medical`, `public`, `online`, `social`, `fantasy`, `conflict`, `unknown` |
| $Q_{\mathrm{aff}}$ ($e$) | `affect` | Target affect $e$ | `neutral`, `happy`, `angry`, `sad`, `surprised`, `fearful`, `anxious`, `excited`, `frustrated`, `disappointed`, `calm`, `unknown` |
| $Q_{\mathrm{act}}$ | `speech_act` | Communicative function $F$ | `statement`, `question`, `request`, `command`, `agreement`, `disagreement`, `praise`, `criticism`, `complaint`, `apology`, `comfort`, `joke`, `threat`, `warning`, `refusal`, `thanks`, `suggestion`, `greeting`, `farewell`, `unknown` |
| $Q_{\mathrm{prag}}$ | `pragmatic_mode` | Communicative function $F$ | `literal`, `sarcastic`, `ironic`, `rhetorical`, `emphatic`, `joking`, `teasing`, `understatement`, `overstatement`, `polite`, `impolite`, `unknown` |
| $Q_{\mathrm{pro}}$ | `prominence` | Intonational plan $\Pi$ | `none`, `weak`, `strong`, `contrastive`, `unknown` |

*(Note: As reported in Supplementary Section 3.1, raw ESD training outputs before canonicalization span 15 observed scene strings, 24 speech-act strings, and 15 pragmatic-mode strings, with 4.5% unnormalized prominence entries; `causal_sidecar.py` and `stage5_export_cosyvoice_v2.py` canonicalize all surface forms into the rendered instruction.)*

---

## 2. Deterministic Instruction Rendering

`stage5_export_cosyvoice_v2.py` renders $Q_e$ in the fixed order `[scene, affect, speech_act, prominence + pragmatic_mode]` terminated by `<|endofprompt|>`:

- **CosyVoice3 Wrapper (`--train_wrapper cv3`)**:
  ```text
  You are a helpful assistant. 请根据以下要求表达这句话：场景：工作或商业场景；心理状态：生气愤怒；言语行为：批评；语气要求：明显强调，语用方式直白<|endofprompt|>
  ```
- **TTS-Agnostic Plain Wrapper (`--train_wrapper plain`)**:
  ```text
  请按照以下表达要求朗读：场景：工作或商业场景；心理状态：生气愤怒；言语行为：批评；语气要求：明显强调，语用方式直白<|endofprompt|>
  ```

At **affect-editing inference**, $R = (Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}})$ is held fixed while only $e$ is replaced by the target emotion.

---

## 3. Files in This Directory

- `five_field_vocabularies.json`: Machine-readable controlled vocabularies and bilingual (`en` $\leftrightarrow$ `zh`) surface mappings.
- `qwen3_omni_prompts.json`: Exact prompts used for (1) training-time four-field extraction and (2) evaluation-time audio-only / multimodal affect judging (`PROMPT_A`, `PROMPT_B`, `PROMPT_A4`, `PROMPT_B4`, `PROMPT_T4`, and two-stage SCM prompts).
- `causal_sidecar.py`: Deterministic sidecar validator, heuristic fallback builder, and sharded JSON I/O.
- `stage5_export_cosyvoice_v2.py`: Deterministic instruction renderer and CosyVoice3 training manifest exporter.
