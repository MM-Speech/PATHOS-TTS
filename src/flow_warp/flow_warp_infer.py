#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7 Flow+warp inference wrapper — the deployable back-end of the joint system.

This is the module a peer team plugs in AFTER their CosyVoice3 LM: given a
planned speech-token stream, a neutral CAM++ speaker embedding and a target
affect, it renders 24 kHz audio through the P7 fine-tuned Flow (+ LoRA + the
learned emotion warp). It is the Flow-path counterpart to the embedding-only
`p7_export_community_warp.py` release.

  synth(token, neutral_emb, target_affect, warp=True)   -> full system  (== TT cell)
  synth(token, neutral_emb, target_affect=None, warp=False) -> plain     (== TN cell)

Design invariants (MUST stay byte-identical to src/eval/eval_factorial_2x2.py so that the
deployable module and the paper's factorial evaluator are the same computation):
  * ``clean_state`` / ``load_models`` / ``reset_seed`` / ``synth`` below are
    copied verbatim from src/eval/eval_factorial_2x2.py. If you edit one, edit both.
  * the Flow input embedding is ALWAYS the (neutral) CAM++ embedding; the warp
    transforms it internally by the target label — callers never pre-warp it.

Dependency: the shared CosyVoice3 fork at ``--cosyvoice-repo`` (must expose
``flow.enable_p7_spk_warp`` / ``flow.inference(..., e2v_class_id=...)`` and
``cosyvoice.utils.lora.inject_lora`` / ``lora_target_preset``). The peer team is
in the same CosyVoice3 framework, so this is a path reference, not a copy.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

# 7-way label id used by the P7 warp / e2v conditioning (kept in sync with p7_eval_tn_tt.py).
FLOW_IDS = {"neutral": 0, "happy": 1, "sad": 2, "angry": 3, "surprise": 4}
ALIASES = {"surprised": "surprise", "surprise": "surprise", "happy": "happy", "sad": "sad", "angry": "angry", "neutral": "neutral"}


def add_path(path):
    if path and path not in sys.path:
        sys.path.insert(0, path)


def canon(label):
    import re
    value = re.sub(r"[^a-z_]", "", str(label or "").strip().lower().split("/")[-1])
    return ALIASES.get(value, value)


def clean_state(state):
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"unsupported checkpoint: {type(state)}")
    return {(key[7:] if key.startswith("module.") else key): value for key, value in state.items() if key not in ("epoch", "step")}


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_models(config, flow_ckpt, stage1_ckpt, hift_ckpt, qwen_pretrain_path, device):
    from hyperpyyaml import load_hyperpyyaml
    from cosyvoice.utils.lora import inject_lora, lora_target_preset
    with open(config, encoding="utf-8") as handle:
        cfg = load_hyperpyyaml(handle, overrides={"qwen_pretrain_path": qwen_pretrain_path})
    flow = cfg["flow"]
    flow.enable_p7_spk_warp(num_classes=7, tag_dim=32, hidden_dim=384, init_path=stage1_ckpt, aux_weight=0.1, dropout_rate=0.10)
    for suffixes, include in lora_target_preset("flow"):
        inject_lora(flow, suffixes, include_substr=include, r=4, alpha=8, dropout=0.05)
    missing, unexpected = flow.load_state_dict(clean_state(torch.load(flow_ckpt, map_location="cpu", weights_only=False)), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Flow checkpoint mismatch: missing={list(missing)[:20]} unexpected={list(unexpected)[:20]}")
    with open(config, encoding="utf-8") as handle:
        hift_cfg = load_hyperpyyaml(handle, overrides={"qwen_pretrain_path": qwen_pretrain_path})
    hift = hift_cfg["hift"]
    hift_state = torch.load(hift_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = hift.load_state_dict({key.replace("generator.", ""): value for key, value in hift_state.items()}, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"HiFT checkpoint mismatch: missing={list(missing)[:20]} unexpected={list(unexpected)[:20]}")
    return flow.to(device).eval(), hift.to(device).eval()


@torch.inference_mode()
def _synth(flow, hift, token, embedding, label_id, enable_warp, device, seed):
    reset_seed(seed)
    flow.use_p7_spk_warp = bool(enable_warp)
    token = torch.as_tensor(token, dtype=torch.int32, device=device).reshape(1, -1)
    embedding = torch.as_tensor(embedding, dtype=torch.float32, device=device).reshape(1, -1)
    empty_token = torch.zeros(1, 0, dtype=torch.int32, device=device)
    empty_feat = torch.zeros(1, 0, 80, dtype=torch.float32, device=device)
    e2v_id = None if label_id is None else torch.tensor([label_id], dtype=torch.long, device=device)
    mel, _ = flow.inference(
        token=token, token_len=torch.tensor([token.size(1)], dtype=torch.int32, device=device),
        prompt_token=empty_token, prompt_token_len=torch.tensor([0], dtype=torch.int32, device=device),
        prompt_feat=empty_feat, prompt_feat_len=torch.tensor([0], dtype=torch.int32, device=device),
        embedding=embedding, streaming=False, finalize=True, e2v_class_id=e2v_id,
    )
    wav, _ = hift.inference(speech_feat=mel)
    return wav.squeeze(0).float().cpu().numpy()


class P7FlowWarpSynthesizer:
    """Load once, synthesize many. 24 kHz output."""

    SAMPLE_RATE = 24000

    def __init__(self, config, flow_ckpt, stage1_ckpt, hift_ckpt, qwen_pretrain_path,
                 cosyvoice_repo, device="cuda"):
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; P7 Flow needs a GPU")
        add_path(cosyvoice_repo)
        add_path(os.path.join(cosyvoice_repo, "third_party", "Matcha-TTS"))
        self.device = torch.device(device)
        self.flow, self.hift = load_models(config, flow_ckpt, stage1_ckpt, hift_ckpt, qwen_pretrain_path, self.device)

    def synth(self, token, neutral_emb, target_affect=None, warp=True, seed=0):
        """token: 1-D int speech-token stream (CosyVoice3 speech_tokenizer_v3, 25 Hz);
        neutral_emb: 192-d CAM++ embedding of a NEUTRAL rendition;
        target_affect: one of neutral/happy/sad/angry/surprise (required if warp);
        warp: True => learned emotion warp on (full system); False => off."""
        label_id = None
        if warp:
            affect = canon(target_affect)
            if affect not in FLOW_IDS:
                raise ValueError(f"warp=True requires a valid target_affect in {sorted(FLOW_IDS)}, got {target_affect!r}")
            label_id = FLOW_IDS[affect]
        return _synth(self.flow, self.hift, token, neutral_emb, label_id, warp, self.device, seed)


def _load_emb_lookup(path):
    if not path:
        return None
    data = torch.load(path, map_location="cpu", weights_only=False)
    return {key: np.asarray(value, dtype=np.float32).reshape(-1) for key, value in data.items()}


def main():
    parser = argparse.ArgumentParser(description="Batch-render audio from LM tokens through the P7 Flow+warp system.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--flow-ckpt", required=True)
    parser.add_argument("--stage1-ckpt", required=True)
    parser.add_argument("--hift-ckpt", required=True)
    parser.add_argument("--qwen-pretrain-path", required=True)
    parser.add_argument("--cosyvoice-repo", required=True)
    parser.add_argument("--jobs", required=True, help="jsonl: {case_id, token:[int], target_affect, neutral_emb:[float] OR neutral_utt}")
    parser.add_argument("--emb-lookup", default="", help="optional utt2embedding.pt to resolve neutral_utt -> emb")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--warp", choices=("on", "off"), default="on")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import soundfile as sf
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_lookup = _load_emb_lookup(args.emb_lookup)
    engine = P7FlowWarpSynthesizer(args.config, args.flow_ckpt, args.stage1_ckpt, args.hift_ckpt,
                                   args.qwen_pretrain_path, args.cosyvoice_repo, args.device)
    warp = args.warp == "on"
    rows = [json.loads(line) for line in Path(args.jobs).read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, row in enumerate(rows, 1):
        token = np.asarray(row["token"], dtype=np.int64).reshape(-1)
        if "neutral_emb" in row and row["neutral_emb"] is not None:
            emb = np.asarray(row["neutral_emb"], dtype=np.float32).reshape(-1)
        elif emb_lookup is not None and row.get("neutral_utt") in emb_lookup:
            emb = emb_lookup[row["neutral_utt"]]
        else:
            raise RuntimeError(f"case {row.get('case_id')} has no neutral_emb and no resolvable neutral_utt")
        wav = engine.synth(token, emb, row.get("target_affect"), warp=warp, seed=args.seed)
        stem = str(row.get("case_id", f"case{index}")).replace("/", "_")
        sf.write(out_dir / f"{stem}.wav", wav, engine.SAMPLE_RATE)
        print(f"[infer] {index}/{len(rows)} {stem} warp={args.warp}", flush=True)
    print(f"[done] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
