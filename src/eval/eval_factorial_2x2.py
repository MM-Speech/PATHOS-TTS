#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7 joint LM x Flow 2x2 factorial evaluator (NN / NT / TN / TT).

This is a strict superset of the frozen NN->NT Flow-path evaluator
(``p7_eval_flowpath_e2v_test.py``). It reuses the *identical* checkpoint,
neutral CAM++ embedding anchor, per-pair sampling seed, emotion2vec probe,
metric definitions and neutral-utterance-clustered paired bootstrap, so all four cells
land on one comparable table.

The only quantity that differs across cells is the speech token fed to Flow:

  cell  speech_token source        Flow P7 warp   e2v_class_id
  ----  -------------------------  ------------   ------------
  NN    neutral rendition token     OFF            None
  NT    neutral rendition token     ON (target)    target
  TN    target-emotion token *      OFF            None
  TT    target-emotion token *      ON (target)    target

  * the target-emotion token comes from ``--token-source``:
      - ``lm_file``  : a peer LM planned it from (text + target affect) ONLY,
                       with NO access to the target recording. This is the
                       deployable paper path.
      - ``oracle``   : the real target recording's own speech_token. NOT
                       deployable (leaks the target recording); used as a
                       harness smoke test and an upper-bound ceiling.

The Flow input embedding is ALWAYS the neutral CAM++ embedding (identity
anchor); the P7 warp transforms it internally by the target label. Target ESD
recordings are emotion2vec references only and are never Flow inputs (except in
the explicitly-labelled ``oracle`` token path, where only their *token* — not
their audio — feeds Flow).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

TARGETS = ("angry", "happy", "sad", "surprise")
FLOW_IDS = {"neutral": 0, "happy": 1, "sad": 2, "angry": 3, "surprise": 4}
ALIASES = {"surprised": "surprise", "surprise": "surprise", "happy": "happy", "sad": "sad", "angry": "angry", "neutral": "neutral", "fearful": "fear", "fear": "fear", "disgusted": "disgust", "disgust": "disgust", "unknown": "other", "other": "other"}

# cell -> (token axis, warp on/off). token axis "N" = neutral token, "T" = target-emotion token.
CELLS = (("NN", "N", False), ("NT", "N", True), ("TN", "T", False), ("TT", "T", True))
CONTRASTS = (("NT", "NN"), ("TN", "NN"), ("TT", "NN"), ("TT", "TN"), ("TT", "NT"))


def add_path(path):
    if path and path not in sys.path:
        sys.path.insert(0, path)


def canon(label):
    value = str(label or "").strip().lower().split("/")[-1]
    value = re.sub(r"[^a-z_]", "", value)
    return ALIASES.get(value, value)


def read_kv(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, value = line.split(maxsplit=1)
            out[key] = value
    return out


def clean_state(state):
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"unsupported checkpoint: {type(state)}")
    return {(key[7:] if key.startswith("module.") else key): value for key, value in state.items() if key not in ("epoch", "step")}


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_lm_tokens(path):
    """Peer LM speech tokens keyed by case_id. Accepts .json {case_id:[int,...]}
    or .pt {case_id: LongTensor/list}. Values are pure CosyVoice3 speech-token
    id streams (25 Hz), with NO sos/eos/task tokens."""
    path = Path(path)
    if path.suffix == ".pt":
        raw = torch.load(path, map_location="cpu", weights_only=False)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for key, value in raw.items():
        arr = np.asarray(value if not torch.is_tensor(value) else value.cpu().numpy(), dtype=np.int64).reshape(-1)
        if arr.size == 0:
            continue
        out[str(key)] = arr
    if not out:
        raise RuntimeError(f"no usable LM tokens in {path}")
    return out


def load_cases(root, split, max_cases, token_source, lm_tokens=None):
    root = Path(root)
    data = root / "data_dir" / split
    tsv = root / "delta_pairs" / f"esd_delta_pairs_{split}.tsv"
    for path in (data / "wav.scp", data / "utt2embedding.pt", data / "utt2speech_token.pt", tsv):
        if not Path(path).exists():
            raise FileNotFoundError(f"missing split asset: {path}")
    wav = read_kv(data / "wav.scp")
    emb = torch.load(data / "utt2embedding.pt", map_location="cpu", weights_only=False)
    token = torch.load(data / "utt2speech_token.pt", map_location="cpu", weights_only=False)
    cases, broken = [], Counter()
    for line in tsv.read_text(encoding="utf-8").splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) < 5:
            broken["malformed"] += 1
            continue
        neutral, target, affect_raw, speaker, text = fields[:5]
        affect = canon(affect_raw)
        if affect not in TARGETS:
            broken[f"unsupported:{affect}"] += 1
            continue
        checks = {
            "neutral_wav": neutral in wav and Path(wav.get(neutral, "")).is_file(),
            "target_wav": target in wav and Path(wav.get(target, "")).is_file(),
            "neutral_embedding": neutral in emb,
            "neutral_token": neutral in token,
        }
        case_id = f"{neutral}__to__{target}"
        # target-emotion token availability depends on the chosen source
        if token_source == "oracle":
            checks["target_token"] = target in token
            target_token = np.asarray(token[target], dtype=np.int64).reshape(-1) if target in token else None
        elif token_source == "none":  # export-only listing: peer LM will produce the T-token later
            target_token = None
        else:  # lm_file
            checks["lm_token"] = lm_tokens is not None and case_id in lm_tokens
            target_token = lm_tokens.get(case_id) if lm_tokens else None
        if not all(checks.values()):
            for key, ok in checks.items():
                if not ok:
                    broken[key] += 1
            continue
        cases.append({
            "case_id": case_id, "neutral_utt": neutral, "target_utt": target, "speaker": speaker,
            "text": text, "target_affect": affect, "e2v_class_id": FLOW_IDS[affect],
            "neutral_wav": wav[neutral], "target_wav": wav[target],
            "embedding": np.asarray(emb[neutral], dtype=np.float32).reshape(-1),
            "neutral_token": np.asarray(token[neutral], dtype=np.int64).reshape(-1),
            "target_token": None if target_token is None else np.asarray(target_token, dtype=np.int64).reshape(-1),
        })
    # In lm_file mode, tsv rows without a peer token are expected (skipped, not fatal).
    fatal = {k: v for k, v in broken.items() if k not in ("lm_token",)}
    if fatal:
        raise RuntimeError(f"{split} integrity failure: {dict(fatal)}")
    if not cases:
        raise RuntimeError(f"no evaluable cases for split={split} token_source={token_source}; broken={dict(broken)}")
    counts = Counter(case["target_affect"] for case in cases)
    if set(counts) != set(TARGETS):
        raise RuntimeError(f"incomplete affect coverage: {dict(counts)} (broken={dict(broken)})")
    if max_cases <= 0 or max_cases >= len(cases):
        return cases, dict(broken)
    selected, by_affect = [], {affect: [case for case in cases if case["target_affect"] == affect] for affect in TARGETS}
    cursor = 0
    while len(selected) < max_cases:
        added = False
        for affect in TARGETS:
            if cursor < len(by_affect[affect]) and len(selected) < max_cases:
                selected.append(by_affect[affect][cursor])
                added = True
        if not added:
            break
        cursor += 1
    return selected, dict(broken)


def load_models(args, device):
    from hyperpyyaml import load_hyperpyyaml
    from cosyvoice.utils.lora import inject_lora, lora_target_preset
    with open(args.config, encoding="utf-8") as handle:
        cfg = load_hyperpyyaml(handle, overrides={"qwen_pretrain_path": args.qwen_pretrain_path})
    flow = cfg["flow"]
    flow.enable_p7_spk_warp(num_classes=7, tag_dim=32, hidden_dim=384, init_path=args.stage1_ckpt, aux_weight=0.1, dropout_rate=0.10)
    for suffixes, include in lora_target_preset("flow"):
        inject_lora(flow, suffixes, include_substr=include, r=4, alpha=8, dropout=0.05)
    missing, unexpected = flow.load_state_dict(clean_state(torch.load(args.flow_ckpt, map_location="cpu", weights_only=False)), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Flow checkpoint mismatch: missing={list(missing)[:20]} unexpected={list(unexpected)[:20]}")
    with open(args.config, encoding="utf-8") as handle:
        hift_cfg = load_hyperpyyaml(handle, overrides={"qwen_pretrain_path": args.qwen_pretrain_path})
    hift = hift_cfg["hift"]
    hift_state = torch.load(args.hift_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = hift.load_state_dict({key.replace("generator.", ""): value for key, value in hift_state.items()}, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"HiFT checkpoint mismatch: missing={list(missing)[:20]} unexpected={list(unexpected)[:20]}")
    return flow.to(device).eval(), hift.to(device).eval()


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def synth(flow, hift, token, embedding, label_id, enable_warp, device, seed):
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


def existing(path):
    done = set()
    if not Path(path).is_file():
        return done
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if all(Path(row[f"{cell.lower()}_wav"]).is_file() for cell, _, _ in CELLS):
                done.add(row["case_id"])
    return done


def run_synthesis(args, run_dir, lm_tokens):
    import soundfile as sf
    if not torch.cuda.is_available():
        raise RuntimeError("P7 evaluation requires CUDA; CPU fallback is forbidden")
    run_dir = Path(run_dir)
    wav_dir = run_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    cases, broken = load_cases(args.esd_root, args.split, args.max_cases, args.token_source, lm_tokens)
    manifest = run_dir / "manifest.jsonl"
    done = existing(manifest) if args.resume else set()
    flow, hift = load_models(args, torch.device("cuda"))
    atomic_json(run_dir / "run_manifest.json", {
        "protocol": "joint LM x Flow 2x2 factorial (NN/NT/TN/TT) fixed-pair intervention",
        "split": args.split, "token_source": args.token_source,
        "n_cases": len(cases), "class_counts": dict(Counter(case["target_affect"] for case in cases)),
        "skipped": broken,
        "checkpoint": args.flow_ckpt, "stage1_checkpoint": args.stage1_ckpt, "config": args.config,
        "lm_token_file": args.lm_token_file if args.token_source == "lm_file" else None,
        "cells": {
            "NN": "neutral token; P7 warp OFF; neutral CAM++ embedding",
            "NT": "neutral token; P7 warp ON (target); neutral CAM++ embedding",
            "TN": "target-emotion token; P7 warp OFF; neutral CAM++ embedding",
            "TT": "target-emotion token; P7 warp ON (target); neutral CAM++ embedding",
        },
        "embedding_rule": "Flow embedding is ALWAYS the neutral CAM++ embedding; the warp transforms it internally",
        "target_audio_rule": "target recordings are emotion2vec references only; in oracle mode only their TOKEN feeds Flow, never their audio",
        "seed_rule": f"{args.seed_base} + 1009 * sorted case index; reset identically across all four cells",
    })
    device = torch.device("cuda")
    with manifest.open("a", encoding="utf-8") as handle:
        for index, case in enumerate(cases):
            if case["case_id"] in done:
                continue
            seed = args.seed_base + 1009 * index
            stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", case["case_id"])
            row = {key: value for key, value in case.items() if key not in ("embedding", "neutral_token", "target_token")}
            row["seed"] = seed
            for cell, axis, warp in CELLS:
                token = case["neutral_token"] if axis == "N" else case["target_token"]
                label_id = case["e2v_class_id"] if warp else None
                wav = synth(flow, hift, token, case["embedding"], label_id, warp, device, seed)
                wav_path = wav_dir / f"{stem}__{cell}.wav"
                sf.write(wav_path, wav, 24000)
                row[f"{cell.lower()}_wav"] = str(wav_path)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            print(f"[synth] {index + 1}/{len(cases)} {case['target_affect']} {case['case_id']}", flush=True)
    return manifest


def load_e2v(model_id):
    from funasr import AutoModel
    return AutoModel(model=model_id, disable_update=True)


def probe(model, wav_path):
    result = model.generate(wav_path, granularity="utterance", extract_embedding=True)[0]
    embedding = np.asarray(result.get("feats", result.get("embedding")), dtype=np.float32).reshape(-1)
    probs = {canon(label): float(score) for label, score in zip(result.get("labels", []), result.get("scores", []))}
    if not probs:
        raise RuntimeError(f"emotion2vec returned no probabilities: {wav_path}")
    return {"embedding": embedding.tolist(), "probabilities": probs, "prediction": max(probs, key=probs.get)}


def metrics(rows):
    rows = [row for row in rows if row["target_affect"] in TARGETS]
    labels, preds = [row["target_affect"] for row in rows], [row["prediction"] for row in rows]
    taps, margins, f1s = [], [], []
    for row in rows:
        target, probs = row["target_affect"], row["probabilities"]
        score = float(probs.get(target, 0.0))
        taps.append(score)
        margins.append(score - max((value for label, value in probs.items() if label != target), default=0.0))
    for affect in TARGETS:
        tp = sum(true == affect and pred == affect for true, pred in zip(labels, preds))
        fp = sum(true != affect and pred == affect for true, pred in zip(labels, preds))
        fn = sum(true == affect and pred != affect for true, pred in zip(labels, preds))
        f1s.append(0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn))
    return {"n": len(rows), "TAA": float(np.mean([true == pred for true, pred in zip(labels, preds)])), "macro_F1": float(np.mean(f1s)), "TAP": float(np.mean(taps)), "TM": float(np.mean(margins)), "per_class_recall": {affect: float(np.mean([pred == affect for true, pred in zip(labels, preds) if true == affect])) for affect in TARGETS}}


def ssep(rows):
    selected = [row for row in rows if row["target_affect"] in TARGETS]
    labels = [row["target_affect"] for row in selected]
    if not selected or set(labels) != set(TARGETS):
        return None
    vectors = np.stack([np.asarray(row["embedding"], dtype=np.float32) for row in selected])
    global_center, between, within = vectors.mean(axis=0), [], []
    for affect in TARGETS:
        part = vectors[[idx for idx, label in enumerate(labels) if label == affect]]
        center = part.mean(axis=0)
        between.append(np.sum((center - global_center) ** 2))
        within.append(np.mean(np.sum((part - center) ** 2, axis=1)))
    return None if np.mean(within) <= 0 else float(np.mean(between) / np.mean(within))


def alignment(before, after, real_target, real_neutral):
    index = {name: {row["case_id"]: row for row in rows} for name, rows in (("before", before), ("after", after), ("real_target", real_target), ("real_neutral", real_neutral))}
    per_class = {}
    for affect in TARGETS:
        synth_delta, real_delta = [], []
        for case_id, after_row in index["after"].items():
            before_row, target_row, neutral_row = index["before"].get(case_id), index["real_target"].get(case_id), index["real_neutral"].get(case_id)
            if not before_row or not target_row or not neutral_row or after_row["target_affect"] != affect:
                continue
            synth_delta.append(np.asarray(after_row["embedding"]) - np.asarray(before_row["embedding"]))
            real_delta.append(np.asarray(target_row["embedding"]) - np.asarray(neutral_row["embedding"]))
        if not synth_delta:
            per_class[affect] = None
            continue
        left, right = np.mean(np.stack(synth_delta), axis=0), np.mean(np.stack(real_delta), axis=0)
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        per_class[affect] = None if denominator == 0 else float(np.dot(left, right) / denominator)
    valid = [value for value in per_class.values() if value is not None]
    return {"per_class": per_class, "macro_A_e": float(np.mean(valid)) if valid else None}


def paired_bootstrap(before, after, n_boot, seed):
    before_by, after_by = {row["case_id"]: row for row in before}, {row["case_id"]: row for row in after}
    pairs = [(before_by[key], after_by[key]) for key in sorted(set(before_by) & set(after_by))]
    clusters = defaultdict(list)
    for pair in pairs:
        clusters[pair[0]["neutral_utt"]].append(pair)
    cluster_values = list(clusters.values())
    left, right = metrics([pair[0] for pair in pairs]), metrics([pair[1] for pair in pairs])
    rng, samples = np.random.default_rng(seed), {key: [] for key in ("TAA", "macro_F1", "TAP", "TM")}
    for _ in range(n_boot):
        chosen = [cluster_values[idx] for idx in rng.integers(0, len(cluster_values), size=len(cluster_values))]
        flat = [pair for cluster in chosen for pair in cluster]
        boot_left, boot_right = metrics([pair[0] for pair in flat]), metrics([pair[1] for pair in flat])
        for key in samples:
            samples[key].append(boot_right[key] - boot_left[key])
    output = {"n_pairs": len(pairs), "n_clusters": len(cluster_values), "n_boot": n_boot}
    for key, values in samples.items():
        values = np.asarray(values)
        output[key] = {"after_minus_before": float(right[key] - left[key]), "CI95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))], "p_after_le_before": float(np.mean(values <= 0.0))}
    return output


def write_confusion(rows, path):
    predicted = sorted(set(TARGETS) | {row["prediction"] for row in rows})
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target\\pred", *predicted])
        for affect in TARGETS:
            writer.writerow([affect, *[sum(row["target_affect"] == affect and row["prediction"] == pred for row in rows) for pred in predicted]])


def run_e2v(args, run_dir, manifest):
    run_dir = Path(run_dir)
    cases = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_path, cache = run_dir / "e2v_raw.jsonl", {}
    if args.resume and raw_path.is_file():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cache[(row["case_id"], row["condition"])] = row
    model = load_e2v(args.e2v_model)
    conditions = [(cell, f"{cell.lower()}_wav") for cell, _, _ in CELLS] + [("real_target", "target_wav"), ("real_neutral", "neutral_wav")]
    jobs = [(name, case[key], case) for case in cases for name, key in conditions]
    with raw_path.open("a", encoding="utf-8") as handle:
        for index, (condition, wav, case) in enumerate(jobs, 1):
            key = (case["case_id"], condition)
            if key in cache:
                continue
            row = {"case_id": case["case_id"], "neutral_utt": case["neutral_utt"], "target_utt": case["target_utt"], "speaker": case["speaker"], "target_affect": case["target_affect"], "condition": condition, "wav": wav, **probe(model, wav)}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            cache[key] = row
            print(f"[e2v] {index}/{len(jobs)} {condition} {case['case_id']}", flush=True)
    grouped = defaultdict(list)
    for row in cache.values():
        grouped[row["condition"]].append(row)
    required = {cell for cell, _, _ in CELLS} | {"real_target", "real_neutral"}
    have = {name: len(rows) for name, rows in grouped.items()}
    if set(grouped) != required or any(have.get(name, 0) != len(cases) for name in required):
        raise RuntimeError(f"incomplete emotion2vec output; refuse partial report (need {len(cases)} each; have {have})")
    real_target, real_neutral = grouped["real_target"], grouped["real_neutral"]
    real_sep = ssep(real_target)
    cell_metrics = {}
    for cell, _, _ in CELLS:
        result = metrics(grouped[cell])
        result["S_sep"] = ssep(grouped[cell])
        result["S_rel"] = None if result["S_sep"] is None or real_sep in (None, 0.0) else result["S_sep"] / real_sep
        cell_metrics[cell] = result
    contrasts = {f"{a}_minus_{b}": paired_bootstrap(grouped[b], grouped[a], args.n_boot, args.bootstrap_seed) for a, b in CONTRASTS}
    align = {f"{cell}_vs_NN": alignment(grouped["NN"], grouped[cell], real_target, real_neutral) for cell in ("NT", "TN", "TT")}
    result = {
        "protocol": "same P7+LoRA checkpoint/input/seed; token axis N=neutral T=target-emotion; warp axis off/on(target); embedding always neutral",
        "split": args.split, "token_source": args.token_source, "emotion2vec_model": args.e2v_model,
        "n_cases": len(cases), "real_ESD_target_S_sep": real_sep,
        "cell_metrics": cell_metrics, "contrasts_paired_bootstrap": contrasts, "direction_alignment_A_e": align,
    }
    atomic_json(run_dir / "e2v_metrics.json", result)
    for cell, _, _ in CELLS:
        write_confusion(grouped[cell], run_dir / f"confusion_{cell}.csv")
    report = [
        f"# P7 joint LM x Flow 2x2 factorial emotion2vec report ({args.split}, token_source={args.token_source})",
        "",
        "- Same `epoch_29` fine-tuned P7+LoRA checkpoint; neutral CAM++ embedding anchor for all cells; no prompt; same per-pair seed.",
        "- Token axis: N = neutral rendition token; T = target-emotion token"
        + (" (peer LM planned from text+affect only, deployable)." if args.token_source == "lm_file" else " (ORACLE = real target recording token; NOT deployable, ceiling only)."),
        "- Warp axis: off / on(target-label P7 warp). Target ESD recordings are emotion2vec references only.",
        "",
        "| Cell | token | warp | TAA | Macro-F1 | TAP | TM | S_sep | S_rel |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cell, axis, warp in CELLS:
        value = cell_metrics[cell]
        report.append("| {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {} |".format(
            cell, axis, "on" if warp else "off", value["TAA"], value["macro_F1"], value["TAP"], value["TM"],
            "NA" if value["S_sep"] is None else f"{value['S_sep']:.4f}", "NA" if value["S_rel"] is None else f"{value['S_rel']:.4f}"))
    report.extend(["", "## Neutral-utterance-clustered paired bootstrap (after − before)", ""])
    for name, boot in contrasts.items():
        report.append(f"### {name} (n_pairs={boot['n_pairs']}, clusters={boot['n_clusters']})")
        for key in ("TAA", "macro_F1", "TAP", "TM"):
            value = boot[key]
            report.append(f"- {key}: {value['after_minus_before']:+.4f}; 95% CI [{value['CI95'][0]:+.4f}, {value['CI95'][1]:+.4f}]; p(after≤before)={value['p_after_le_before']:.4g}")
        report.append("")
    report.append("## Direction alignment A_e (before = NN)")
    report.append("")
    for name, value in align.items():
        report.append(f"- {name}: macro A_e = {value['macro_A_e']}; per-class = {value['per_class']}")
    (run_dir / "E2V_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("synth", "e2v", "all"), default="all")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--cosyvoice-repo", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--flow-ckpt", required=True)
    parser.add_argument("--stage1-ckpt", required=True)
    parser.add_argument("--hift-ckpt", required=True)
    parser.add_argument("--qwen-pretrain-path", required=True)
    parser.add_argument("--esd-root", default="${PATHOS_DATA_ROOT}/cv3_esd_pilot")
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    parser.add_argument("--token-source", default="oracle", choices=("oracle", "lm_file"))
    parser.add_argument("--lm-token-file", default="")
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--seed-base", type=int, default=20260717)
    parser.add_argument("--e2v-model", default="iic/emotion2vec_plus_large")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260717)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_cases < 0 or args.n_boot <= 0:
        raise ValueError("max-cases must be nonnegative and n-boot positive")
    if args.token_source == "lm_file" and not args.lm_token_file:
        raise ValueError("--token-source lm_file requires --lm-token-file")
    args.lm_token_file = args.lm_token_file or None
    add_path(args.code_dir)
    add_path(args.cosyvoice_repo)
    add_path(os.path.join(args.cosyvoice_repo, "third_party", "Matcha-TTS"))
    lm_tokens = load_lm_tokens(args.lm_token_file) if args.token_source == "lm_file" else None
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_dir / "manifest.jsonl"
    if args.mode in ("synth", "all"):
        manifest = run_synthesis(args, run_dir, lm_tokens)
    if args.mode in ("e2v", "all"):
        if not manifest.is_file():
            raise FileNotFoundError(f"missing synthesis manifest: {manifest}")
        run_e2v(args, run_dir, manifest)
    print(f"[done] {run_dir}", flush=True)


if __name__ == "__main__":
    main()
