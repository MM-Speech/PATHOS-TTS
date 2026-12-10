#!/usr/bin/env python3
"""p8_compute_f0_delta.py — P8 Step 3: 计算 target vs neutral 的 F0 差（① + ②）。

对每条 gate-pass 样本，抽 neutral_synth 与 target_synth 的 F0，算相对差：
  ① chain 文本用的离散 bucket:
       pitch_dir : f0_mean(target)-f0_mean(neutral) -> 偏高/持平/偏低
       f0_dyn    : f0_std(target)/f0_std(neutral)   -> 大/中/小
  ② F0 辅助 loss 用的连续监督:
       gt_f0_delta : utt 级 [d_f0_mean, d_f0_std, d_f0_range]（z-score 前的原始差，训练侧再标准化）
     （逐帧版本需对齐，utt 级先行；后续可扩展逐帧）

输出:
  p8_f0_delta.jsonl  : {utt, pitch_dir, f0_dyn, gt_f0_delta:[3], f0_mean_n/t, f0_std_n/t, f0_range_n/t}

F0 抽取用 librosa.pyin（与 e1_analyze.py 口径一致）。多机多卡 rank 分片（纯 CPU 也可）。

env: cosyvoice3 或任何有 librosa 的 env。

用法:
  python3 p8_compute_f0_delta.py \
    --gate-pass /path/p8_data/p8_gate_pass.jsonl \
    --out-dir /path/p8_data \
    --global-rank 0 --world-size 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def extract_f0(wav_path: str, sr_target: int = 24000):
    """返回 (f0_mean, f0_std, f0_range) —— 只统计 voiced 帧。抽不到返回 None。"""
    import librosa
    try:
        y, sr = librosa.load(wav_path, sr=sr_target)
        if y.size < sr_target // 10:
            return None
        f0, vflag, vprob = librosa.pyin(
            y, sr=sr, fmin=float(librosa.note_to_hz("C2")),
            fmax=float(librosa.note_to_hz("C7")), frame_length=2048)
        f0v = f0[~np.isnan(f0)]
        if f0v.size < 3:
            return None
        return float(np.mean(f0v)), float(np.std(f0v)), float(np.ptp(f0v))
    except Exception as e:
        print(f"[p8-f0] WARN {wav_path}: {e}", flush=True)
        return None


def bucket_pitch_dir(d_mean: float, thr: float = 8.0) -> str:
    if d_mean > thr:
        return "偏高"
    if d_mean < -thr:
        return "偏低"
    return "持平"


def bucket_f0_dyn(std_t: float, std_n: float) -> str:
    ratio = std_t / max(std_n, 1e-6)
    if ratio > 1.3:
        return "大"
    if ratio < 0.77:
        return "小"
    return "中"


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                if d.get("utt"):
                    done.add(d["utt"])
            except Exception:
                pass
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-pass", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--global-rank", type=int, default=int(os.environ.get("P8_GLOBAL_RANK", "0")))
    ap.add_argument("--world-size", type=int, default=int(os.environ.get("P8_WORLD_SIZE", "1")))
    ap.add_argument("--pitch-thr", type=float, default=8.0, help="pitch_dir bucket 阈值(Hz)")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"p8_f0_delta_r{args.global_rank}.jsonl"
    done = load_done(out_jsonl)

    rows = []
    with open(args.gate_pass, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if args.world_size > 1 and (line_no % args.world_size) != args.global_rank:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d["utt"] in done:
                continue
            rows.append(d)
    print(f"[p8-f0] rank={args.global_rank}/{args.world_size} todo={len(rows)}", flush=True)
    if not rows:
        print("[p8-f0] nothing to do", flush=True)
        return 0

    fout = out_jsonl.open("a", encoding="utf-8")
    ok = fail = 0
    t0 = time.time()
    for i, d in enumerate(rows, 1):
        utt = d["utt"]
        f0n = extract_f0(d["neutral_synth_path"])
        f0t = extract_f0(d["target_synth_path"])
        if f0n is None or f0t is None:
            fail += 1
            fout.write(json.dumps({"utt": utt, "status": "fail"}, ensure_ascii=False) + "\n")
            fout.flush()
            continue
        mean_n, std_n, range_n = f0n
        mean_t, std_t, range_t = f0t
        d_mean = mean_t - mean_n
        d_std = std_t - std_n
        d_range = range_t - range_n
        rec = {
            "utt": utt,
            "pitch_dir": bucket_pitch_dir(d_mean, args.pitch_thr),   # ①
            "f0_dyn": bucket_f0_dyn(std_t, std_n),                    # ①
            "gt_f0_delta": [round(d_mean, 4), round(d_std, 4), round(d_range, 4)],  # ②
            "f0_mean_n": round(mean_n, 2), "f0_mean_t": round(mean_t, 2),
            "f0_std_n": round(std_n, 2), "f0_std_t": round(std_t, 2),
            "f0_range_n": round(range_n, 2), "f0_range_t": round(range_t, 2),
            "status": "ok", "ts": int(time.time()),
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        ok += 1
        if i % args.log_every == 0:
            rate = round(ok / max(time.time() - t0, 1e-6), 2)
            print(f"[p8-f0] rank={args.global_rank} {i}/{len(rows)} ok={ok} fail={fail} rate={rate}/s", flush=True)
    fout.close()
    print(f"[p8-f0] DONE rank={args.global_rank} ok={ok} fail={fail} -> {out_jsonl}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
