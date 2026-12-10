#!/usr/bin/env python3
"""p8_e2v_gate.py — P8 Step 2: neutral synth 去情感硬 gate（P8 头号红线）。

对每条 neutral synth wav 做 emotion2vec 复打分，判断它是否真"去情感"。
不过关的样本剔除，不进训练集 —— 保证 token/emb 是真中性骨架，chain 才是唯一情感源。

gate 判据（同时满足才 pass）:
  1. neutral_synth 的 target_prob 比 target_synth 低 >= --min-target-drop（默认0.3）
     （即：换成中性指令后，目标情感的置信度确实显著掉下来）
  2. 或者 neutral_synth 的 top-label == neutral（更强，可选 --require-neutral-top）

输入:
  - p8_replaced.jsonl（含 target_synth_path / synth_target_prob / target_e2v_label）
  - neutral_synth/ 下的 wav（合并各 rank 的 neutral_synth_r*.jsonl 得 neutral 路径）

输出:
  - p8_gate_scored.jsonl  : 每条 neutral/target 的 e2v 分（全量，可续跑）
  - p8_gate_pass.jsonl    : 通过 gate 的样本（进训练）
  - p8_gate_report.json   : 通过率、分布统计

env: moshiv1（funasr emotion2vec），与 cosyvoice3 互斥。单卡即可（e2v CPU/GPU 都行）。

用法:
  CUDA_VISIBLE_DEVICES=0 python3 p8_e2v_gate.py \
    --replaced-jsonl /path/p8_replaced.jsonl \
    --neutral-dir /path/p8_data/neutral_synth \
    --out-dir /path/p8_data \
    --e2v-model /path/emotion2vec_model \
    --min-target-drop 0.3
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_OMNI_BIN = "${PATHOS_OMNI_BIN}"
if _OMNI_BIN not in sys.path:
    sys.path.insert(0, _OMNI_BIN)
# 复用 stage_c_score 的 norm_label / score_one
from stage_c_score import norm_label, score_one  # type: ignore


def load_neutral_paths(neutral_dir: Path) -> dict:
    """合并各 rank neutral_synth_r*.jsonl -> {utt: neutral_synth_path}。"""
    m = {}
    for jp in sorted(glob.glob(str(neutral_dir / "neutral_synth_r*.jsonl"))):
        with open(jp, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("status") == "ok" and d.get("utt"):
                    p = d.get("neutral_synth_path") or str(neutral_dir / f"{d['utt']}.wav")
                    if os.path.exists(p):
                        m[d["utt"]] = d
    return m


def load_scored(path: Path) -> set:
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


def build_e2v(model_dir: str, device: str = "cuda:0"):
    # 与 stage_c_score.py 一致（保证 gate 与当初 replaced 判定同口径）
    from funasr import AutoModel  # type: ignore
    print(f"[p8-gate] loading emotion2vec {model_dir} on {device} ...", flush=True)
    m = AutoModel(model=model_dir, disable_update=True, device=device)
    print("[p8-gate] e2v loaded", flush=True)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replaced-jsonl", required=True)
    ap.add_argument("--neutral-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--e2v-model", required=True, help="emotion2vec model dir/name")
    ap.add_argument("--min-target-drop", type=float, default=0.3,
                    help="neutral 相对 target 的 target_prob 至少下降这么多才 pass")
    ap.add_argument("--require-neutral-top", action="store_true",
                    help="额外要求 neutral_synth 的 e2v top-label == neutral")
    ap.add_argument("--global-rank", type=int, default=int(os.environ.get("P8_GLOBAL_RANK", "0")))
    ap.add_argument("--world-size", type=int, default=int(os.environ.get("P8_WORLD_SIZE", "1")))
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    neutral_dir = Path(args.neutral_dir)
    neutral_map = load_neutral_paths(neutral_dir)
    print(f"[p8-gate] neutral synth available = {len(neutral_map)}", flush=True)

    # 读 replaced（拿 target_synth_path / synth_target_prob / target_e2v_label）
    replaced = {}
    with open(args.replaced_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                replaced[d["utt"]] = d
            except Exception:
                pass

    scored_jsonl = out_dir / f"p8_gate_scored_r{args.global_rank}.jsonl"
    done = load_scored(scored_jsonl)

    # rank 分片
    utts = [u for u in neutral_map if u in replaced]
    utts.sort()
    if args.world_size > 1:
        utts = [u for i, u in enumerate(utts) if (i % args.world_size) == args.global_rank]
    utts = [u for u in utts if u not in done]
    print(f"[p8-gate] rank={args.global_rank}/{args.world_size} todo={len(utts)}", flush=True)

    if not utts:
        print("[p8-gate] nothing to do (rank)", flush=True)
        return 0

    e2v = build_e2v(args.e2v_model, device=os.environ.get("P8_E2V_DEVICE", "cuda:0"))
    fout = scored_jsonl.open("a", encoding="utf-8")
    n = 0
    t0 = time.time()
    for u in utts:
        nrec = neutral_map[u]
        rrec = replaced[u]
        neutral_wav = nrec["neutral_synth_path"]
        target_e2v = str(rrec.get("target_e2v_label", "")).strip().lower()
        target_norm = norm_label(target_e2v) if target_e2v else ""
        synth_target_prob = float(rrec.get("synth_target_prob", 0.0) or 0.0)

        sc = score_one(e2v, neutral_wav)
        neutral_top = sc.get("label", "error")
        neutral_prob_dict = sc.get("prob", {})
        neutral_target_prob = float(neutral_prob_dict.get(target_norm, 0.0)) if target_norm else 0.0
        neutral_neutral_prob = float(sc.get("neutral_prob", 0.0))

        # gate 判据
        target_drop = synth_target_prob - neutral_target_prob
        cond_drop = target_drop >= args.min_target_drop
        cond_top = (neutral_top == "neutral") if args.require_neutral_top else True
        gate_pass = (sc.get("label") != "error") and cond_drop and cond_top

        fout.write(json.dumps({
            "utt": u,
            "neutral_synth_path": neutral_wav,
            "target_synth_path": rrec.get("target_synth_path", ""),
            "target_e2v_label": target_e2v,
            "target_norm": target_norm,
            "synth_target_prob": round(synth_target_prob, 4),
            "neutral_target_prob": round(neutral_target_prob, 4),
            "target_drop": round(target_drop, 4),
            "neutral_top_label": neutral_top,
            "neutral_neutral_prob": round(neutral_neutral_prob, 4),
            "gate_pass": bool(gate_pass),
            "ts": int(time.time()),
        }, ensure_ascii=False) + "\n")
        fout.flush()
        n += 1
        if n % args.log_every == 0:
            rate = round(n / max(time.time() - t0, 1e-6), 2)
            print(f"[p8-gate] rank={args.global_rank} {n}/{len(utts)} rate={rate}/s", flush=True)
    fout.close()
    print(f"[p8-gate] rank={args.global_rank} scored {n} -> {scored_jsonl}", flush=True)
    print("[p8-gate] NOTE: 所有 rank 跑完后，用 --merge 汇总 pass 集与 report", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
