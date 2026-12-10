#!/usr/bin/env python3
"""E1 SER-based controllability metrics (layer-A of EVAL_PROTOCOL.md).

Computes, from a model runner's manifest + synthesized wavs:
  - E-SIM : emotion-embedding cosine similarity, synth(target) vs GT anchor of
            that affect (emotion2vec; optional second SER for cross-check).
  - SER classification accuracy : does an independent SER call the synth(target)
            clip the target affect? (uses emotion2vec scores).
  - Emotion probability shift matrix : edit affect v_src(neutral)->v_tgt,
            average SER prob mass moving toward v_tgt (diagonal pattern).

emotion2vec via funasr (confirmed working in this repo: aaau/scripts/p1_emotion2vec_iemocap.py,
model id iic/emotion2vec_plus_large). Run inside an env with funasr+torch (e.g. moshiv1).

GT anchors: ESD test recordings grouped by affect (from wav filename
esd_XXXX_<Affect>_..., or from --gt_dir). We average their emotion embeddings.

Usage:
  python e1_ser_metrics.py --manifest .../manifest.jsonl --wav_dir ... \
      --gt_dir ${PATHOS_DATA_ROOT}/cv3_esd_pilot/wavs/test \
      --out_dir .../analysis [--second_ser]
"""
import os, sys, json, argparse, glob, re
import numpy as np

AFFECTS = ["neutral", "happy", "sad", "angry", "surprise"]
# ESD filename affect token -> our label
ESD_MAP = {"Neutral": "neutral", "Happy": "happy", "Sad": "sad",
           "Angry": "angry", "Surprise": "surprise"}


def load_emotion2vec(model_id="iic/emotion2vec_plus_large"):
    from funasr import AutoModel
    print(f"[ser] loading {model_id}")
    return AutoModel(model=model_id, disable_update=True)


def embed(model, wav_path):
    """Return (embedding[np], scores[dict label->prob]) for one wav."""
    rec = model.generate(wav_path, granularity="utterance", extract_embedding=True)
    r = rec[0]
    emb = np.array(r.get("feats", r.get("embedding")), dtype=np.float32).reshape(-1)
    labels = r.get("labels", []); scores = r.get("scores", [])
    prob = {}
    for lab, sc in zip(labels, scores):
        # labels look like "生气/angry" or "angry"; normalize to english tail
        key = lab.split("/")[-1].strip().lower()
        prob[key] = float(sc)
    return emb, prob


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def build_gt_anchors(model, gt_dir, per_affect=20, seed=0):
    """Average emotion embedding per affect from ESD GT recordings."""
    rng = np.random.default_rng(seed)
    anchors = {}
    for aff_token, aff in ESD_MAP.items():
        files = glob.glob(os.path.join(gt_dir, f"*_{aff_token}_*.wav"))
        if not files:
            continue
        rng.shuffle(files)
        embs = []
        for f in files[:per_affect]:
            try:
                e, _ = embed(model, f)
                embs.append(e)
            except Exception:
                pass
        if embs:
            anchors[aff] = np.mean(np.stack(embs), axis=0)
    print(f"[ser] GT anchors built for: {sorted(anchors)}")
    return anchors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav_dir", required=True)
    ap.add_argument("--gt_dir", default="${PATHOS_DATA_ROOT}/cv3_esd_pilot/wavs/test")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_id", default="iic/emotion2vec_plus_large")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model = load_emotion2vec(args.model_id)
    anchors = build_gt_anchors(model, args.gt_dir)

    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    # cache embeddings + probs per (case, condition)
    by_case = {}
    esim_tgt, esim_sh, acc_hit, acc_tot = [], [], 0, 0
    shift = {a: {b: [] for b in AFFECTS} for a in AFFECTS}  # src->tgt prob of tgt
    for i, r in enumerate(rows):
        wp = os.path.join(args.wav_dir, r["wav"])
        if not os.path.exists(wp):
            continue
        try:
            emb, prob = embed(model, wp)
        except Exception as e:
            print(f"[ser][warn] {r['wav']}: {e}"); continue
        cond, aff = r["condition"], r.get("affect", "neutral")
        by_case.setdefault(r["case_id"], {})[cond] = {"emb": emb, "prob": prob, "affect": aff}
        # E-SIM + accuracy only on target condition
        if cond == "target" and aff in anchors:
            esim_tgt.append(cos(emb, anchors[aff]))
            if prob:
                pred = max(prob, key=prob.get)
                acc_tot += 1
                if pred == aff:
                    acc_hit += 1
        if (i + 1) % 50 == 0:
            print(f"[ser] {i+1}/{len(rows)}")

    # E-SIM control: shuffle clip vs the TARGET affect anchor (should be lower
    # than target-vs-target if the model truly follows the instruction).
    for cid, conds in by_case.items():
        if "target" in conds and "shuffle" in conds:
            tgt = conds["target"]["affect"]
            if tgt in anchors:
                esim_sh.append(cos(conds["shuffle"]["emb"], anchors[tgt]))

    # probability shift matrix: for each case, neutral -> target
    for cid, conds in by_case.items():
        if "neutral" in conds and "target" in conds:
            tgt = conds["target"]["affect"]
            p0 = conds["neutral"]["prob"].get(tgt, 0.0)
            p1 = conds["target"]["prob"].get(tgt, 0.0)
            shift["neutral"][tgt].append(p1 - p0)
    shift_mat = {a: {b: (float(np.mean(v)) if v else None) for b, v in row.items()}
                 for a, row in shift.items()}

    esim_t = float(np.nanmean(esim_tgt)) if esim_tgt else None
    esim_s = float(np.nanmean(esim_sh)) if esim_sh else None
    out = {
        "model_id": args.model_id,
        "E_SIM_target_vs_GTtarget": esim_t,   # synth(target) vs GT anchor of target affect
        "E_SIM_shuffle_vs_GTtarget": esim_s,  # control: synth(shuffle) vs same GT anchor
        "E_SIM_gap": (esim_t - esim_s) if (esim_t is not None and esim_s is not None) else None,
        "E_SIM_n": len(esim_tgt),
        "SER_accuracy": (acc_hit / acc_tot) if acc_tot else None,
        "SER_acc_chance": round(1.0 / max(1, len([a for a in AFFECTS if a != "neutral"])), 3),
        "SER_acc_n": acc_tot,
        "prob_shift_neutral_to_target": shift_mat["neutral"],
    }
    json.dump(out, open(os.path.join(args.out_dir, "ser_metrics.json"), "w"), indent=2, ensure_ascii=False)
    print(f"[ser] DONE  E-SIM target={esim_t} shuffle={esim_s} gap={out['E_SIM_gap']}")
    print(f"           SER_acc={out['SER_accuracy']} (chance={out['SER_acc_chance']}, n={acc_tot})")
    print(f"  -> {args.out_dir}/ser_metrics.json")
    print("  (E_SIM_gap~0 + near-chance SER_acc + near-zero prob shift => not following instruction)")


if __name__ == "__main__":
    main()
