#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7 Stage1: learn neutral_spk_embedding + e2v_tag -> target_spk_embedding.

This is a cheap feasibility probe. It does not touch Flow yet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Must exactly match `cosyvoice.dataset.processor.E2V_CLASS_VOCAB`, because
# the resulting checkpoint is warm-started inside Flow using its class ids.
LABELS = ["neutral", "happy", "sad", "angry", "surprised", "fearful", "disgusted"]
LABEL_TO_ID = {x: i for i, x in enumerate(LABELS)}
LABEL_CANON = {"surprise": "surprised", "unknown": "disgusted", "other": "disgusted"}


class SpkEmotionWarp(nn.Module):
    def __init__(self, n_labels: int, emb_dim: int = 192, tag_dim: int = 32, hidden_dim: int = 384):
        super().__init__()
        self.tag = nn.Embedding(n_labels, tag_dim)
        self.net = nn.Sequential(
            nn.Linear(emb_dim + tag_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, neutral_emb: torch.Tensor, label_id: torch.Tensor) -> torch.Tensor:
        x = F.normalize(neutral_emb, dim=-1)
        z = torch.cat([x, self.tag(label_id)], dim=-1)
        delta = self.net(z)
        return F.normalize(x + delta, dim=-1)


class SpkEmotionWarpDeep(nn.Module):
    """Higher-capacity P7 warp variant for ESD overfit / near-lossless recon.

    Same I/O contract as ``SpkEmotionWarp`` (input: neutral CAM++ 192-d emb +
    label id; output: L2-normalized warped emb in the *same* 192-d space via a
    residual `normalize(x + delta)`), so it is a drop-in for Flow's
    ``_apply_p7_spk_warp``. The extra pre-norm residual MLP blocks give the
    capacity to *memorize* the per-pair target on a small corpus like ESD, which
    the shallow 2-layer ``SpkEmotionWarp`` cannot (it collapses to a per-label
    mean shift). The last projection is zero-init so the network starts as the
    identity map (returns the normalized neutral emb).

    NOTE: this is intentionally a NEW class. The legacy ``SpkEmotionWarp`` is
    left byte-for-byte unchanged because Flow warm-starts from it and existing
    Stage1 checkpoints depend on its exact state_dict keys.
    """

    def __init__(self, n_labels: int, emb_dim: int = 192, tag_dim: int = 64,
                 hidden_dim: int = 1024, n_blocks: int = 4, dropout: float = 0.0):
        super().__init__()
        self.n_labels = int(n_labels)
        self.emb_dim = int(emb_dim)
        self.tag = nn.Embedding(n_labels, tag_dim)
        self.in_proj = nn.Linear(emb_dim + tag_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        for _ in range(int(n_blocks)):
            self.blocks.append(nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(hidden_dim, hidden_dim),
            ))
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, emb_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, neutral_emb: torch.Tensor, label_id: torch.Tensor) -> torch.Tensor:
        x = F.normalize(neutral_emb, dim=-1)
        ids = torch.clamp(label_id.long(), min=0, max=self.n_labels - 1)
        h = F.silu(self.in_proj(torch.cat([x, self.tag(ids)], dim=-1)))
        for blk in self.blocks:
            h = h + blk(h)
        delta = self.out(self.out_norm(h))
        return F.normalize(x + delta, dim=-1)


class SpkEmotionWarpD1(nn.Module):
    """D1 子空间解耦 warp（docs/D1_WARP_DESIGN.md v0.2.0 拍板）。

    与 SpkEmotionWarpDeep 同 I/O contract（normalize(x + delta)，drop-in），但 delta
    被结构性地限制在 k 维 affect 子空间 span(P_aff) 内：identity 正交补方向的位移
    数学上为零——identity 保持由结构硬约束保证（等价于 lambda_id -> inf），而非靠 soft loss。

    - P_aff: (emb_dim, k) 可学习 affect 子空间基，训练前由 target-neutral 差分 PCA
      初始化，训练中用 ||P_aff^T P_aff - I||_F^2 弱正交正则维持列正交。
    - MLP 条件化：h = MLP([P_aff^T x, tag_emb(e)]) -> k 维 affect 位移 da。
    - delta = P_aff @ da，x_warp = normalize(x + delta)。
    最后一层 zero-init -> 起步恒等映射。neutral->neutral 恒等正则由 trainer 加。
    """

    def __init__(self, n_labels: int, emb_dim: int = 192, k: int = 32, tag_dim: int = 64,
                 hidden_dim: int = 1024, n_blocks: int = 4, dropout: float = 0.0):
        super().__init__()
        self.n_labels = int(n_labels)
        self.emb_dim = int(emb_dim)
        self.k = int(k)
        self.tag = nn.Embedding(n_labels, tag_dim)
        self.P_aff = nn.Parameter(torch.zeros(emb_dim, self.k))  # PCA init 由 trainer 注入
        self.in_proj = nn.Linear(self.k + tag_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        for _ in range(int(n_blocks)):
            self.blocks.append(nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(hidden_dim, hidden_dim),
            ))
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, self.k)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, neutral_emb: torch.Tensor, label_id: torch.Tensor) -> torch.Tensor:
        x = F.normalize(neutral_emb, dim=-1)
        ids = torch.clamp(label_id.long(), min=0, max=self.n_labels - 1)
        a = x @ self.P_aff                                       # affect 子空间坐标 (B, k)
        h = F.silu(self.in_proj(torch.cat([a, self.tag(ids)], dim=-1)))
        for blk in self.blocks:
            h = h + blk(h)
        da = self.out(self.out_norm(h))                          # (B, k)
        delta = da @ self.P_aff.T                                # 位移严格落在 span(P_aff)
        return F.normalize(x + delta, dim=-1)


def stable_dev(utt: str, dev_mod: int) -> bool:
    h = int(hashlib.md5(utt.encode("utf-8")).hexdigest()[:8], 16)
    return (h % dev_mod) == 0


def group_of(utt: str) -> str:
    """session/group id：去掉 utt 末尾 _W<digits> 话语序号
    （ZH_B00012_S07787_W000000 -> ZH_B00012_S07787）。用于 session-disjoint 切分，
    防止同 session 多 utt 跨 train/dev 泄漏。"""
    m = re.match(r"^(.*)_W\d+$", utt)
    return m.group(1) if m else utt


def load_manifest(path: str) -> dict[str, str]:
    m = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            utt = d.get("utt")
            lab = str(d.get("target_e2v_label") or d.get("target_affect_en") or "unknown").strip().lower()
            lab = LABEL_CANON.get(lab, lab)
            if lab not in LABEL_TO_ID:
                lab = "disgusted"
            if utt:
                m[utt] = lab
    return m


def to_tensor_map(d: dict) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in d.items():
        out[k] = torch.as_tensor(v, dtype=torch.float32)
    return out


def build_dataset(args):
    neutral = to_tensor_map(torch.load(args.neutral_spk, map_location="cpu", weights_only=False))
    target = to_tensor_map(torch.load(args.target_spk, map_location="cpu", weights_only=False))
    label_map = load_manifest(args.manifest)
    rows = []
    for utt, lab in label_map.items():
        if utt in neutral and utt in target:
            rows.append((utt, neutral[utt], target[utt], LABEL_TO_ID[lab], lab))
    if not rows:
        raise RuntimeError("empty dataset")
    return rows


def pack(rows):
    utts = [r[0] for r in rows]
    x = torch.stack([r[1] for r in rows], dim=0)
    y = torch.stack([r[2] for r in rows], dim=0)
    lab = torch.tensor([r[3] for r in rows], dtype=torch.long)
    lab_name = [r[4] for r in rows]
    return utts, F.normalize(x, dim=-1), F.normalize(y, dim=-1), lab, lab_name


def cluster_bootstrap_mean_ci(values: torch.Tensor, groups: list[str], n_boot: int = 2000,
                              seed: int = 20260731) -> dict:
    """按 session/source group 有放回重采样，返回 utterance 加权均值的 cluster-bootstrap CI。

    每次抽 group 后仍按该 group 的 utterance 数加权，估计对象与原始 utterance-level mean 一致；
    只把独立重采样单位改为 group，避免把同 session 的 utterance 当独立样本。
    """
    v = values.detach().cpu().double().flatten()
    if v.numel() != len(groups):
        raise ValueError(f"bootstrap values/groups mismatch: {v.numel()} vs {len(groups)}")
    group_to_idx = {}
    gid = []
    for g in groups:
        if g not in group_to_idx:
            group_to_idx[g] = len(group_to_idx)
        gid.append(group_to_idx[g])
    n_group = len(group_to_idx)
    if n_group < 2 or n_boot <= 0:
        point = float(v.mean())
        return {"mean": point, "ci_low": point, "ci_high": point,
                "n_groups": n_group, "n_boot": int(max(n_boot, 0))}

    gid_t = torch.tensor(gid, dtype=torch.long)
    sums = torch.zeros(n_group, dtype=torch.float64)
    counts = torch.zeros(n_group, dtype=torch.float64)
    sums.scatter_add_(0, gid_t, v)
    counts.scatter_add_(0, gid_t, torch.ones_like(v))

    gen = torch.Generator().manual_seed(int(seed))
    boot_means = []
    chunk = 128  # 限制大 dev 上 draw 矩阵内存
    for start in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - start)
        draw = torch.randint(0, n_group, (nb, n_group), generator=gen)
        boot_means.append(sums[draw].sum(1) / counts[draw].sum(1).clamp_min(1.0))
    boot = torch.cat(boot_means)
    q = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=boot.dtype))
    return {"mean": float(v.mean()), "ci_low": float(q[0]), "ci_high": float(q[1]),
            "n_groups": n_group, "n_boot": int(n_boot)}


@torch.no_grad()
def evaluate(model, x, y, lab, lab_name, train_mean_delta=None, batch_size=4096,
             groups=None, bootstrap_iters: int = 0, bootstrap_seed: int = 20260731):
    model.eval()
    preds = []
    for s in range(0, x.size(0), batch_size):
        preds.append(model(x[s:s+batch_size], lab[s:s+batch_size]).cpu())
    pred = torch.cat(preds, dim=0)
    base_cos = F.cosine_similarity(x, y, dim=-1)
    warp_cos = F.cosine_similarity(pred, y, dim=-1)
    gain = warp_cos - base_cos
    ident_cos = F.cosine_similarity(pred, x, dim=-1)
    out = {
        "n": int(x.size(0)),
        "baseline_cos_mean": float(base_cos.mean()),
        "warped_cos_mean": float(warp_cos.mean()),
        "gain_mean": float(gain.mean()),
        "gain_p50": float(gain.median()),
        "ident_cos_mean": float(ident_cos.mean()),
    }
    mean_cos = None
    if train_mean_delta is not None:
        mean_pred = F.normalize(x + train_mean_delta[lab], dim=-1)
        mean_cos = F.cosine_similarity(mean_pred, y, dim=-1)
        out["label_mean_delta_cos_mean"] = float(mean_cos.mean())
        out["mlp_minus_label_mean"] = float((warp_cos - mean_cos).mean())

    if groups is not None and bootstrap_iters > 0:
        ci = {
            "gain": cluster_bootstrap_mean_ci(gain, groups, bootstrap_iters, bootstrap_seed),
            "ident_cos": cluster_bootstrap_mean_ci(ident_cos, groups, bootstrap_iters, bootstrap_seed + 1),
        }
        if mean_cos is not None:
            ci["mlp_minus_label_mean"] = cluster_bootstrap_mean_ci(
                warp_cos - mean_cos, groups, bootstrap_iters, bootstrap_seed + 2)
        out["cluster_bootstrap"] = ci

    per = {}
    for label_i, name in enumerate(LABELS):
        idx = torch.nonzero(lab == label_i, as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        item = {
            "n": int(idx.numel()),
            "baseline_cos": float(base_cos[idx].mean()),
            "warped_cos": float(warp_cos[idx].mean()),
            "gain": float(gain[idx].mean()),
        }
        if groups is not None and bootstrap_iters > 0:
            subgroups = [groups[int(i)] for i in idx.tolist()]
            item["gain_cluster_bootstrap"] = cluster_bootstrap_mean_ci(
                gain[idx], subgroups, bootstrap_iters, bootstrap_seed + 100 + label_i)
        per[name] = item
    out["per_label"] = per
    return out


def compute_raw_delta(model, x, lab, batch_size: int = 8192):
    """取 normalize 前的位移 delta（即 x_unnorm_pred - normalize(x)）。

    用途：alpha-scaled 等 identity 对照。任何"新架构优于基线"的主张都必须在**相同
    identity 水平**下比较，否则会把单纯的步长（||delta||）差异误读为架构优势。
    实测教训见 SPK/exp/explore/stage1_geometry_audit/README.md §2：
    D1(k=32) 的 identity 优势可被 D0 乘 alpha=0.83 完全复制且反超 0.0065 gain。
    """
    model.eval()
    n_lab = getattr(model, "n_labels", len(LABELS))
    outs = []
    with torch.no_grad():
        for s in range(0, x.size(0), batch_size):
            xn = F.normalize(x[s:s + batch_size], dim=-1)
            ids = torch.clamp(lab[s:s + batch_size].long(), min=0, max=n_lab - 1)
            if isinstance(model, SpkEmotionWarpD1):
                h = F.silu(model.in_proj(torch.cat([xn @ model.P_aff, model.tag(ids)], dim=-1)))
                for blk in model.blocks:
                    h = h + blk(h)
                outs.append(model.out(model.out_norm(h)) @ model.P_aff.T)
            elif isinstance(model, SpkEmotionWarpDeep):
                h = F.silu(model.in_proj(torch.cat([xn, model.tag(ids)], dim=-1)))
                for blk in model.blocks:
                    h = h + blk(h)
                outs.append(model.out(model.out_norm(h)))
            else:  # legacy shallow SpkEmotionWarp
                outs.append(model.net(torch.cat([xn, model.tag(ids)], dim=-1)))
    return torch.cat(outs)


@torch.no_grad()
def _warp_batched(model, x, lab, batch_size: int = 4096):
    model.eval()
    outs = []
    for s in range(0, x.size(0), batch_size):
        outs.append(model(x[s:s + batch_size], lab[s:s + batch_size]))
    return torch.cat(outs)


@torch.no_grad()
def alpha_identity_curve(model, x, y, lab, alphas=None):
    """delta 按 alpha 缩放后的 (gain, identity) 轨迹，供跨 run 等 identity 插值对照。"""
    if alphas is None:
        alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5]
    xn = F.normalize(x, dim=-1)
    base = F.cosine_similarity(xn, y, dim=-1)
    delta = compute_raw_delta(model, x, lab)
    curve = []
    for a in alphas:
        pred = F.normalize(xn + float(a) * delta, dim=-1)
        curve.append({
            "alpha": float(a),
            "gain": float((F.cosine_similarity(pred, y, dim=-1) - base).mean()),
            "ident": float(F.cosine_similarity(pred, xn, dim=-1).mean()),
        })
    return curve


@torch.no_grad()
def label_specificity(model, x, y, lab, n_shuffle: int = 5, seed: int = 20260801):
    """把 gain 拆成 label-specific 与 label-independent(domain) 两部分。

    总 gain 中含 synth->real 的 label-independent domain 修正（b02/b04 实测占 33-47%）。
    论文只应主张 gain_label_specific = gain(true) - gain(shuffled)。
    """
    xn = F.normalize(x, dim=-1)
    base = F.cosine_similarity(xn, y, dim=-1)
    g_true = float((F.cosine_similarity(_warp_batched(model, x, lab), y, dim=-1) - base).mean())
    gen = torch.Generator().manual_seed(int(seed))
    runs = []
    for _ in range(int(n_shuffle)):
        perm = torch.randperm(lab.size(0), generator=gen)
        runs.append(float((F.cosine_similarity(
            _warp_batched(model, x, lab[perm]), y, dim=-1) - base).mean()))
    g_shuf = sum(runs) / len(runs)
    return {
        "gain_true": g_true,
        "gain_shuffled_mean": g_shuf,
        "gain_shuffled_runs": runs,
        "gain_label_specific": g_true - g_shuf,
        "shuffled_retain_frac": (g_shuf / g_true) if abs(g_true) > 1e-12 else float("nan"),
    }


def write_report(path: Path, report: dict):
    dev = report["dev"]
    boot = dev.get("cluster_bootstrap", {})

    def ci_text(name: str) -> str:
        d = boot.get(name)
        if not d:
            return "n/a"
        return f"[{d['ci_low']:.6f}, {d['ci_high']:.6f}] (groups={d['n_groups']}, B={d['n_boot']})"

    lines = [
        "# P7 Stage1 Spk Emotion Warp Report",
        "",
        f"- run_id: `{report['run_id']}`",
        f"- arch: `{report['args']['arch']}`; seed: `{report['args']['seed']}`",
        f"- n_train: {report['n_train']}",
        f"- n_dev: {report['n_dev']} (groups={report.get('n_dev_groups', 'n/a')})",
        f"- best_epoch: {report.get('best_epoch', 'n/a')}; stopped_early: {report.get('stopped_early', False)}",
        "",
        "## Dev metrics",
        "",
        f"- baseline_cos: {dev['baseline_cos_mean']:.6f}",
        f"- warped_cos: {dev['warped_cos_mean']:.6f}",
        f"- gain: {dev['gain_mean']:.6f}; cluster 95% CI: {ci_text('gain')}",
        f"- identity_proxy_cos: {dev.get('ident_cos_mean', float('nan')):.6f}; cluster 95% CI: {ci_text('ident_cos')}",
        f"- label_mean_delta_cos: {dev.get('label_mean_delta_cos_mean', float('nan')):.6f}",
        f"- mlp_minus_label_mean: {dev.get('mlp_minus_label_mean', float('nan')):.6f}; cluster 95% CI: {ci_text('mlp_minus_label_mean')}",
        "",
        "## gain 分离（label-specific vs domain）",
        "",
    ]
    _ls = report.get("dev_label_specificity") or {}
    if _ls:
        lines += [
            f"- gain_true: {_ls.get('gain_true', float('nan')):.6f}",
            f"- gain_shuffled(label 打乱均值): {_ls.get('gain_shuffled_mean', float('nan')):.6f}",
            f"- **gain_label_specific: {_ls.get('gain_label_specific', float('nan')):.6f}**（论文只应主张这一项）",
            f"- label-independent domain 残留占比: {100*_ls.get('shuffled_retain_frac', float('nan')):.1f}%",
        ]
    else:
        lines.append("- n/a（旧版 run）")
    lines += [
        "",
        "## alpha-identity 轨迹（等 identity 对照用）",
        "",
        "| alpha | gain | ident |",
        "|---:|---:|---:|",
    ]
    for _c in (report.get("dev_alpha_curve") or []):
        lines.append(f"| {_c['alpha']:.2f} | {_c['gain']:.6f} | {_c['ident']:.6f} |")
    lines += [
        "",
        "## Per-label dev",
        "",
        "| label | n | baseline_cos | warped_cos | gain | gain cluster 95% CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lab, m in dev["per_label"].items():
        c = m.get("gain_cluster_bootstrap", {})
        ci = f"[{c['ci_low']:.6f}, {c['ci_high']:.6f}]" if c else "n/a"
        lines.append(
            f"| {lab} | {m['n']} | {m['baseline_cos']:.6f} | {m['warped_cos']:.6f} | {m['gain']:.6f} | {ci} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="${PATHOS_DATA_ROOT}/stage_c/p8_manifest.jsonl")
    ap.add_argument("--neutral-spk", default="${PATHOS_DATA_ROOT}/stage_c/data_dir/neutral/spk2embedding.pt")
    ap.add_argument("--target-spk", default="${PATHOS_DATA_ROOT}/stage_c/data_dir/target/spk2embedding.pt")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden-dim", type=int, default=384)
    ap.add_argument("--tag-dim", type=int, default=32)
    ap.add_argument("--dev-mod", type=int, default=10)
    ap.add_argument("--dev-by", choices=["utt", "session"], default="utt",
                    help="dev 切分粒度；session=session-disjoint（防同 session 泄漏，论文泛化用），utt=旧行为")
    ap.add_argument("--seed", type=int, default=20260716)
    ap.add_argument("--arch", choices=["shallow", "deep", "d1"], default="shallow",
                    help="warp 网络结构；论文 mainline 用 deep（SpkEmotionWarpDeep, 1024/64/4block）；d1=子空间解耦（D1_WARP_DESIGN）")
    ap.add_argument("--n-blocks", type=int, default=4, help="deep/d1 残差块数（仅 arch=deep/d1 生效）")
    ap.add_argument("--k", type=int, default=32, help="D1 affect 子空间维数（仅 arch=d1 生效；预筛横扫 16/32/64）")
    ap.add_argument("--lambda-orth", type=float, default=0.1, help="D1 正交正则 ||P_aff^T P_aff - I||_F^2 权重")
    ap.add_argument("--lambda-nn", type=float, default=0.1, help="D1 neutral->neutral 恒等正则权重")
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="线性 lr warmup 的 optimizer 步数；0=不启用（默认，保 b01/浅层兼容）")
    ap.add_argument("--eval-every", type=int, default=10, help="每多少 epoch 评估一次 dev")
    ap.add_argument("--patience-evals", type=int, default=0,
                    help="连续多少次 dev 无提升后 early stop；0=禁用（保历史兼容）")
    ap.add_argument("--min-delta", type=float, default=1e-5, help="dev gain 计为提升所需的最小增量")
    ap.add_argument("--bootstrap-iters", type=int, default=2000,
                    help="最终 dev 的 session-cluster bootstrap 次数；0=禁用")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("P7_TORCH_THREADS", "4")))

    default_run_id = time.strftime("stage1_%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir or f"outputs/runs/{default_run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = out_dir.name

    rows = build_dataset(args)
    dev_key = group_of if args.dev_by == "session" else (lambda u: u)
    keys = [dev_key(r[0]) for r in rows]
    train_rows = [r for r, k in zip(rows, keys) if not stable_dev(k, args.dev_mod)]
    dev_rows = [r for r, k in zip(rows, keys) if stable_dev(k, args.dev_mod)]
    n_groups = len(set(keys))
    n_dev_groups = len({k for k in keys if stable_dev(k, args.dev_mod)})
    print(f"[P7] rows={len(rows)} train={len(train_rows)} dev={len(dev_rows)} "
          f"dev_by={args.dev_by} groups={n_groups} dev_groups={n_dev_groups}", flush=True)
    print(f"[P7] label_count={dict(Counter(r[4] for r in rows))}", flush=True)

    train_utts, xtr, ytr, ltr, ltr_name = pack(train_rows)
    dev_utts, xdv, ydv, ldv, ldv_name = pack(dev_rows)

    mean_delta = torch.zeros(len(LABELS), xtr.size(1))
    for i in range(len(LABELS)):
        mask = ltr == i
        if mask.any():
            mean_delta[i] = (ytr[mask] - xtr[mask]).mean(dim=0)

    if args.arch == "deep":
        model = SpkEmotionWarpDeep(len(LABELS), emb_dim=xtr.size(1), tag_dim=args.tag_dim,
                                   hidden_dim=args.hidden_dim, n_blocks=args.n_blocks, dropout=0.0)
    elif args.arch == "d1":
        model = SpkEmotionWarpD1(len(LABELS), emb_dim=xtr.size(1), k=args.k, tag_dim=args.tag_dim,
                                 hidden_dim=args.hidden_dim, n_blocks=args.n_blocks, dropout=0.0)
        # PCA 初始化 P_aff：target-neutral 差分协方差的前 k 个特征向量（列正交）
        with torch.no_grad():
            dd = (ytr - xtr)
            dd = dd - dd.mean(0, keepdim=True)
            cov = (dd.T @ dd) / max(int(dd.size(0)), 1)
            evals, evecs = torch.linalg.eigh(cov)
            basis = evecs[:, -args.k:].flip(-1).contiguous()   # (emb_dim, k) 列正交
            model.P_aff.data.copy_(basis)
        frac = float(evals[-args.k:].sum() / evals.sum().clamp(min=1e-12))
        print(f"[P7] D1 PCA init: top-{args.k} affect eigval frac={frac:.4f}", flush=True)
    else:
        model = SpkEmotionWarp(len(LABELS), emb_dim=xtr.size(1), tag_dim=args.tag_dim, hidden_dim=args.hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # 线性 lr warmup：deep 网防止首个 epoch 步子过大破坏 zero-init 恒等映射；warmup_steps=0 不启用
    sched = None
    if args.warmup_steps > 0:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda _st: min(1.0, float(_st + 1) / float(args.warmup_steps)))
    best_gain = -1e9
    best_state = None
    best_epoch = 0
    stale_evals = 0
    stopped_early = False
    n = xtr.size(0)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for s in range(0, n, args.batch_size):
            idx = perm[s:s+args.batch_size]
            pred = model(xtr[idx], ltr[idx])
            loss = (1.0 - F.cosine_similarity(pred, ytr[idx], dim=-1)).mean()
            if args.arch == "d1":
                P = model.P_aff
                eye_k = torch.eye(model.k, device=P.device, dtype=P.dtype)
                loss_orth = ((P.T @ P - eye_k) ** 2).sum()          # 维持列正交
                neu_ids = torch.zeros_like(ltr[idx])                # neutral -> neutral 恒等
                pred_nn = model(xtr[idx], neu_ids)
                loss_nn = (1.0 - F.cosine_similarity(pred_nn, xtr[idx], dim=-1)).mean()
                loss = loss + args.lambda_orth * loss_orth + args.lambda_nn * loss_nn
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            total_loss += float(loss.detach()) * idx.numel()
        should_eval = ep == 0 or (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs
        if should_eval:
            dev = evaluate(model, xdv, ydv, ldv, ldv_name, mean_delta)
            print(f"[P7] ep={ep+1:03d} train_loss={total_loss/n:.6f} dev_base={dev['baseline_cos_mean']:.6f} dev_warp={dev['warped_cos_mean']:.6f} gain={dev['gain_mean']:.6f} mlp-labelmean={dev.get('mlp_minus_label_mean', 0.0):.6f}", flush=True)
            if dev["gain_mean"] > best_gain + args.min_delta:
                best_gain = dev["gain_mean"]
                best_epoch = ep + 1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                stale_evals = 0
            else:
                stale_evals += 1
                if args.patience_evals > 0 and stale_evals >= args.patience_evals:
                    stopped_early = True
                    print(f"[P7] early_stop ep={ep+1:03d} best_epoch={best_epoch:03d} best_gain={best_gain:.6f}", flush=True)
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    train_metrics = evaluate(model, xtr, ytr, ltr, ltr_name, mean_delta)
    dev_groups = [dev_key(u) for u in dev_utts]
    dev_metrics = evaluate(
        model, xdv, ydv, ldv, ldv_name, mean_delta,
        groups=dev_groups, bootstrap_iters=args.bootstrap_iters, bootstrap_seed=args.seed + 1000)
    # alpha-identity 轨迹 + gain 标签特异性分离：放行判据所需（防 D1 型伪结论复现）
    dev_alpha_curve = alpha_identity_curve(model, xdv, ydv, ldv)
    dev_label_spec = label_specificity(model, xdv, ydv, ldv, seed=args.seed + 2000)
    print(f"[P7] label_specific gain={dev_label_spec['gain_label_specific']:.6f} "
          f"(true={dev_label_spec['gain_true']:.6f} shuffled={dev_label_spec['gain_shuffled_mean']:.6f}, "
          f"domain 残留={100*dev_label_spec['shuffled_retain_frac']:.1f}%)", flush=True)
    report = {
        "run_id": run_id,
        "labels": LABELS,
        "args": vars(args),
        "n_total": len(rows),
        "n_train": len(train_rows),
        "n_dev": len(dev_rows),
        "n_groups": n_groups,
        "n_dev_groups": n_dev_groups,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "label_count_total": dict(Counter(r[4] for r in rows)),
        "train": train_metrics,
        "dev": dev_metrics,
        "dev_alpha_curve": dev_alpha_curve,
        "dev_label_specificity": dev_label_spec,
    }
    torch.save({
        "model": model.state_dict(),
        "labels": LABELS,
        "mean_delta": mean_delta,
        "report": report,
    }, out_dir / "spk_emotion_warp_stage1.pt")
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out_dir / "REPORT.md", report)
    print(f"[P7] DONE out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
