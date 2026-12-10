# Copyright (c) 2026
#
# Lightweight, dependency-free LoRA for CosyVoice3 finetuning.
#
# Design goals:
#   1. No `peft` dependency (conda 红线: cosyvoice3 env 禁止升级 transformers/torch).
#   2. Inject AFTER loading pretrained weights, BEFORE DDP wrap.
#   3. base weight frozen, only lora_A/lora_B trainable.
#   4. merge_lora.py can fold adapters back so exported ckpt keys == original
#      llm.pt / flow.pt -> inference code needs zero change.
import math
import logging
import os

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wrap an existing nn.Linear with a low-rank adapter.

    state_dict keys produced under <prefix>:
        <prefix>.base.weight   (frozen, == original <prefix>.weight)
        <prefix>.base.bias     (frozen, if base had bias)
        <prefix>.lora_A        (trainable, shape [r, in_features])
        <prefix>.lora_B        (trainable, shape [out_features, r])
    """

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.0):
        super().__init__()
        assert isinstance(base, nn.Linear), type(base)
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.r = r
        self.scaling = alpha / r
        self.lora_dropout = nn.Dropout(p=dropout) if dropout and dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        # kaiming on A, zeros on B  ->  initial delta == 0 (training starts from base)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        result = self.base(x)
        x_d = self.lora_dropout(x)
        delta = (x_d @ self.lora_A.t()) @ self.lora_B.t()
        return result + delta * self.scaling


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module):
    parts = dotted_name.split('.')
    parent = root
    for p in parts[:-1]:
        if p.isdigit():
            parent = parent[int(p)]
        else:
            parent = getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


def inject_lora(model: nn.Module, target_suffixes, include_substr=None,
                r: int = 16, alpha: int = 32, dropout: float = 0.0):
    """Replace matched nn.Linear modules with LoRALinear in-place.

    A module `name` matches if:
        isinstance(module, nn.Linear) AND
        (include_substr is None or include_substr in name) AND
        (name == s or name.endswith('.'+s) for some s in target_suffixes)
    """
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if include_substr is not None and include_substr not in name:
            continue
        if any(name == s or name.endswith('.' + s) for s in target_suffixes):
            targets.append(name)

    for name in targets:
        base = model.get_submodule(name)
        _set_submodule(model, name, LoRALinear(base, r=r, alpha=alpha, dropout=dropout))

    logging.info('LoRA injected into %d Linear modules (r=%d, alpha=%d, dropout=%s); '
                 'targets=%s', len(targets), r, alpha, dropout,
                 sorted(set(n.split('.')[-1] for n in targets)))
    if len(targets) == 0:
        logging.warning('LoRA: NO module matched! suffixes=%s include_substr=%s',
                        target_suffixes, include_substr)
    return targets


def freeze_non_lora(model: nn.Module):
    """Freeze everything except lora_A / lora_B.

    E2-FLOW: also keep the chain-conditioning add-ons trainable. These are NEW
    modules (no pretrained weight to preserve) introduced for emotion-intent
    prosody injection; if left frozen their gradient is zero and the chain
    condition can never be learned. Whitelisted by name substring:
      * 'chain_proj' / 'chain_in_norm'  -> DiT zero-init chain head
      * 'flow_chain_embed'              -> chain token embedding table
      * 'delta_t_proj' / 'delta_t_norm' -> B-1: delta->t adaLN head (peer of chain_proj),
        zero-init MLP that FiLM-modulates every DiTBlock via t; independent of
        'delta_embed' (input-level, peer of spk) below -- both must stay trainable
        or B-1's gradient is zero and it never learns despite being created.

    2026-07-06 DECONTAMINATION: 'flow_chain_neutral_anchor' (P2a learnable
    neutral baseline, chain_cond = pool(target) - anchor) is intentionally
    REMOVED from the whitelist. P2a relative encoding was tested and FAILED
    (Causal-VC dev-2293 geomean R=0.687, all 10 phi dims R<1 -- see
    aaau/paper/exp/e2_causal_graph_finetune/E2_FLOW_CHAIN_INJECTION.md §15).
    The only validated-effective mechanism is the ABSOLUTE chain encoding
    (chain_cond = pool(target), anchor implicitly 0): spec_bw R=1.63,
    rms_mean R=1.15, rms_std R=1.21, all CI lower bound > 1 (§12, ckpt
    esd_tao1_flowchain_0627/epoch_175). flow.py still SUBTRACTS
    flow_chain_neutral_anchor (nn.Parameter, zero-init) in both forward() and
    inference() for backward-compat with the P2a code path, but with this
    param excluded from `keep` it now stays FROZEN at its zero-init value for
    ANY new training run -> chain_cond reduces to the absolute encoding that
    was actually validated. Do not re-add to `keep` without re-running the
    Causal-VC direction check first.
    """
    if os.environ.get('P7_FROZEN_WARP_ADAPTER', '0') == '1':
        # Reviewer-facing P7 memorization probe: the warp is learned exclusively
        # from a high-response single-utterance synthetic TTS subset and MUST stay
        # frozen on ESD. Only the low-rank Flow readout may adapt. This isolates
        # whether CV3 Flow can consume a pre-learned speaker-condition direction.
        keep = ('lora_A', 'lora_B')
        logging.info('P7 frozen-warp+adapter: trainable whitelist=%s', keep)
    elif os.environ.get('P7_SPK_WARP_ONLY', '0') == '1':
        # P7 smoke/mainline: freeze pretrained Flow and LoRA adapters; train only
        # the neutral_spk+e2v_tag -> target_spk warp network. This isolates the
        # native CV3 `spks` condition path without opening chain/delta/wide LoRA.
        keep = ('p7_spk_warp',)
        logging.info('P7 spk-warp-only freeze: trainable whitelist=%s', keep)
    elif os.environ.get('P7_SPK_WARP_ADAPTER', '0') == '1':
        # P7 adapter mainline: train the warp and only low-rank Flow adapters.
        # The frozen pretrained Flow cannot learn to interpret a new emotional
        # direction; LoRA gives the native spks path a small, auditable readout
        # without opening full-parameter Flow finetuning.
        keep = ('p7_spk_warp', 'lora_A', 'lora_B')
        logging.info('P7 spk-warp+adapter freeze: trainable whitelist=%s', keep)
    elif os.environ.get('P16_TOKEN_DELTA_ONLY', '0') == '1':
        # P16 mainline: train only the local delta injection head and the
        # deploy-time speech_token -> delta predictor. Do not train wide LoRA,
        # proj_out, attention/FFN, or global delta_t.
        keep = ('delta_embed', 'p16_token_delta_predictor')
        logging.info('P16 token-delta freeze: trainable whitelist=%s', keep)
    elif os.environ.get('P14B_DELTA_ONLY', '0') == '1':
        # P14b safety mainline: freeze the entire pretrained Flow and all LoRA
        # adapters; train ONLY the local input-level delta head. This prevents
        # the model from using wide attn/FFN/adaLN/proj_out capacity to rewrite
        # phoneme/formant/language content while testing whether frame-local
        # RMS/F0-like cues can move energy/prosody on their own.
        keep = ('delta_embed',)
        logging.info('P14b delta-only freeze: trainable whitelist=%s', keep)
    else:
        keep = ('lora_A', 'lora_B', 'chain_proj', 'chain_in_norm', 'flow_chain_embed',
                'delta_proj',  # P1 (legacy) add-on-t head
                'delta_embed',  # P2: input-level Delta head (peer of spk) must stay trainable
                'delta_t_proj', 'delta_t_norm',  # B-1: delta->t adaLN head (peer of chain_proj)
                # P12-DIRECTION (2026-07-14): e2v class conditioning + direction probe.
                # These are NEW trainable params (no pretrained weight) that must
                # stay trainable alongside LoRA adapters. e2v_embed is the class
                # lookup table (owned by flow.py), e2v_proj is the zero-init
                # projection onto t (owned by DiT.py), direction_probe is the
                # zero-init Linear for the auxiliary direction cosine loss (owned
                # by flow.py). All three are zero-init at creation -> step-0
                # identity holds, gradients ramp up as LoRA base learns.
                'e2v_embed', 'e2v_proj', 'direction_probe')
    for n, p in model.named_parameters():
        p.requires_grad_(any(k in n for k in keep))


def lora_target_preset(model_type: str):
    """Return a LIST of (target_suffixes, include_substr) injection rules.

    Each rule is applied independently (one inject_lora call), so a preset can
    target layers living under DIFFERENT module subtrees (e.g. the DiT
    transformer blocks AND the top-level proj_out). All rules share the same
    global r / alpha, hence merge_lora.py (which folds by a single scaling)
    needs no change.
    """
    if model_type == 'llm':
        return [(['q_proj', 'k_proj', 'v_proj', 'o_proj',
                  'gate_proj', 'up_proj', 'down_proj'],
                 'llm.model.model.layers')]
    elif model_type == 'flow':
        # Option B: in-block attn + ff + adaLN modulation, PLUS final output
        # projection. adaLN (attn_norm.linear, dim->dim*6) is the FiLM gate that
        # drives the per-layer global scale/shift/gate -> the main lever for
        # acoustic-domain shift; proj_out (dim->mel_dim) directly reshapes the
        # output mel distribution. Both are where domain transfer lives.
        return [
            (['to_q', 'to_k', 'to_v', 'to_out.0', 'ff.ff.0.0', 'ff.ff.2',
              'attn_norm.linear'],
             'decoder.estimator.transformer_blocks'),
            (['proj_out'], 'decoder.estimator'),
        ]
    else:
        raise ValueError('no lora preset for model_type=%s' % model_type)


def count_trainable(model: nn.Module):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
