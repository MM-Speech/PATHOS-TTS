# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os, logging
import random
from typing import Dict, Optional
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F
from omegaconf import DictConfig
from cosyvoice.utils.mask import make_pad_mask
from cosyvoice.utils.onnx import SpeechTokenExtractor, online_feature, onnx_path


class SpeechTokenDeltaPredictor(nn.Module):
    """P16: predict local prosody/mel delta from read-only speech_token IDs.

    This module is deploy-time safe: it consumes the existing speech_token
    sequence as context and outputs a per-token delta vector. It never rewrites
    token IDs. The per-token delta is later repeated to Flow's mel frame axis.
    """

    def __init__(self, vocab_size: int, delta_dim: int, emb_dim: int = 64,
                 hidden_dim: int = 128, context: int = 1):
        super().__init__()
        self.delta_dim = int(delta_dim)
        self.context = int(context)
        kernel = 2 * self.context + 1
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.net = nn.Sequential(
            nn.Conv1d(emb_dim, hidden_dim, kernel_size=kernel, padding=self.context),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel, padding=self.context),
            nn.SiLU(),
        )
        self.proj = nn.Linear(hidden_dim, delta_dim)
        # Start as no-op. Gradients still flow into proj through delta_embed;
        # upstream embedding/conv layers begin moving once proj leaves zero.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, token_ids: torch.Tensor, token_len: torch.Tensor):
        ids = torch.clamp(token_ids.long(), min=0, max=self.embed.num_embeddings - 1)
        emb = self.embed(ids)  # [B, L, E]
        mask = (~make_pad_mask(token_len.to(ids.device), ids.size(1))).unsqueeze(-1).to(emb.dtype)
        emb = emb * mask
        h = self.net(emb.transpose(1, 2)).transpose(1, 2)  # [B, L, H]
        delta = self.proj(h) * mask  # [B, L, D]
        return delta


class SpkEmotionWarp(nn.Module):
    """P7: warp neutral CAM++ spk embedding toward target-emotion spk embedding.

    Input/output stay in the original 192-d CAM++ space. The warped vector is
    normalized and then passed through CV3's existing spk_embed_affine_layer, so
    P7 tests the native Flow `spks` condition path without opening chain/delta.
    """

    def __init__(self, n_labels: int = 7, emb_dim: int = 192,
                 tag_dim: int = 32, hidden_dim: int = 384):
        super().__init__()
        self.n_labels = int(n_labels)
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

    def forward(self, neutral_emb: torch.Tensor, label_id: torch.Tensor):
        x = F.normalize(neutral_emb, dim=-1)
        ids = torch.clamp(label_id.long(), min=0, max=self.n_labels - 1)
        z = torch.cat([x, self.tag(ids)], dim=-1)
        delta = self.net(z)
        return F.normalize(x + delta, dim=-1)


class SpkEmotionWarpDeep(nn.Module):
    """Higher-capacity P7 warp variant (residual pre-norm MLP blocks).

    Same I/O contract as ``SpkEmotionWarp`` (input: neutral CAM++ 192-d emb +
    label id; output: L2-normalized warped emb in the *same* 192-d space via a
    residual ``normalize(x + delta)``), so it is a drop-in for ``_apply_p7_spk_warp``.
    The extra capacity lets the map memorize the per-pair target on a small
    corpus like ESD, which the shallow 2-layer ``SpkEmotionWarp`` cannot.

    This is a NEW class (byte-identical to the ESD overfit trainer's version) so
    that Flow can warm-start from an overfit deep Stage1 checkpoint with exactly
    matching state_dict keys. The legacy ``SpkEmotionWarp`` is left unchanged.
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

    def forward(self, neutral_emb: torch.Tensor, label_id: torch.Tensor):
        x = F.normalize(neutral_emb, dim=-1)
        ids = torch.clamp(label_id.long(), min=0, max=self.n_labels - 1)
        h = F.silu(self.in_proj(torch.cat([x, self.tag(ids)], dim=-1)))
        for blk in self.blocks:
            h = h + blk(h)
        delta = self.out(self.out_norm(h))
        return F.normalize(x + delta, dim=-1)


class MaskedDiffWithXvec(torch.nn.Module):
    def __init__(self,
                 input_size: int = 512,
                 output_size: int = 80,
                 spk_embed_dim: int = 192,
                 output_type: str = "mel",
                 vocab_size: int = 4096,
                 input_frame_rate: int = 50,
                 only_mask_loss: bool = True,
                 encoder: torch.nn.Module = None,
                 length_regulator: torch.nn.Module = None,
                 decoder: torch.nn.Module = None,
                 decoder_conf: Dict = {'in_channels': 240, 'out_channel': 80, 'spk_emb_dim': 80, 'n_spks': 1,
                                       'cfm_params': DictConfig({'sigma_min': 1e-06, 'solver': 'euler', 't_scheduler': 'cosine',
                                                                 'training_cfg_rate': 0.2, 'inference_cfg_rate': 0.7, 'reg_loss_type': 'l1'}),
                                       'decoder_params': {'channels': [256, 256], 'dropout': 0.0, 'attention_head_dim': 64,
                                                          'n_blocks': 4, 'num_mid_blocks': 12, 'num_heads': 8, 'act_fn': 'gelu'}}):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.decoder_conf = decoder_conf
        self.vocab_size = vocab_size
        self.output_type = output_type
        self.input_frame_rate = input_frame_rate
        logging.info(f"input frame rate={self.input_frame_rate}")
        self.input_embedding = nn.Embedding(vocab_size, input_size)
        self.spk_embed_affine_layer = torch.nn.Linear(spk_embed_dim, output_size)
        self.encoder = encoder
        self.encoder_proj = torch.nn.Linear(self.encoder.output_size(), output_size)
        self.decoder = decoder
        self.length_regulator = length_regulator
        self.only_mask_loss = only_mask_loss

    def forward(
            self,
            batch: dict,
            device: torch.device,
    ) -> Dict[str, Optional[torch.Tensor]]:
        token = batch['speech_token'].to(device)
        token_len = batch['speech_token_len'].to(device)
        feat = batch['speech_feat'].to(device)
        feat_len = batch['speech_feat_len'].to(device)
        embedding = batch['embedding'].to(device)

        # xvec projection
        embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)

        # concat text and prompt_text
        mask = (~make_pad_mask(token_len)).float().unsqueeze(-1).to(device)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        # text encode
        h, h_lengths = self.encoder(token, token_len)
        h = self.encoder_proj(h)
        h, h_lengths = self.length_regulator(h, feat_len)

        # get conditions
        conds = torch.zeros(feat.shape, device=token.device)
        for i, j in enumerate(feat_len):
            if random.random() < 0.5:
                continue
            index = random.randint(0, int(0.3 * j))
            conds[i, :index] = feat[i, :index]
        conds = conds.transpose(1, 2)

        mask = (~make_pad_mask(feat_len)).to(h)
        # NOTE this is unnecessary, feat/h already same shape
        loss, _ = self.decoder.compute_loss(
            feat.transpose(1, 2).contiguous(),
            mask.unsqueeze(1),
            h.transpose(1, 2).contiguous(),
            embedding,
            cond=conds
        )
        return {'loss': loss}

    @torch.inference_mode()
    def inference(self,
                  token,
                  token_len,
                  prompt_token,
                  prompt_token_len,
                  prompt_feat,
                  prompt_feat_len,
                  embedding,
                  flow_cache):
        assert token.shape[0] == 1
        # xvec projection
        embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)

        # concat speech token and prompt speech token
        token_len1, token_len2 = prompt_token.shape[1], token.shape[1]
        token, token_len = torch.concat([prompt_token, token], dim=1), prompt_token_len + token_len
        mask = (~make_pad_mask(token_len)).unsqueeze(-1).to(embedding)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        # text encode
        h, h_lengths = self.encoder(token, token_len)
        h = self.encoder_proj(h)
        mel_len1, mel_len2 = prompt_feat.shape[1], int(token_len2 / self.input_frame_rate * 22050 / 256)
        h, h_lengths = self.length_regulator.inference(h[:, :token_len1], h[:, token_len1:], mel_len1, mel_len2, self.input_frame_rate)

        # get conditions
        conds = torch.zeros([1, mel_len1 + mel_len2, self.output_size], device=token.device).to(h.dtype)
        conds[:, :mel_len1] = prompt_feat
        conds = conds.transpose(1, 2)

        mask = (~make_pad_mask(torch.tensor([mel_len1 + mel_len2]))).to(h)
        feat, flow_cache = self.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mask.unsqueeze(1),
            spks=embedding,
            cond=conds,
            n_timesteps=10,
            prompt_len=mel_len1,
            cache=flow_cache
        )
        feat = feat[:, :, mel_len1:]
        assert feat.shape[2] == mel_len2
        return feat.float(), flow_cache


class CausalMaskedDiffWithXvec(torch.nn.Module):
    def __init__(self,
                 input_size: int = 512,
                 output_size: int = 80,
                 spk_embed_dim: int = 192,
                 output_type: str = "mel",
                 vocab_size: int = 4096,
                 input_frame_rate: int = 50,
                 only_mask_loss: bool = True,
                 token_mel_ratio: int = 2,
                 pre_lookahead_len: int = 3,
                 encoder: torch.nn.Module = None,
                 decoder: torch.nn.Module = None,
                 decoder_conf: Dict = {'in_channels': 240, 'out_channel': 80, 'spk_emb_dim': 80, 'n_spks': 1,
                                       'cfm_params': DictConfig({'sigma_min': 1e-06, 'solver': 'euler', 't_scheduler': 'cosine',
                                                                 'training_cfg_rate': 0.2, 'inference_cfg_rate': 0.7, 'reg_loss_type': 'l1'}),
                                       'decoder_params': {'channels': [256, 256], 'dropout': 0.0, 'attention_head_dim': 64,
                                                          'n_blocks': 4, 'num_mid_blocks': 12, 'num_heads': 8, 'act_fn': 'gelu'}}):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.decoder_conf = decoder_conf
        self.vocab_size = vocab_size
        self.output_type = output_type
        self.input_frame_rate = input_frame_rate
        logging.info(f"input frame rate={self.input_frame_rate}")
        self.input_embedding = nn.Embedding(vocab_size, input_size)
        self.spk_embed_affine_layer = torch.nn.Linear(spk_embed_dim, output_size)
        self.encoder = encoder
        self.encoder_proj = torch.nn.Linear(self.encoder.output_size(), output_size)
        self.decoder = decoder
        self.only_mask_loss = only_mask_loss
        self.token_mel_ratio = token_mel_ratio
        self.pre_lookahead_len = pre_lookahead_len
        if online_feature is True:
            self.speech_token_extractor = SpeechTokenExtractor(model_path=os.path.join(onnx_path, 'speech_tokenizer_v2.batch.onnx'))

    def forward(
            self,
            batch: dict,
            device: torch.device,
    ) -> Dict[str, Optional[torch.Tensor]]:
        if 'speech_token' not in batch:
            token, token_len = self.speech_token_extractor.inference(batch['whisper_feat'], batch['whisper_feat_len'], device)
        else:
            token = batch['speech_token'].to(device)
            token_len = batch['speech_token_len'].to(device)
        feat = batch['speech_feat'].to(device)
        feat_len = batch['speech_feat_len'].to(device)
        embedding = batch['embedding'].to(device)

        # NOTE unified training, static_chunk_size > 0 or = 0
        streaming = True if random.random() < 0.5 else False

        # xvec projection
        embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)

        # concat text and prompt_text
        mask = (~make_pad_mask(token_len)).float().unsqueeze(-1).to(device)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        # text encode
        h, h_lengths = self.encoder(token, token_len, streaming=streaming)
        h = self.encoder_proj(h)

        # get conditions
        conds = torch.zeros(feat.shape, device=token.device)
        for i, j in enumerate(feat_len):
            if random.random() < 0.5:
                continue
            index = random.randint(0, int(0.3 * j))
            conds[i, :index] = feat[i, :index]
        conds = conds.transpose(1, 2)

        mask = (~make_pad_mask(h_lengths.sum(dim=-1).squeeze(dim=1))).to(h)
        loss, _ = self.decoder.compute_loss(
            feat.transpose(1, 2).contiguous(),
            mask.unsqueeze(1),
            h.transpose(1, 2).contiguous(),
            embedding,
            cond=conds,
            streaming=streaming,
        )
        return {'loss': loss}

    @torch.inference_mode()
    def inference(self,
                  token,
                  token_len,
                  prompt_token,
                  prompt_token_len,
                  prompt_feat,
                  prompt_feat_len,
                  embedding,
                  streaming,
                  finalize):
        assert token.shape[0] == 1
        # xvec projection
        embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)

        # concat text and prompt_text
        token, token_len = torch.concat([prompt_token, token], dim=1), prompt_token_len + token_len
        mask = (~make_pad_mask(token_len)).unsqueeze(-1).to(embedding)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        # text encode
        if finalize is True:
            h, h_lengths = self.encoder(token, token_len, streaming=streaming)
        else:
            token, context = token[:, :-self.pre_lookahead_len], token[:, -self.pre_lookahead_len:]
            h, h_lengths = self.encoder(token, token_len, context=context, streaming=streaming)
        mel_len1, mel_len2 = prompt_feat.shape[1], h.shape[1] - prompt_feat.shape[1]
        h = self.encoder_proj(h)

        # get conditions
        conds = torch.zeros([1, mel_len1 + mel_len2, self.output_size], device=token.device).to(h.dtype)
        conds[:, :mel_len1] = prompt_feat
        conds = conds.transpose(1, 2)

        mask = (~make_pad_mask(torch.tensor([mel_len1 + mel_len2]))).to(h)
        feat, _ = self.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mask.unsqueeze(1),
            spks=embedding,
            cond=conds,
            n_timesteps=10,
            streaming=streaming
        )
        feat = feat[:, :, mel_len1:]
        assert feat.shape[2] == mel_len2
        return feat.float(), None


class CausalMaskedDiffWithDiT(torch.nn.Module):
    def __init__(self,
                 input_size: int = 512,
                 output_size: int = 80,
                 spk_embed_dim: int = 192,
                 output_type: str = "mel",
                 vocab_size: int = 4096,
                 input_frame_rate: int = 50,
                 only_mask_loss: bool = True,
                 token_mel_ratio: int = 2,
                 pre_lookahead_len: int = 3,
                 pre_lookahead_layer: torch.nn.Module = None,
                 decoder: torch.nn.Module = None,
                 decoder_conf: Dict = {'in_channels': 240, 'out_channel': 80, 'spk_emb_dim': 80, 'n_spks': 1,
                                       'cfm_params': DictConfig({'sigma_min': 1e-06, 'solver': 'euler', 't_scheduler': 'cosine',
                                                                 'training_cfg_rate': 0.2, 'inference_cfg_rate': 0.7, 'reg_loss_type': 'l1'}),
                                       'decoder_params': {'channels': [256, 256], 'dropout': 0.0, 'attention_head_dim': 64,
                                                          'n_blocks': 4, 'num_mid_blocks': 12, 'num_heads': 8, 'act_fn': 'gelu'}}):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.decoder_conf = decoder_conf
        self.vocab_size = vocab_size
        self.output_type = output_type
        self.input_frame_rate = input_frame_rate
        logging.info(f"input frame rate={self.input_frame_rate}")
        self.input_embedding = nn.Embedding(vocab_size, input_size)
        self.spk_embed_affine_layer = torch.nn.Linear(spk_embed_dim, output_size)
        self.pre_lookahead_len = pre_lookahead_len
        self.pre_lookahead_layer = pre_lookahead_layer
        self.decoder = decoder
        self.only_mask_loss = only_mask_loss
        self.token_mel_ratio = token_mel_ratio
        # ---- E2-FLOW: emotion-intent prosody chain conditioning (option B) ----
        # OFF by default (use_flow_chain=False) -> identical to upstream.
        # When ON: a small trainable embedding table encodes the (affect+prosody)
        # chain token ids; masked-mean-pool -> one vector per utt; handed to the
        # DiT via its zero-init chain_proj (added onto the timestep embedding).
        # The chain ids are passed in batch['flow_chain_token'] (built upstream
        # from the affect/prosody sub-slots only, NOT the full instruct prefix,
        # so the LM keeps high-level semantics and the flow only gets the
        # low-level prosodic intent it is structurally responsible for).
        self.use_flow_chain = getattr(self, 'use_flow_chain', False)
        self.flow_chain_dim = 0
        self.flow_chain_embed = None
        self.flow_chain_neutral_anchor = None  # P2a: learnable neutral baseline (set in enable_flow_chain)
        self.use_flow_delta = getattr(self, 'use_flow_delta', False)  # P1: numeric Delta channel
        self.flow_delta_dim = 0
        # P3 anti-short-circuit: training-time spk_emb dropout. spk_embedding
        # encodes pitch(84%)/energy(66.5%)/tempo(71%) (Probing arXiv:2501.05310),
        # overlapping flow_delta's 12 DSP dims -> model shortcuts via spk_emb,
        # ignoring delta_embed (confirmed: epoch19 ratio=0.992, near-init).
        # Setting 10% of batch samples' spk_emb to zero forces the model to rely
        # on flow_delta for those samples, breaking the shortcut.
        self.spk_emb_dropout = getattr(self, 'spk_emb_dropout', 0.0)
        # P4 emotion editor (interface II): when True, training forward zeroes the
        # spk_embedding entirely so the model has NO timbre shortcut and MUST learn
        # the frame-wise delta -> prosody mapping via delta_embed. At inference the
        # trained delta_embed is loaded back into the full (spk-aware) flow.
        # Pairs with use_flow_delta + frame-wise delta_cond [B,T,12].
        self.use_emotion_editor = getattr(self, 'use_emotion_editor', False)
        # A-2 (2026-07): when True, the training-time `conds` prefix reveal
        # uses the paired NEUTRAL mel (batch['neutral_mel']) instead of a
        # slice of the TARGET's own mel. Kills the ground-truth-emotion leak
        # through this self-context trick (model could otherwise just copy
        # the visible emotional prosody instead of relying on delta_cond).
        # Falls back to the original target-self-prefix per-row when a sample
        # has no paired neutral (batch['neutral_mel_valid'][i]==0).
        self.use_neutral_anchor = getattr(self, 'use_neutral_anchor', False)
        # ---- P12-DIRECTION (2026-07-14): e2v class embedding + direction probe ----
        # P12 is a LoRA-based run (unlike P13's frozen-base+ControlNet). The e2v
        # class embedding is a SMALL nn.Embedding(7, e2v_dim) looked up by int
        # class id (not text rendering + 152064-vocab pooling), per user decision
        # 2026-07-14. The embedding vector is projected to DiT dim and injected
        # onto `t` (same pathway as chain_cond/delta_cond), so LoRA-tuned base
        # DiT blocks can learn to read it. A direction_probe (Linear, zero-init)
        # projects the e2v embedding to 80-dim mel space for the auxiliary
        # direction cosine loss: cos(direction_probe(e2v), mel_dir_gt) should be
        # high (the e2v condition's "read-out direction" should align with the
        # actual good-weak mel direction). Condition dropout (p=0.15) randomly
        # zeroes e2v_cond during training to create "must depend on e2v" pressure
        # (addresses the condition-collapse root cause diagnosed in the P12
        # design discussion). See P12_DESIGN.md for the full rationale.
        self.use_e2v_conditioning = getattr(self, 'use_e2v_conditioning', False)
        self.e2v_num_classes = 0
        self.e2v_dim = 0
        self.e2v_embed = None
        self.direction_probe = None          # Linear(e2v_dim -> 80), zero-init
        self.direction_loss_weight = 0.0     # 0 = off; >0 = add cosine loss
        self.condition_dropout_rate = 0.0    # 0 = no dropout; 0.15 = recommended
        # ---- P16: deploy-time speech_token -> local delta predictor ----
        # Inference only has speech_token, so P16 predicts local prosody delta
        # from token IDs instead of requiring an external oracle/sidecar delta.
        # The token IDs remain read-only content anchors.
        self.use_p16_token_delta = False
        self.p16_token_delta_predictor = None
        self.p16_delta_dim = 0
        # ---- P7: spk-embedding emotion warp ----
        # Flow already consumes a CAM++ speaker embedding via the native `spks`
        # condition. P7 learns neutral_spk + target_e2v_tag -> target_spk in the
        # same 192-d CAM++ space, then feeds the warped vector to the existing
        # spk_embed_affine_layer. Chain/delta/P16 can remain disabled.
        self.use_p7_spk_warp = False
        self.p7_spk_warp = None
        self.p7_spk_aux_weight = 0.0
        # Independent P7 CFG-style dropout. This is deliberately separate from
        # P12's e2v-direct `condition_dropout_rate`; P7 conditions through the
        # native 192-d speaker path and must log its own effective drop rate.
        self.p7_spk_warp_dropout = 0.0
        if online_feature is True:
            self.speech_token_extractor = SpeechTokenExtractor(model_path=os.path.join(onnx_path, 'speech_tokenizer_v3.batch.onnx'))

    def enable_p7_spk_warp(self, num_classes=7, tag_dim=32, hidden_dim=384,
                           init_path='', aux_weight=0.0, dropout_rate=0.0,
                           arch='shallow', n_blocks=4):
        """P7: enable neutral_spk + e2v_tag -> target_spk warp.

        Flow uses the canonical processor vocabulary
        `(neutral, happy, sad, angry, surprised, fearful, disgusted)`. Older
        Stage1 checkpoints used a different order, so their `tag.weight` rows
        are remapped by label before loading. This avoids silently applying an
        angry learned vector to a neutral/sad Flow class.
        """
        if not 0.0 <= float(dropout_rate) < 1.0:
            raise ValueError(f'P7 dropout_rate must be in [0, 1), got {dropout_rate}')
        self.use_p7_spk_warp = True
        self.p7_spk_aux_weight = float(aux_weight)
        self.p7_spk_warp_dropout = float(dropout_rate)
        if str(arch) == 'deep':
            self.p7_spk_warp = SpkEmotionWarpDeep(
                n_labels=int(num_classes),
                emb_dim=192,
                tag_dim=int(tag_dim),
                hidden_dim=int(hidden_dim),
                n_blocks=int(n_blocks),
                dropout=0.0,
            )
        else:
            self.p7_spk_warp = SpkEmotionWarp(
                n_labels=int(num_classes),
                emb_dim=192,
                tag_dim=int(tag_dim),
                hidden_dim=int(hidden_dim),
            )
        if init_path:
            ckpt = torch.load(init_path, map_location='cpu', weights_only=False)
            state = dict(ckpt.get('model', ckpt))
            source_labels = tuple(ckpt.get('labels', ())) if isinstance(ckpt, dict) else ()
            target_labels = ('neutral', 'happy', 'sad', 'angry', 'surprised', 'fearful', 'disgusted')
            if source_labels and 'tag.weight' in state and tuple(source_labels) != target_labels:
                source_weight = state['tag.weight']
                target_weight = self.p7_spk_warp.tag.weight.detach().clone()
                source_index = {label: idx for idx, label in enumerate(source_labels)}
                copied, missing_labels = [], []
                for idx, label in enumerate(target_labels):
                    if label in source_index:
                        target_weight[idx] = source_weight[source_index[label]]
                        copied.append(label)
                    else:
                        missing_labels.append(label)
                state['tag.weight'] = target_weight
                logging.warning('P7: remapped legacy Stage1 tag rows source=%s target=%s copied=%s missing=%s',
                                source_labels, target_labels, copied, missing_labels)
            missing, unexpected = self.p7_spk_warp.load_state_dict(state, strict=False)
            logging.info('P7: loaded spk warp init from %s missing=%s unexpected=%s',
                         init_path, missing, unexpected)
        logging.info('P7: spk emotion warp ENABLED (arch=%s num_classes=%d tag_dim=%d hidden_dim=%d n_blocks=%d aux_weight=%.4f dropout=%.3f)',
                     str(arch), int(num_classes), int(tag_dim), int(hidden_dim), int(n_blocks),
                     self.p7_spk_aux_weight, self.p7_spk_warp_dropout)

    def _apply_p7_spk_warp(self, embedding, label_id, training=False):
        """Return effective condition, neutral base, raw warp, and drop mask.

        The auxiliary cosine always supervises `raw_warped`, while P7 dropout
        only replaces the condition consumed by Flow. Thus the diagnostic can
        distinguish a learned embedding warp from a condition actually offered
        to the DiT during an iteration.
        """
        base = F.normalize(embedding, dim=1)
        if not getattr(self, 'use_p7_spk_warp', False) or self.p7_spk_warp is None or label_id is None:
            return base, None, None, None
        raw_warped = self.p7_spk_warp(base, label_id.to(base.device))
        drop_mask = None
        effective = raw_warped
        if training and self.p7_spk_warp_dropout > 0.0:
            drop_mask = torch.rand(base.size(0), device=base.device) < self.p7_spk_warp_dropout
            effective = torch.where(drop_mask.unsqueeze(1), base, raw_warped)
        return effective, base, raw_warped, drop_mask

    def enable_e2v_conditioning(self, num_classes, e2v_dim, direction_loss_weight=0.1,
                                condition_dropout_rate=0.15, mel_dim=80):
        """P12-DIRECTION: turn on e2v class conditioning + direction cosine loss.

        Call AFTER loading pretrained weights, BEFORE inject_lora/freeze_non_lora
        /DDP. The e2v_embed and direction_probe are NEW trainable params that
        stay trainable alongside LoRA adapters (lora.py's whitelist includes
        'e2v_embed' and 'direction_probe').

        Args:
          num_classes: e2v class vocab size (7 = neutral + 6 emotions).
          e2v_dim: embedding row dim (small, e.g. 64; direct class lookup, not
            a pooled sentence embedding).
          direction_loss_weight: weight of the auxiliary cosine direction loss.
            0 disables it (pure conditioning, no direction supervision). The
            design discussion recommended 0.1 as a starting point.
          condition_dropout_rate: probability of zeroing e2v_cond per sample
            during training (separate from the existing cfg_mask dropout, which
            applies to chain_cond/spks/cond jointly). 0.15 is the recommended
            starting point from the condition-collapse root-cause analysis.
          mel_dim: mel feature dim (80 for CV3), used for direction_probe output.
        """
        self.use_e2v_conditioning = True
        self.e2v_num_classes = num_classes
        self.e2v_dim = e2v_dim
        self.direction_loss_weight = float(direction_loss_weight)
        self.condition_dropout_rate = float(condition_dropout_rate)
        self.e2v_embed = nn.Embedding(num_classes, e2v_dim, padding_idx=0)
        # direction_probe: projects e2v embedding to mel_dim (80) for the
        # auxiliary direction cosine loss. ZERO-INIT so step-0 direction loss
        # is exactly cos(0, mel_dir_gt) = 0 (no gradient from this loss at
        # step 0, letting the main flow loss stabilize first; the probe's
        # gradient ramps up naturally as e2v_embed learns non-zero rows).
        self.direction_probe = nn.Linear(e2v_dim, mel_dim, bias=False)
        nn.init.zeros_(self.direction_probe.weight)

    def _encode_e2v_class(self, batch, device, training=False):
        """P12-DIRECTION: look up the e2v-class embedding for this batch.

        Returns None when disabled or the key is absent (backward compatible).
        During training, applies condition dropout: with probability
        `condition_dropout_rate`, per-sample e2v_cond is zeroed (set to the
        padding_idx=0 row, which is the neutral/no-signal vector). This creates
        "must depend on e2v" gradient pressure (the model must produce
        DIFFERENT outputs with vs without the e2v condition, otherwise the
        dropout path's loss won't improve). At inference, no dropout.

        Returns:
          e2v_cond: [B, e2v_dim] tensor, or None when disabled.
        """
        if not self.use_e2v_conditioning or self.e2v_embed is None:
            return None
        if 'e2v_class_id' not in batch:
            return None
        ids = batch['e2v_class_id'].to(device)  # [B]
        e2v_cond = self.e2v_embed(torch.clamp(ids, min=0, max=self.e2v_num_classes - 1))  # [B, e2v_dim]
        if training and self.condition_dropout_rate > 0.0:
            # Per-sample dropout: zero out e2v_cond for a random subset.
            # Uses the neutral (padding_idx=0) row as the "dropped" value,
            # which is semantically "no target affect" -- consistent with
            # the CFG dropout convention used by chain_cond/spks.
            keep_mask = torch.rand(e2v_cond.size(0), device=device) >= self.condition_dropout_rate
            e2v_cond = e2v_cond * keep_mask.unsqueeze(1).to(e2v_cond.dtype)
        return e2v_cond

    def enable_flow_chain(self, chain_vocab_size, chain_dim=512):
        """Turn on E2-FLOW chain conditioning. Call AFTER weight load, BEFORE
        DDP/optimizer. Also wires the DiT estimator's zero-init chain head."""
        self.use_flow_chain = True
        self.flow_chain_dim = chain_dim
        self.flow_chain_embed = nn.Embedding(chain_vocab_size + 1, chain_dim, padding_idx=0)
        # P2a: learnable neutral baseline anchor; chain_cond = pool(target) - anchor.
        # zero-init -> at training start anchor=0 -> pooled-0=pooled == absolute
        # encoding (逐比特一致) -> loss 起点不跳变；anchor 随训练学出"中性基线"，
        # chain_cond 渐变为真正的相对偏移（朝目标推的方向向量）。zero-init 不能去。
        self.flow_chain_neutral_anchor = nn.Parameter(torch.zeros(chain_dim))
        # estimator is decoder.estimator (DiT). add its zero-init chain_proj.
        est = getattr(self.decoder, 'estimator', None)
        assert est is not None and hasattr(est, 'init_chain_conditioning'), \
            'decoder.estimator must be a DiT with init_chain_conditioning()'
        est.init_chain_conditioning(chain_dim)

    def enable_flow_delta(self, delta_dim=12):
        """P2: turn on numeric Delta conditioning (target-neutral DSP offset) at
        INPUT level (frame-wise, peer of spk). Wires the DiT delta_embed (a
        bias-free Linear added onto input_embed output). Call AFTER weight load,
        BEFORE LoRA freeze / DDP. (P1 add-on-t head via init_delta_conditioning is
        deprecated: it was zero-init + global-on-t and got ignored by the flow.)"""
        self.use_flow_delta = True
        self.flow_delta_dim = delta_dim
        est = getattr(self.decoder, 'estimator', None)
        assert est is not None and hasattr(est, 'init_delta_input'), \
            'decoder.estimator must be a DiT with init_delta_input()'
        est.init_delta_input(delta_dim)
        # P14b safety: the previous P14 full run showed that the pooled
        # frame-wise delta -> global t/adaLN path (`delta_t_proj`) produced most
        # of the mel/energy gain but also caused pronunciation/language drift.
        # Default to LOCAL-ONLY delta injection. Set P14B_ENABLE_DELTA_T=1 only
        # for an explicit diagnostic run, never for the safe mainline.
        if os.environ.get('P14B_ENABLE_DELTA_T', '0') == '1' and hasattr(est, 'init_delta_t'):
            logging.warning('P14b: delta_t global FiLM path ENABLED by P14B_ENABLE_DELTA_T=1')
            est.init_delta_t(delta_dim)
        else:
            logging.info('P14b: delta_t global FiLM path DISABLED; using local delta_embed only')

    def enable_p16_token_delta(self, delta_dim=2, emb_dim=64, hidden_dim=128, context=1):
        """P16: enable speech_token -> local delta prediction.

        The predictor reads the existing speech_token sequence and predicts a
        per-token delta. It never rewrites tokens. Call after enable_flow_delta()
        so DiT already has delta_embed(delta_dim). P16 mainline keeps delta_t
        disabled and uses only local delta injection.
        """
        assert getattr(self, 'use_flow_delta', False), 'P16 token delta requires --use_flow_delta first'
        assert int(delta_dim) == int(self.flow_delta_dim), \
            'P16 delta_dim must match flow_delta_dim / delta_embed input dim'
        self.use_p16_token_delta = True
        self.p16_delta_dim = int(delta_dim)
        self.p16_token_delta_predictor = SpeechTokenDeltaPredictor(
            vocab_size=self.vocab_size,
            delta_dim=delta_dim,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            context=context,
        )
        logging.info('P16: speech_token delta predictor ENABLED '
                     '(delta_dim=%d emb_dim=%d hidden_dim=%d context=%d; token IDs read-only)',
                     delta_dim, emb_dim, hidden_dim, context)

    def _predict_p16_token_delta(self, token_ids, token_len, target_len, device, dtype=torch.float32):
        if not self.use_p16_token_delta or self.p16_token_delta_predictor is None:
            return None
        tok_delta = self.p16_token_delta_predictor(token_ids.to(device), token_len.to(device))  # [B,L,D]
        frame_delta = tok_delta.repeat_interleave(self.token_mel_ratio, dim=1)  # [B,L*ratio,D]
        if frame_delta.size(1) != target_len:
            tlen = min(frame_delta.size(1), int(target_len))
            frame_delta = frame_delta[:, :tlen, :]
            if tlen < int(target_len):
                pad = frame_delta.new_zeros(frame_delta.size(0), int(target_len) - tlen, frame_delta.size(2))
                frame_delta = torch.cat([frame_delta, pad], dim=1)
        return frame_delta.to(device=device, dtype=dtype)

    def _encode_flow_delta(self, batch, device):
        """Fetch the standardized numeric Delta from the batch. Two forms:
          - P1/P2: utt-level 'flow_delta' [B, delta_dim] (broadcast over frames).
          - P4 emotion editor: frame-wise 'flow_delta_frame' [B, T, delta_dim]
            (per-frame prosodic offset). Preferred when present + editor on.
        Already z-scored; pass through as-is. dit.py auto-detects ndim."""
        if not getattr(self, 'use_flow_delta', False):
            return None
        # frame-wise takes priority (emotion editor)
        if 'flow_delta_frame' in batch:
            return batch['flow_delta_frame'].to(device).float()  # [B, T, delta_dim]
        if 'flow_delta' not in batch:
            return None
        return batch['flow_delta'].to(device).float()  # [B, delta_dim]

    def _encode_flow_chain(self, batch, device, target_len=None):
        """Build flow-chain condition.

        Default: utterance-level [B, D] pooled vector (legacy P6/P9 global chain).
        P10 local mode: if batch carries flow_chain_frame_mask and target_len is
        known, expand the same pooled chain vector to [B, T, D] and gate it by
        a frame mask. DiT then injects it at the per-frame input level instead
        of globally shifting the timestep adaLN vector, reducing phoneme-wide
        over-conditioning that made some x1/x2 samples sound like another
        language.
        """
        if not self.use_flow_chain or self.flow_chain_embed is None:
            return None
        if 'flow_chain_token' not in batch:
            return None
        ids = batch['flow_chain_token'].to(device)            # [B, L]
        lens = batch['flow_chain_token_len'].to(device)       # [B]
        emb = self.flow_chain_embed(torch.clamp(ids, min=0))  # [B, L, D]
        m = (~make_pad_mask(lens, ids.size(1))).unsqueeze(-1).to(emb.dtype)  # [B,L,1]
        summed = (emb * m).sum(dim=1)
        denom = m.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom                               # [B, D]
        # P2a: relative offset = pooled(target) - learnable neutral baseline.
        # anchor zero-init keeps this == pooled at step 0 (smooth start).
        anchor = self.flow_chain_neutral_anchor.to(pooled.dtype).unsqueeze(0)
        pooled = pooled - anchor                              # [B, D]
        if target_len is not None and 'flow_chain_frame_mask' in batch:
            fm = batch['flow_chain_frame_mask'].to(device=device, dtype=pooled.dtype)  # [B, Tm]
            if fm.size(1) < target_len:
                fm = F.pad(fm, (0, target_len - fm.size(1)), value=0.0)
            fm = fm[:, :target_len]
            return pooled.unsqueeze(1) * fm.unsqueeze(-1)     # [B, T, D]
        return pooled                                         # [B, D]

    def forward(
            self,
            batch: dict,
            device: torch.device,
    ) -> Dict[str, Optional[torch.Tensor]]:
        if 'speech_token' not in batch:
            token, token_len = self.speech_token_extractor.inference(batch['whisper_feat'], batch['whisper_feat_len'], device)
        else:
            token = batch['speech_token'].to(device)
            token_len = batch['speech_token_len'].to(device)
        # P16: keep raw token IDs as read-only input to the delta predictor.
        # The IDs are never modified; they remain the content anchor.
        token_ids = token
        feat = batch['speech_feat'].to(device)
        feat_len = batch['speech_feat_len'].to(device)
        embedding = batch['embedding'].to(device)

        # NOTE unified training, static_chunk_size > 0 or = 0
        streaming = True if random.random() < 0.5 else False

        # xvec projection. P7 optionally warps the raw 192-d neutral CAM++
        # embedding toward the target e2v emotion before the native CV3 affine.
        p7_condition_raw, p7_base_raw, p7_warped_raw, p7_drop_mask = self._apply_p7_spk_warp(
            embedding, batch.get('e2v_class_id'), training=self.training)
        embedding = self.spk_embed_affine_layer(p7_condition_raw)

        # P4 emotion editor (interface II): zero the ENTIRE spk_embedding during
        # training so there is NO timbre shortcut at all. delta_embed becomes the
        # only frame-wise prosody source -> forced to learn. Overrides dropout.
        if getattr(self, 'use_emotion_editor', False) and self.training:
            embedding = torch.zeros_like(embedding)
        # P3 anti-short-circuit (deprecated, kept for backward compat): randomly
        # drop spk_emb for a fraction of batch samples. Proven ineffective (delta
        # still short-circuits via chain), superseded by emotion_editor above.
        elif self.training and self.spk_emb_dropout > 0.0:
            drop_mask = (torch.rand(embedding.size(0), device=embedding.device)
                         < self.spk_emb_dropout)
            embedding[drop_mask] = 0.0

        # concat text and prompt_text
        mask = (~make_pad_mask(token_len)).float().unsqueeze(-1).to(device)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        # text encode
        h = self.pre_lookahead_layer(token)
        h = h.repeat_interleave(self.token_mel_ratio, dim=1)
        mask = mask.repeat_interleave(self.token_mel_ratio, dim=1).squeeze(dim=-1)

        # Offline speech_token can be shorter by 1 token than mel//token_mel_ratio
        # because speech_tokenizer output length is floor-like while fbank is padded
        # by audio samples. Align on the shared valid prefix before DiT input concat.
        if h.size(1) != feat.size(1):
            target_len = min(h.size(1), feat.size(1))
            h = h[:, :target_len, :]
            mask = mask[:, :target_len]
            feat = feat[:, :target_len, :]
            feat_len = torch.clamp(feat_len, max=target_len)

        # get conditions. A-2: when use_neutral_anchor is on and this row has a
        # paired NEUTRAL mel, reveal a NEUTRAL prefix instead of a slice of the
        # TARGET's own mel -> kills the ground-truth-emotion leak through this
        # self-context trick. Falls back to the target-self-prefix per-row when
        # unpaired (neutral_mel_valid==0), so partial NEUTRAL coverage in a
        # batch degrades gracefully instead of failing.
        use_neutral_anchor = getattr(self, 'use_neutral_anchor', False)
        neutral_mel = batch.get('neutral_mel') if use_neutral_anchor else None
        neutral_mel_valid = batch.get('neutral_mel_valid') if use_neutral_anchor else None
        conds = torch.zeros(feat.shape, device=token.device)
        for i, j in enumerate(feat_len):
            if random.random() < 0.5:
                continue
            index = random.randint(0, int(0.3 * j))
            if neutral_mel is not None and neutral_mel_valid is not None \
                    and int(neutral_mel_valid[i]) == 1:
                nm = neutral_mel[i].to(device=feat.device, dtype=feat.dtype)  # [Tn, 80]
                idx = min(index, nm.size(0))
                conds[i, :idx] = nm[:idx]
            else:
                conds[i, :index] = feat[i, :index]
        conds = conds.transpose(1, 2)
        chain_cond = self._encode_flow_chain(batch, device, target_len=h.size(1))
        # P1/P14: numeric Delta condition (None when disabled). P16 overrides
        # this with a deploy-time-safe predictor whose input is speech_token.
        delta_cond = self._encode_flow_delta(batch, device)
        if getattr(self, 'use_p16_token_delta', False):
            delta_cond = self._predict_p16_token_delta(
                token_ids, token_len, h.size(1), device, dtype=h.dtype)
        # P12-DIRECTION: e2v class condition (None when disabled). Applies
        # condition dropout during training (per-sample zeroing with prob
        # condition_dropout_rate) to create "must depend on e2v" pressure.
        e2v_cond = self._encode_e2v_class(batch, device, training=self.training)

        if os.environ.get("OMNI_DEBUG_FLOW"):
            _sf = batch['speech_feat']
            _utt = batch.get('utt')
            logging.warning("[OMNI_DEBUG_FLOW] speech_feat ninf=%d nnan=%d min=%.4f max=%.4f shape=%s utt_sample=%s",
                            int((~torch.isfinite(_sf)).sum()), int(torch.isnan(_sf).sum()),
                            float(_sf.min()), float(_sf.max()), list(_sf.shape),
                            (str(_utt)[:200] if _utt is not None else None))

        loss, pred = self.decoder.compute_loss(
            feat.transpose(1, 2).contiguous(),
            mask.unsqueeze(1),
            h.transpose(1, 2).contiguous(),
            embedding,
            cond=conds,
            streaming=streaming,
            chain_cond=chain_cond,
            delta_cond=delta_cond,
            e2v_cond=e2v_cond,
        )

        # P12-DIRECTION: auxiliary direction cosine loss.
        # The direction_probe projects e2v_cond to 80-dim mel space; the GT
        # direction is the good-weak mel difference (batch['mel_direction']),
        # also 80-dim. The loss = 1 - cos(probe(e2v), mel_dir_gt), so minimizing
        # it aligns the e2v condition's "read-out direction" with the actual
        # mel-space direction the conditioning should drive. Only added when
        # direction_loss_weight > 0 AND the batch carries mel_direction (P9b
        # preserve rows have no direction -> skipped, not zeroed, to avoid
        # penalizing neutral rows). Step-0: probe is zero-init -> probe(e2v)=0
        # -> cos(0, gt)=0 -> loss=1.0 (no gradient from 1-0=1 at step 0 because
        # the gradient of cos wrt a zero vector is undefined/zero in practice;
        # the probe's gradient ramps up as e2v_embed learns non-zero rows).
        aux_direction_loss = None
        if (self.use_e2v_conditioning and self.direction_probe is not None
                and self.direction_loss_weight > 0.0
                and e2v_cond is not None
                and 'mel_direction' in batch):
            mel_dir = batch['mel_direction'].to(device=e2v_cond.device, dtype=e2v_cond.dtype)  # [B, 80]
            mel_dir_mask = batch.get('mel_direction_valid', None)
            if mel_dir_mask is not None:
                mel_dir_mask = mel_dir_mask.to(device=e2v_cond.device, dtype=e2v_cond.dtype)
            probe_dir = self.direction_probe(e2v_cond)  # [B, 80]
            # Cosine similarity per sample, then 1 - mean(cos) as loss.
            cos_sim = F.cosine_similarity(probe_dir, mel_dir, dim=1, eps=1e-8)  # [B]
            if mel_dir_mask is not None:
                # Only count rows that have a valid direction (P9 enhance/good_anchor).
                cos_sim = cos_sim * mel_dir_mask
                n_valid = mel_dir_mask.sum().clamp(min=1.0)
                dir_loss = 1.0 - (cos_sim.sum() / n_valid)
            else:
                dir_loss = 1.0 - cos_sim.mean()
            loss = loss + self.direction_loss_weight * dir_loss
            aux_direction_loss = float(dir_loss.detach().item())

        # P7: optional direct embedding-space supervision. This keeps the small
        # overfit smoke anchored to the measured target_synth CAM++ embedding
        # while the Flow CFM loss checks whether the native spks path can move mel.
        aux_p7_spk_loss = None
        if (getattr(self, 'use_p7_spk_warp', False)
                and self.p7_spk_aux_weight > 0.0
                and 'target_spk_embedding' in batch):
            target_spk = F.normalize(
                batch['target_spk_embedding'].to(device=p7_warped_raw.device, dtype=p7_warped_raw.dtype),
                dim=1)
            spk_loss = 1.0 - F.cosine_similarity(p7_warped_raw, target_spk, dim=1).mean()
            loss = loss + self.p7_spk_aux_weight * spk_loss
            aux_p7_spk_loss = float(spk_loss.detach().item())

        if self.training and getattr(self, 'use_p7_spk_warp', False):
            if not hasattr(self, '_p7_diag_counter'):
                self._p7_diag_counter = 0
            self._p7_diag_counter += 1
            if self._p7_diag_counter % 20 == 0:
                if not dist.is_initialized() or dist.get_rank() == 0:
                    raw_delta = float((p7_warped_raw - p7_base_raw).abs().mean().detach().item()) \
                        if p7_warped_raw is not None and p7_base_raw is not None else 0.0
                    effective_delta = float((p7_condition_raw - p7_base_raw).abs().mean().detach().item()) \
                        if p7_base_raw is not None else 0.0
                    drop_frac = float(p7_drop_mask.float().mean().item()) if p7_drop_mask is not None else 0.0
                    logging.info('P7-DIAG step=%d loss=%.4f spk_aux=%s raw_delta=%.4e effective_delta=%.4e drop_frac=%.3f',
                                 self._p7_diag_counter, float(loss.item()),
                                 ('%.4f' % aux_p7_spk_loss) if aux_p7_spk_loss is not None else 'off',
                                 raw_delta, effective_delta, drop_frac)

        # P12-DIRECTION: rich diagnostic logging (every 100 steps, rank 0 only,
        # gated by a global step counter to avoid log spam).
        if (self.training and e2v_cond is not None
                and not hasattr(self, '_p12_diag_counter')):
            self._p12_diag_counter = 0
        if self.training and e2v_cond is not None:
            self._p12_diag_counter += 1
            # NOTE 2026-07-14 BUGFIX: `device` here is NOT a torch.device object.
            # Upstream train_utils.py:batch_forward sets `device = int(os.environ
            # .get('LOCAL_RANK', 0))` (a plain int, GPU index) for torch_ddp
            # training -- every existing chain_cond/delta_cond code path in this
            # file only ever does `.to(device)` with it (which PyTorch accepts
            # for both int and torch.device), never `.type`. My original
            # `device.type == 'cuda'` guard assumed device was a torch.device and
            # crashed with `AttributeError: 'int' object has no attribute 'type'`
            # on every rank at the first training step. Removed the guard --
            # this diagnostic log only runs inside model.training (train loop is
            # always CUDA in this project), so the check was redundant anyway.
            if self._p12_diag_counter % 100 == 0:
                # Only rank 0 logs (DDP: all ranks have same e2v stats due to
                # synchronized data, but logging from all ranks is spam).
                if not dist.is_initialized() or dist.get_rank() == 0:
                    e2v_abs = float(e2v_cond.abs().max().item())
                    dropped = float((e2v_cond.abs().sum(dim=1) == 0).float().mean().item()) \
                        if self.condition_dropout_rate > 0 else 0.0
                    probe_abs = float(self.direction_probe.weight.abs().max().item()) \
                        if self.direction_probe is not None else 0.0
                    logging.info(
                        "P12-DIAG step=%d loss=%.4f dir_loss=%s e2v_abs_max=%.4e "
                        "dropped_frac=%.3f probe_abs_max=%.4e e2v_dim=%d",
                        self._p12_diag_counter, float(loss.item()),
                        ("%.4f" % aux_direction_loss) if aux_direction_loss is not None else "off",
                        e2v_abs, dropped, probe_abs, self.e2v_dim)

        return {'loss': loss}

    @torch.inference_mode()
    def inference(self,
                  token,
                  token_len,
                  prompt_token,
                  prompt_token_len,
                  prompt_feat,
                  prompt_feat_len,
                  embedding,
                  streaming,
                  finalize,
                  flow_chain_token=None,
                  flow_chain_token_len=None,
                  flow_chain_frame_mask=None,
                  flow_delta=None,
                  flow_chain_scale=1.0,
                  e2v_class_id=None,
                  e2v_scale=1.0):
        assert token.shape[0] == 1
        # xvec projection. P7 uses the same e2v_class_id knob at inference to
        # warp the 192-d reference/neutral spk embedding before CV3's native
        # affine projection.
        if getattr(self, 'use_p7_spk_warp', False) and e2v_class_id is not None:
            cid = e2v_class_id.to(token.device) if torch.is_tensor(e2v_class_id) \
                else torch.tensor([e2v_class_id], device=token.device, dtype=torch.long)
            embedding, _, _, _ = self._apply_p7_spk_warp(embedding, cid, training=False)
        else:
            embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)

        # E2-FLOW: encode emotion-intent prosody chain into a global condition.
        # Backward compatible: chain disabled or no token -> chain_cond=None ->
        # decoder behaves exactly as upstream.
        chain_cond = None
        if getattr(self, 'use_flow_chain', False) and self.flow_chain_embed is not None \
                and flow_chain_token is not None:
            ids = flow_chain_token.to(token.device)
            if flow_chain_token_len is None:
                flow_chain_token_len = torch.tensor([ids.size(1)], device=token.device)
            emb = self.flow_chain_embed(torch.clamp(ids, min=0))  # [B, L, D]
            m = (~make_pad_mask(flow_chain_token_len.to(token.device), ids.size(1))).unsqueeze(-1).to(emb.dtype)
            chain_cond = (emb * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)  # [B, D]
            # P2a: subtract learnable neutral baseline (mirror training path).
            chain_cond = chain_cond - self.flow_chain_neutral_anchor.to(chain_cond.dtype).unsqueeze(0)
            # NOTE: do NOT scale chain_cond here. DiT applies chain_in_norm(chain_cond),
            # so multiplying before LayerNorm is mostly cancelled. The effective
            # inference guidance must scale the projected chain contribution after
            # LayerNorm; see estimator.chain_guidance assignment below.

        # Effective chain guidance probe. DiT.forward applies:
        #   t = t + chain_guidance * chain_proj(chain_in_norm(chain_cond))
        # Scaling here is AFTER LayerNorm, so scale=2/5/20 actually changes the
        # chain contribution while keeping token / speaker / prompt conditions fixed.
        est = getattr(self.decoder, 'estimator', None)
        if est is not None and hasattr(est, 'chain_proj'):
            est.chain_guidance = float(flow_chain_scale)

        # P1: numeric Delta condition. flow_delta is a pre-computed [B, delta_dim] vector
        # (target-vs-neutral DSP offset, z-scored). Backward compatible: disabled or
        # flow_delta=None -> delta_cond=None -> decoder behaves exactly as upstream.
        delta_cond = None
        if getattr(self, 'use_flow_delta', False) and flow_delta is not None:
            delta_cond = flow_delta.to(token.device).to(embedding.dtype)

        # P12-DIRECTION: e2v class condition for inference (no condition dropout
        # at inference). e2v_class_id is an int (0=neutral..6) passed in by the
        # synth driver. Backward compatible: disabled or e2v_class_id=None ->
        # e2v_cond=None -> decoder behaves as upstream.
        e2v_cond = None
        if getattr(self, 'use_e2v_conditioning', False) and self.e2v_embed is not None and e2v_class_id is not None:
            cid = e2v_class_id.to(token.device) if torch.is_tensor(e2v_class_id) \
                else torch.tensor([e2v_class_id], device=token.device, dtype=torch.long)
            e2v_cond = self.e2v_embed(torch.clamp(cid, min=0, max=self.e2v_num_classes - 1))  # [B, e2v_dim]
            # e2v_scale: listening-test scale sweep knob (mirrors flow_chain_scale
            # above). e2v_proj (DiT.py, zero-init Linear, no norm in between) is
            # applied to e2v_cond directly, so scaling the embedding vector here
            # linearly scales the e2v_proj(e2v_cond) contribution added onto t
            # (up to e2v_proj.bias, which is also zero-init and stays small).
            if e2v_scale != 1.0:
                e2v_cond = e2v_cond * float(e2v_scale)

        # P16: preserve the generated segment's read-only speech_token IDs for
        # deploy-time delta prediction. Prompt tokens are conditioning context;
        # their delta is zero-padded below.
        target_token_ids, target_token_len = token, token_len

        # concat text and prompt_text
        token, token_len = torch.concat([prompt_token, token], dim=1), prompt_token_len + token_len
        mask = (~make_pad_mask(token_len)).unsqueeze(-1).to(embedding)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        # text encode
        if finalize is True:
            h = self.pre_lookahead_layer(token)
        else:
            h = self.pre_lookahead_layer(token[:, :-self.pre_lookahead_len], context=token[:, -self.pre_lookahead_len:])
        h = h.repeat_interleave(self.token_mel_ratio, dim=1)
        mel_len1, mel_len2 = prompt_feat.shape[1], h.shape[1] - prompt_feat.shape[1]
        if getattr(self, 'use_p16_token_delta', False):
            gen_delta = self._predict_p16_token_delta(
                target_token_ids, target_token_len, mel_len2, token.device, dtype=h.dtype)
            if mel_len1 > 0:
                prompt_delta = gen_delta.new_zeros(gen_delta.size(0), mel_len1, gen_delta.size(2))
                delta_cond = torch.cat([prompt_delta, gen_delta], dim=1)
            else:
                delta_cond = gen_delta
        if chain_cond is not None and flow_chain_frame_mask is not None:
            fm = flow_chain_frame_mask.to(device=token.device, dtype=chain_cond.dtype)
            if fm.dim() == 1:
                fm = fm.unsqueeze(0)
            if fm.size(1) < h.size(1):
                fm = F.pad(fm, (0, h.size(1) - fm.size(1)), value=0.0)
            fm = fm[:, :h.size(1)]
            chain_cond = chain_cond.unsqueeze(1) * fm.unsqueeze(-1)

        # get conditions
        conds = torch.zeros([1, mel_len1 + mel_len2, self.output_size], device=token.device).to(h.dtype)
        conds[:, :mel_len1] = prompt_feat
        conds = conds.transpose(1, 2)

        mask = (~make_pad_mask(torch.tensor([mel_len1 + mel_len2]))).to(h)
        feat, _ = self.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mask.unsqueeze(1),
            spks=embedding,
            cond=conds,
            n_timesteps=10,
            streaming=streaming,
            chain_cond=chain_cond,
            delta_cond=delta_cond,
            e2v_cond=e2v_cond,
        )
        feat = feat[:, :, mel_len1:]
        assert feat.shape[2] == mel_len2
        return feat.float(), None


if __name__ == '__main__':
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    from hyperpyyaml import load_hyperpyyaml
    with open('./pretrained_models/Fun-CosyVoice3-0.5B/cosyvoice3.yaml', 'r') as f:
        configs = load_hyperpyyaml(f, overrides={'llm': None, 'hift': None})
    model = configs['flow']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()
    max_len = 10 * model.decoder.estimator.static_chunk_size
    chunk_size = model.decoder.estimator.static_chunk_size
    context_size = model.pre_lookahead_layer.pre_lookahead_len
    token = torch.randint(0, 6561, size=(1, max_len)).to(device)
    token_len = torch.tensor([max_len]).to(device)
    prompt_token = torch.randint(0, 6561, size=(1, chunk_size)).to(device)
    prompt_token_len = torch.tensor([chunk_size]).to(device)
    prompt_feat = torch.rand(1, chunk_size * 2, 80).to(device)
    prompt_feat_len = torch.tensor([chunk_size * 2]).to(device)
    prompt_embedding = torch.rand(1, 192).to(device)
    pred_gt, _ = model.inference(token, token_len, prompt_token, prompt_token_len, prompt_feat, prompt_feat_len, prompt_embedding, streaming=True, finalize=True)
    for i in range(0, max_len, chunk_size):
        finalize = True if i + chunk_size + context_size >= max_len else False
        pred_chunk, _ = model.inference(token[:, :i + chunk_size + context_size], torch.tensor([token[:, :i + chunk_size + context_size].shape[1]]).to(device),
                                        prompt_token, prompt_token_len, prompt_feat, prompt_feat_len, prompt_embedding, streaming=True, finalize=finalize)
        pred_chunk = pred_chunk[:, :, i * model.token_mel_ratio:]
        print((pred_gt[:, :, i * model.token_mel_ratio: i * model.token_mel_ratio + pred_chunk.shape[2]] - pred_chunk).abs().max().item())
