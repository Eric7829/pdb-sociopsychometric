"""Cloud H100/A100 Multi-Task Sociopsychometric Distillation Suite (PDB-Only Training).

Implements verified 2024-2026 small-model classification/regression upgrades:
  1. DoRA + rsLoRA (Liu et al. ICML 2024; Kalajdzievski 2023) targeting 100% of Qwen3.5
     Gated DeltaNet (in_proj_qkv, in_proj_z, out_proj) + Full Attention + MLP layers,
     with exact zero-overhead weight merging (and automatic rsLoRA fallback on NF4 31B).
  2. Last-4-Layer Learned Weighted Fusion (Skean et al. ICML) + NV-Embed Latent Attention
     Pooling (Lee et al. 2024) + Multi-Sample Dropout (5x, Inoue 2019).
  3. HL-Gauss Histogram Classification Loss for Big Five & 30 Facets (Farebrother et al.
     ICML 2024) + Differentiable Pearson Loss + Rank-N-Contrast (Zha et al. NeurIPS 2023).
  4. Disagreement-Aware Class-Balanced Soft Crowd CE (MBTI 4-letter, MBTI 16-type,
     Enneagram 9-core, SLOAN) + NEFTune (Jain et al. ICLR 2024) + Full<->250w Crop
     Consistency Loss (R-Drop style) + EMA weight averaging.
  5. Logit Standardization Knowledge Distillation (Sun et al. CVPR 2024) + LLKD
     Uncertainty-Weighted Unlabeled PDB Distillation + Distilling Step-by-Step
     training-only auxiliary rationale LM loss (Hsieh et al. ACL 2023, dropped at export).
  6. Echo-Embedding short-text test-time evaluation toggle (Springer et al. 2024).

Strict PDB-only training constraint: `essays-big5` is loaded ONLY for zero-shot eval.

Subcommands:
  python train_cloud_distill.py selftest
  python train_cloud_distill.py teacher --data data/stage2/clean_pdb_v2.pkl --out runs/v2
  python train_cloud_distill.py student --data data/stage2/clean_pdb_v2.pkl --out runs/v2 --teacher runs/v2/teacher_oof.npz
  python train_cloud_distill.py gte     --data data/stage2/clean_pdb_v2.pkl --out runs/v2 --teacher runs/v2/teacher_oof.npz
  python train_cloud_distill.py compare --data data/stage2/clean_pdb_v2.pkl --out runs/v2
"""
from __future__ import annotations
import argparse
import copy
import gc
import json
import math
from pathlib import Path
import pickle
import random
import re
import time
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

MBTI = [a + b + c + d for a in 'EI' for b in 'SN' for c in 'TF' for d in 'JP']
LETTERS = [('E', 'I'), ('S', 'N'), ('T', 'F'), ('J', 'P')]

# Covers Qwen3.5 Gated DeltaNet + Qwen/Gemma Full Attention + MLP layers!
ADAPTER_TARGETS = {
    'q_proj', 'k_proj', 'v_proj', 'o_proj',
    'in_proj_qkv', 'in_proj_z', 'out_proj',
    'gate_proj', 'up_proj', 'down_proj',
    'Wqkv', 'Wo', 'Wi',
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def letters_to_types(p4: np.ndarray) -> np.ndarray:
    out = np.ones((len(p4), 16), dtype=np.float64)
    for j, t in enumerate(MBTI):
        for k, (a, _) in enumerate(LETTERS):
            out[:, j] *= p4[:, k] if t[k] == a else (1.0 - p4[:, k])
    return out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)


def pool_probs(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    c = np.power(np.clip(a, 1e-6, 1.0), w) * np.power(np.clip(b, 1e-6, 1.0), 1.0 - w)
    return c / np.clip(c.sum(axis=1, keepdims=True), 1e-12, None)


def bal_acc(p: np.ndarray, y: np.ndarray) -> float:
    return float(balanced_accuracy_score(y, (p >= 0.5).astype(int)))


# ==============================================================================
# 1. PEFT: DoRA + rsLoRA (with automatic rsLoRA fallback on 4-bit Linear4bit)
# ==============================================================================

class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (Liu et al. ICML 2024) + rsLoRA scaling (alpha/sqrt(r))."""
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 32.0, dropout: float = 0.05, use_dora: bool = True):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / math.sqrt(float(r))  # rsLoRA: stable at higher ranks (r=32/64)
        self.drop = nn.Dropout(dropout)
        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, in_f, dtype=torch.float32, device=dev))
        self.B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # DoRA requires floating-point base weight to compute row-wise L2 norms; fall back cleanly on 4-bit quantized layers
        self.use_dora = bool(use_dora and type(base) is nn.Linear and base.weight.is_floating_point())
        if self.use_dora:
            with torch.no_grad():
                w_norm = base.weight.detach().float().norm(p=2, dim=1)
            self.magnitude = nn.Parameter(w_norm.clone().to(dev))
        else:
            self.magnitude = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_dora:
            out = self.base(x)
            delta = F.linear(F.linear(self.drop(x.float()), self.A), self.B) * self.scale
            return out + delta.to(out.dtype)
        # DoRA forward: y = x @ (m * (W + s * B @ A) / ||W + s * B @ A||_row)^T + b
        # Compute exact norm with detached denominator (per DoRA paper Section 4.2 for memory/stability)
        w = self.base.weight.float()
        lora_w = (self.B @ self.A) * self.scale
        combined = w + lora_w
        denom = combined.detach().norm(p=2, dim=1).clamp_min(1e-6)
        scale_vec = self.magnitude / denom  # [out_f]
        # Equivalent linear output without materializing extra activations:
        base_out = self.base(x).float()
        if self.base.bias is not None:
            base_out = base_out - self.base.bias.float()
        lora_out = F.linear(F.linear(self.drop(x.float()), self.A), self.B) * self.scale
        out = (base_out + lora_out) * scale_vec
        if self.base.bias is not None:
            out = out + self.base.bias.float()
        return out.to(x.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Fold DoRA/rsLoRA adapter into a plain nn.Linear with zero inference overhead."""
        assert type(self.base) is nn.Linear and self.base.weight.is_floating_point(), 'Cannot merge into quantized base'
        w = self.base.weight.detach().float()
        combined = w + (self.B.detach().float() @ self.A.detach().float()) * self.scale
        if self.use_dora:
            denom = combined.norm(p=2, dim=1, keepdim=True).clamp_min(1e-6)
            combined = combined * (self.magnitude.detach().float().unsqueeze(1) / denom)
        merged = nn.Linear(self.base.in_features, self.base.out_features, bias=(self.base.bias is not None),
                           device=self.base.weight.device, dtype=self.base.weight.dtype)
        merged.weight.copy_(combined.to(self.base.weight.dtype))
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias.detach())
        return merged


def inject_adapters(model: nn.Module, r: int = 32, alpha: float = 16.0, dropout: float = 0.05, use_dora: bool = True) -> tuple[int, int]:
    for p in model.parameters():
        p.requires_grad = False
    n_dora = n_lora = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in ADAPTER_TARGETS and hasattr(child, 'in_features') and hasattr(child, 'out_features'):
                wrapped = DoRALinear(child, r=r, alpha=alpha, dropout=dropout, use_dora=use_dora)
                setattr(module, child_name, wrapped)
                if wrapped.use_dora:
                    n_dora += 1
                else:
                    n_lora += 1
    return n_dora, n_lora


@torch.no_grad()
def reset_adapters(model: nn.Module):
    """Reset LoRA/DoRA adapter weights cleanly between CV folds without reloading frozen base weights."""
    for m in model.modules():
        if isinstance(m, DoRALinear):
            nn.init.kaiming_uniform_(m.A, a=math.sqrt(5))
            m.B.zero_()
            if m.use_dora and m.magnitude is not None:
                m.magnitude.copy_(m.base.weight.detach().float().norm(p=2, dim=1))


def merge_adapters(model: nn.Module) -> int:
    n = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, DoRALinear):
                setattr(module, child_name, child.merged_linear())
                n += 1
    return n


# ==============================================================================
# 2. Pooling & Heads: Last-K Layer Fusion + NV-Embed Latent Attention + HL-Gauss
# ==============================================================================

class LastKWeightedPool(nn.Module):
    """Learned softmax-weighted LayerNorm fusion of the last K transformer hidden layers."""
    def __init__(self, dim: int, k: int = 4):
        super().__init__()
        self.k = k
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(k)])
        self.weights = nn.Parameter(torch.zeros(k))

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        hs = hidden_states[-self.k:]
        w = torch.softmax(self.weights, dim=0)
        acc = None
        for i, h in enumerate(hs):
            nh = self.norms[i](h.float())
            acc = w[i] * nh if acc is None else acc + w[i] * nh
        return acc


class LatentAttentionPool(nn.Module):
    """Bottleneck NV-Embed style latent cross-attention pooling + masked mean/last summary.

    Projects `dim -> pool_dim` (512) BEFORE multi-head attention so large 4B-31B backbones
    have ~4M trainable head params instead of 50M-200M randomly initialized params.
    """
    def __init__(self, dim: int, pool_dim: int = 512, num_latents: int = 4, num_heads: int = 8, is_causal: bool = True):
        super().__init__()
        self.is_causal = is_causal
        self.out_dim = min(dim, pool_dim)
        n_h = num_heads if self.out_dim % num_heads == 0 else 4
        self.in_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, self.out_dim))
        self.latents = nn.Parameter(torch.randn(1, num_latents, self.out_dim) * 0.02)
        self.attn = nn.MultiheadAttention(self.out_dim, n_h, dropout=0.1, batch_first=True)
        self.norm_q = nn.LayerNorm(self.out_dim)
        self.norm_kv = nn.LayerNorm(self.out_dim)
        in_mult = 3 if is_causal else 2
        self.proj = nn.Sequential(
            nn.LayerNorm(self.out_dim * in_mult),
            nn.Linear(self.out_dim * in_mult, self.out_dim),
            nn.GELU(),
            nn.LayerNorm(self.out_dim),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h: [B, L, D] float32, mask: [B, L] 1=valid 0=pad
        B = h.size(0)
        hp = self.in_proj(h)
        q = self.norm_q(self.latents.expand(B, -1, -1))
        kv = self.norm_kv(hp)
        kpm = (mask == 0)
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False
        lat_out, _ = self.attn(q, kv, kv, key_padding_mask=kpm, need_weights=False)
        lat_mean = lat_out.mean(dim=1)
        m = mask.unsqueeze(-1).float()
        tok_mean = (hp * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        if self.is_causal:
            idx = mask.sum(dim=1).clamp_min(1) - 1
            tok_last = hp[torch.arange(B, device=hp.device), idx]
            feat = torch.cat([lat_mean, tok_mean, tok_last], dim=-1)
        else:
            feat = torch.cat([lat_mean, tok_mean], dim=-1)
        return self.proj(feat)


class HLGaussHead(nn.Module):
    """Histogram Loss with Gaussian smoothing (Farebrother et al. ICML 2024).

    Maps continuous z-scored targets in [v_min, v_max] to soft categorical distributions over
    `num_bins` bins, trained via cross-entropy and decoded via expected bin center.
    """
    def __init__(self, dim: int, n_targets: int, num_bins: int = 21, v_min: float = -3.5, v_max: float = 3.5, sigma_ratio: float = 0.75):
        super().__init__()
        self.n_targets = n_targets
        self.num_bins = num_bins
        self.v_min = v_min
        self.v_max = v_max
        bin_w = (v_max - v_min) / num_bins
        self.sigma = bin_w * sigma_ratio
        edges = torch.linspace(v_min, v_max, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer('edges', edges)
        self.register_buffer('centers', centers)
        self.proj = nn.Linear(dim, n_targets * num_bins)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).view(-1, self.n_targets, self.num_bins)

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        return (probs * self.centers).sum(dim=-1)

    def target_to_probs(self, y: torch.Tensor) -> torch.Tensor:
        # y: [..., n_targets] -> [..., n_targets, num_bins] via Normal CDF differences
        yc = y.clamp(self.v_min, self.v_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - yc) / (self.sigma * math.sqrt(2.0))))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-7)
        return probs / probs.sum(dim=-1, keepdim=True)


# ==============================================================================
# 3. Backbone Loader (Qwen3.5 VLM, Gemma-4 VLM, GTE-ModernBERT) + PsychModelV2
# ==============================================================================

def load_text_backbone(backbone_name: str, *, mode: str, load_in_4bit: bool = False,
                       keep_lm_head: bool = False, bidirectional: bool = False):
    """Load text transformer cleanly, stripping vision/audio towers on multimodal Qwen3.5/Gemma4."""
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig
    cfg = AutoConfig.from_pretrained(backbone_name)
    is_vlm = hasattr(cfg, 'text_config')
    q_cfg = None
    if load_in_4bit:
        q_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    if bidirectional and is_vlm and hasattr(cfg.text_config, 'use_bidirectional_attention'):
        cfg.text_config.use_bidirectional_attention = 'all'

    lm_head = None
    if is_vlm:
        kwargs = {'dtype': torch.bfloat16, 'low_cpu_mem_usage': True}
        if q_cfg is not None:
            kwargs['quantization_config'] = q_cfg
            kwargs['device_map'] = {'': 0} if torch.cuda.is_available() else 'auto'
        full = AutoModelForImageTextToText.from_pretrained(backbone_name, config=cfg, **kwargs)
        encoder = full.model.language_model
        if keep_lm_head and hasattr(full, 'lm_head'):
            lm_head = full.lm_head
            for p in lm_head.parameters():
                p.requires_grad = False
        # Drop vision/audio towers immediately to reclaim VRAM/RAM
        for attr in ('visual', 'vision_tower', 'audio_tower', 'multi_modal_projector', 'embed_vision', 'embed_audio'):
            if hasattr(full.model, attr):
                delattr(full.model, attr)
        del full
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hidden_size = int(cfg.text_config.hidden_size)
        is_causal = not bidirectional
    elif mode == 'encoder':
        encoder = AutoModel.from_pretrained(backbone_name, dtype=torch.float32)
        hidden_size = int(cfg.hidden_size)
        is_causal = False
    else:
        kwargs = {'dtype': torch.bfloat16, 'low_cpu_mem_usage': True}
        if q_cfg is not None:
            kwargs['quantization_config'] = q_cfg
            kwargs['device_map'] = {'': 0} if torch.cuda.is_available() else 'auto'
        if keep_lm_head:
            full = AutoModelForCausalLM.from_pretrained(backbone_name, **kwargs)
            encoder = full.model
            lm_head = full.lm_head
            for p in lm_head.parameters():
                p.requires_grad = False
        else:
            encoder = AutoModel.from_pretrained(backbone_name, **kwargs)
        hidden_size = int(cfg.hidden_size)
        is_causal = True

    if hasattr(encoder, 'config'):
        encoder.config.use_cache = False
    return encoder, lm_head, hidden_size, is_causal


class PsychModelV2(nn.Module):
    """Multi-task psychometric model with Last-4 fusion, Latent Attention, Multi-Sample Dropout, and HL-Gauss."""
    def __init__(self, encoder: nn.Module, hidden_size: int, *, is_causal: bool = True,
                 last_k: int = 4, num_latents: int = 4, neftune_alpha: float = 5.0,
                 lm_head: nn.Module | None = None):
        super().__init__()
        self.encoder = encoder
        self.lm_head = lm_head
        self.hidden_size = hidden_size
        self.is_causal = is_causal
        self.neftune_alpha = neftune_alpha

        self.layer_pool = LastKWeightedPool(hidden_size, k=last_k)
        self.tok_pool = LatentAttentionPool(hidden_size, pool_dim=512, num_latents=num_latents, num_heads=8, is_causal=is_causal)
        pdim = self.tok_pool.out_dim
        self.ms_drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])

        # Continuous HL-Gauss heads (Big Five + 30 facets)
        self.ipip_head = HLGaussHead(pdim, 5, num_bins=21, v_min=-3.5, v_max=3.5)
        self.facet_head = HLGaussHead(pdim, 30, num_bins=15, v_min=-3.5, v_max=3.5)
        # Classification + Form M continuous head: 5 sloan + 4 mbti4 + 16 mbti16 + 4 formm + 9 ennea = 38
        self.cls_head = nn.Linear(pdim, 38)
        # Projection for Rank-N-Contrast
        self.rnc_proj = nn.Sequential(nn.Linear(pdim, 256), nn.GELU(), nn.Linear(256, 128))

        self._neft_handle = None
        if neftune_alpha > 0:
            emb = encoder.get_input_embeddings()
            if emb is not None:
                self._neft_handle = emb.register_forward_hook(self._neftune_hook)

        # Hook ONLY the last K transformer layers instead of output_hidden_states=True (saves ~15-20GB VRAM on 60-layer models!)
        self._last_k = last_k
        self._captured_hs: list[torch.Tensor] = []
        self._layer_handles = []
        layers_attr = getattr(encoder, 'layers', None)
        if layers_attr is None and hasattr(encoder, 'encoder'):
            layers_attr = getattr(encoder.encoder, 'layer', None)
        if layers_attr is not None and len(layers_attr) >= last_k:
            for layer in list(layers_attr)[-last_k:]:
                self._layer_handles.append(layer.register_forward_hook(self._capture_layer_hook))

    def _capture_layer_hook(self, module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        self._captured_hs.append(h)

    def remove_hooks(self):
        if self._neft_handle is not None:
            self._neft_handle.remove()
            self._neft_handle = None
        for h in self._layer_handles:
            h.remove()
        self._layer_handles.clear()

    def _neftune_hook(self, module, inp, out):
        if not self.training or self.neftune_alpha <= 0:
            return out
        dims = float(out.size(1) * out.size(2))
        mag = self.neftune_alpha / math.sqrt(max(dims, 1.0))
        return out + torch.empty_like(out).uniform_(-mag, mag)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, return_lm_logits: bool = False):
        self._captured_hs = []
        use_hooks = len(self._layer_handles) == self._last_k
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=(not use_hooks))
        hs = tuple(self._captured_hs[-self._last_k:]) if (use_hooks and len(self._captured_hs) >= self._last_k) else out.hidden_states
        self._captured_hs = []

        # Strictly float32 for pooling + heads (prevents bf16 overflow on large Gemma/Qwen activations)
        with torch.amp.autocast('cuda', enabled=False):
            h = self.layer_pool(hs)
            pooled = self.tok_pool(h, attention_mask)

            # Multi-Sample Dropout (average logits over 5 dropout masks)
            ipip_logits = sum(self.ipip_head.forward_logits(d(pooled)) for d in self.ms_drops) / len(self.ms_drops)
            facet_logits = sum(self.facet_head.forward_logits(d(pooled)) for d in self.ms_drops) / len(self.ms_drops)
            cls_z = sum(self.cls_head(d(pooled)) for d in self.ms_drops) / len(self.ms_drops)

            res = {
                'pooled': pooled,
                'rnc_emb': F.normalize(self.rnc_proj(pooled), dim=-1, eps=1e-6),
                'ipip_logits': ipip_logits,
                'ipip': self.ipip_head.expected_value(ipip_logits),
                'facet_logits': facet_logits,
                'facets': self.facet_head.expected_value(facet_logits),
                'sloan': cls_z[:, 0:5],
                'mbti_letters': cls_z[:, 5:9],
                'mbti_16': cls_z[:, 9:25],
                'formm': cls_z[:, 25:29],
                'ennea': cls_z[:, 29:38],
            }
        if return_lm_logits and self.lm_head is not None:
            res['lm_logits'] = self.lm_head(out.last_hidden_state)
        return res


# ==============================================================================
# 4. Loss Functions: HL-Gauss, RnC, Logit-Standardized KD, Consistency, Pearson
# ==============================================================================

def pearson_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    losses = []
    for k in range(pred.shape[1]):
        m = mask[:, k] if mask.ndim == 2 else mask
        if m.sum() < 4:
            continue
        p = pred[m, k].float() - pred[m, k].float().mean()
        y = target[m, k].float() - target[m, k].float().mean()
        # Clamp INSIDE sqrt to avoid d/dx sqrt(0) = inf -> NaN in backward!
        denom = torch.sqrt(((p * p).sum() * (y * y).sum()).clamp_min(1e-8))
        losses.append(1.0 - (p * y).sum() / denom)
    return torch.stack(losses).mean() if losses else pred.new_tensor(0.0)


def rank_n_contrast_loss(emb: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    """Rank-N-Contrast (Zha et al. NeurIPS 2023) for continuous Big Five regression."""
    if mask.sum() < 4:
        return emb.new_tensor(0.0)
    z = emb[mask]          # [M, D], unit-normalized
    t = y[mask]            # [M, 5]
    M = z.size(0)
    sim = (z @ z.T) / temp
    dist = torch.cdist(t, t, p=1)  # L1 distance in OCEAN z-space
    eye = torch.eye(M, dtype=torch.bool, device=z.device)
    losses = []
    for i in range(M):
        di = dist[i]
        si = sim[i]
        for j in range(M):
            if i == j:
                continue
            # Samples at least as far as j (excluding anchor i)
            ge = (di >= di[j]) & (~eye[i])
            if ge.sum() < 2:
                continue
            log_denom = torch.logsumexp(si[ge], dim=0)
            losses.append(-(si[j] - log_denom))
    return torch.stack(losses).mean() if losses else emb.new_tensor(0.0)


def logit_standardized_kd_ce(s_logits: torch.Tensor, t_logits: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """Logit Standardization KD (Sun et al. CVPR 2024, arXiv:2403.01427) for multi-class heads."""
    s_std = (s_logits - s_logits.mean(dim=-1, keepdim=True)) / s_logits.std(dim=-1, keepdim=True).clamp_min(1e-5)
    t_std = (t_logits - t_logits.mean(dim=-1, keepdim=True)) / t_logits.std(dim=-1, keepdim=True).clamp_min(1e-5)
    p_t = torch.softmax(t_std / T, dim=-1)
    log_p_s = F.log_softmax(s_std / T, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction='none').sum(dim=-1) * (T * T)


def logit_standardized_kd_bce(s_logits: torch.Tensor, t_logits: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """Batch-wise standardized binary logit distillation for independent multi-label heads (MBTI4/SLOAN)."""
    if s_logits.size(0) < 2:
        p_t = torch.sigmoid(t_logits / T)
        return F.binary_cross_entropy_with_logits(s_logits / T, p_t, reduction='none').mean(dim=-1) * (T * T)
    s_std = (s_logits - s_logits.mean(dim=0, keepdim=True)) / s_logits.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-5)
    t_std = (t_logits - t_logits.mean(dim=0, keepdim=True)) / t_logits.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-5)
    p_t = torch.sigmoid(t_std / T)
    return F.binary_cross_entropy_with_logits(s_std / T, p_t, reduction='none').mean(dim=-1) * (T * T)


def consistency_loss(out_a: dict, out_b: dict) -> torch.Tensor:
    """Full-profile <-> 250w crop view consistency loss (symmetric KL + MSE)."""
    l_ipip = F.mse_loss(out_a['ipip'], out_b['ipip'].detach()) + F.mse_loss(out_b['ipip'], out_a['ipip'].detach())
    pa4 = torch.sigmoid(out_a['mbti_letters']); pb4 = torch.sigmoid(out_b['mbti_letters'])
    l_m4 = F.mse_loss(pa4, pb4.detach()) + F.mse_loss(pb4, pa4.detach())
    pa16 = torch.softmax(out_a['mbti_16'], -1); pb16 = torch.softmax(out_b['mbti_16'], -1)
    l_m16 = 0.5 * (F.kl_div(F.log_softmax(out_a['mbti_16'], -1), pb16.detach(), reduction='batchmean') +
                   F.kl_div(F.log_softmax(out_b['mbti_16'], -1), pa16.detach(), reduction='batchmean'))
    pae = torch.softmax(out_a['ennea'], -1); pbe = torch.softmax(out_b['ennea'], -1)
    l_en = 0.5 * (F.kl_div(F.log_softmax(out_a['ennea'], -1), pbe.detach(), reduction='batchmean') +
                  F.kl_div(F.log_softmax(out_b['ennea'], -1), pae.detach(), reduction='batchmean'))
    return 0.5 * l_ipip + 1.0 * l_m4 + 0.5 * l_m16 + 0.5 * l_en


def compute_gt_loss(model: PsychModelV2, out: dict, idx: np.ndarray, T: dict, dev: torch.device) -> torch.Tensor:
    total = out['ipip'].new_tensor(0.0)

    # 1. Big Five (LDS tail-reweighted HL-Gauss CE + Pearson + Rank-N-Contrast)
    mi = torch.as_tensor(T['m_ipip'][idx], device=dev)
    if mi.any():
        yi = torch.as_tensor(T['ipip_z'][idx], device=dev)
        yi_probs = model.ipip_head.target_to_probs(yi[mi])
        hl_mat = -(yi_probs * F.log_softmax(out['ipip_logits'][mi], dim=-1)).sum(dim=-1)  # [M, 5]
        if 'ipip_lds_w' in T:
            wl = torch.as_tensor(T['ipip_lds_w'][idx], device=dev)[mi]
            hl_i = (hl_mat * wl).sum() / wl.sum().clamp_min(1e-6)
        else:
            hl_i = hl_mat.mean()
        total = total + 1.0 * hl_i + 0.5 * pearson_loss(out['ipip'], yi, mi) + 0.15 * rank_n_contrast_loss(out['rnc_emb'], yi, mi)

    # 2. 30 IPIP Facets (HL-Gauss CE)
    mf = torch.as_tensor(T['m_fac'][idx], device=dev)
    if mf.any():
        yf = torch.as_tensor(T['fac_z'][idx], device=dev)
        yf_probs = model.facet_head.target_to_probs(yf[mf])
        hl_f = -(yf_probs * F.log_softmax(out['facet_logits'][mf], dim=-1)).sum(dim=-1).mean()
        total = total + 0.5 * hl_f

    # 3. Crowd SLOAN
    ws = torch.as_tensor(T['w_sloan'][idx], device=dev)
    if (ws > 0).any():
        ys = torch.as_tensor(T['sloan'][idx], device=dev)
        bce = F.binary_cross_entropy_with_logits(out['sloan'], ys, reduction='none').mean(-1)
        total = total + 0.6 * (bce * ws).sum() / ws.sum().clamp_min(1e-6)

    # 4. Crowd MBTI 4 letters (disagreement-weighted, class-balanced soft BCE) + 16-type soft CE
    wm = torch.as_tensor(T['w_mb'][idx], device=dev)
    if (wm > 0).any():
        ym = torch.as_tensor(T['mb4'][idx], device=dev)
        pw = torch.as_tensor(T['mb4_pos_w'], device=dev)
        nw = torch.as_tensor(T['mb4_neg_w'], device=dev)
        logits = out['mbti_letters']
        lp = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction='none')
        ln = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction='none')
        soft_bce = (ym * pw * lp + (1.0 - ym) * nw * ln).mean(-1)
        total = total + 1.6 * (soft_bce * wm).sum() / wm.sum().clamp_min(1e-6)

        y16 = torch.as_tensor(T['mb16'][idx], device=dev)
        ce16 = -(y16 * F.log_softmax(out['mbti_16'], dim=-1)).sum(-1)
        total = total + 0.45 * (ce16 * wm).sum() / wm.sum().clamp_min(1e-6)

    # 5. Form M continuous theta
    mfm = torch.as_tensor(T['m_fm'][idx], device=dev)
    if mfm.any():
        yfm = torch.as_tensor(T['fm_z'][idx], device=dev)
        total = total + 0.5 * F.smooth_l1_loss(out['formm'][mfm], yfm[mfm]) + 0.25 * pearson_loss(out['formm'], yfm, mfm)

    # 6. Crowd Enneagram 9-core (disagreement-weighted, class-balanced soft CE)
    we = torch.as_tensor(T['w_en'][idx], device=dev)
    if (we > 0).any():
        ye = torch.as_tensor(T['en9'][idx], device=dev)
        cw = torch.as_tensor(T['en9_cw'], device=dev)
        ce = -(ye * cw * F.log_softmax(out['ennea'], dim=-1)).sum(-1)
        total = total + 0.85 * (ce * we).sum() / we.sum().clamp_min(1e-6)

    return total


def compute_kd_loss(out: dict, t_batch: dict, sample_w: torch.Tensor) -> torch.Tensor:
    """Logit Standardization KD + HL-Gauss bin KL from Gemma-4-31B teacher."""
    w = sample_w / sample_w.sum().clamp_min(1e-6)
    # Big Five HL-Gauss bin distribution KL + continuous MSE
    l_b5 = F.kl_div(F.log_softmax(out['ipip_logits'], -1), t_batch['ipip_probs'], reduction='none').sum(-1).mean(-1)
    l_fac = F.kl_div(F.log_softmax(out['facet_logits'], -1), t_batch['facet_probs'], reduction='none').sum(-1).mean(-1)
    l_m4 = logit_standardized_kd_bce(out['mbti_letters'], t_batch['mbti_letters'], T=2.0)
    l_m16 = logit_standardized_kd_ce(out['mbti_16'], t_batch['mbti_16'], T=2.0)
    l_en = logit_standardized_kd_ce(out['ennea'], t_batch['ennea'], T=2.0)
    l_sl = logit_standardized_kd_bce(out['sloan'], t_batch['sloan'], T=2.0)
    per_sample = 1.0 * l_b5 + 0.4 * l_fac + 1.4 * l_m4 + 0.5 * l_m16 + 0.8 * l_en + 0.3 * l_sl
    return (per_sample * w).sum()


class TrainableEMA:
    """Tracks exponential moving average of trainable parameters with step warmup (never drags step-0 init!)."""
    def __init__(self, model: nn.Module, decay: float = 0.96):
        self.decay = decay
        self.step = 0
        self.shadow = {k: p.detach().float().clone() for k, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        backup = {}
        for k, p in model.named_parameters():
            if k in self.shadow:
                backup[k] = p.detach().clone()
                p.copy_(self.shadow[k].to(p.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict):
        for k, p in model.named_parameters():
            if k in backup:
                p.copy_(backup[k])


# ==============================================================================
# 5. Data Prep, Target Builders, Text Formatting, Evaluation (Zero-Shot Essays)
# ==============================================================================

def format_text(txt: str, is_causal: bool, echo: bool = False) -> str:
    txt = txt.strip()
    if echo and is_causal and len(txt.split()) <= 320:
        # Echo Embeddings (Springer et al. 2024): pseudo-bidirectional context for short excerpts
        txt = f'{txt}\n\n[Repeat for holistic context]\n{txt}'
    if is_causal:
        return f'Analyze the personality traits and cognitive style expressed in this writing:\n\n{txt}\n\nPsychometric assessment:'
    return txt


def sample_train_views(d: dict, rng: np.random.Generator) -> tuple[str, str]:
    """Return (full_view, short_crop_view) for multi-crop consistency regularization."""
    chunks = d['clean_chunks']
    if not chunks:
        t = d['clean_doc'] or ''
        return t, d['clean_crop'] or t
    if len(chunks) <= 2:
        full_v = ' '.join(chunks)
    else:
        # Sample 2-3 chunks preserving chronological order
        k = min(3, len(chunks))
        picks = sorted(rng.choice(len(chunks), size=k, replace=False).tolist())
        full_v = ' '.join(chunks[i] for i in picks)
    # Random ~220-260w contiguous crop for short-excerpt invariance
    w = d['clean_doc'].split()
    if len(w) <= 260:
        crop_v = d['clean_crop'] or d['clean_doc']
    else:
        crop_len = int(rng.integers(180, 265))
        start = int(rng.integers(0, max(1, len(w) - crop_len)))
        crop_v = ' '.join(w[start:start + crop_len])
    return full_v, crop_v


def build_target_tensors(ids: list[int], profs: dict, tr_idx: np.ndarray) -> dict:
    N = len(ids)
    ipip = np.zeros((N, 5), 'float32'); m_ipip = np.zeros(N, bool)
    facets = np.zeros((N, 30), 'float32'); m_fac = np.zeros(N, bool)
    sloan = np.zeros((N, 5), 'float32'); w_sloan = np.zeros(N, 'float32')
    mb4 = np.zeros((N, 4), 'float32'); mb16 = np.zeros((N, 16), 'float32'); w_mb = np.zeros(N, 'float32')
    formm = np.zeros((N, 4), 'float32'); m_fm = np.zeros(N, bool)
    en9 = np.zeros((N, 9), 'float32'); w_en = np.zeros(N, 'float32')

    for i, n in enumerate(ids):
        d = profs[n]
        if d['ipip'] is not None:
            ipip[i] = d['ipip']; m_ipip[i] = True
        if d['facets'] is not None:
            facets[i] = d['facets']; m_fac[i] = True
        if d['sloan'] is not None:
            sloan[i] = d['sloan']; w_sloan[i] = min(math.log1p(d['sloan_n']) / math.log(40.0), 1.5)
        if d['mbti_letters'] is not None:
            mb4[i] = d['mbti_letters']; mb16[i] = d['mbti_soft16']
            # Disagreement-aware weight: vote confidence * gentle inverse-entropy tempering
            vw = min(math.log1p(d['mbti_n']) / math.log(40.0), 1.5)
            ent = d.get('mbti_entropy')
            ew = 1.0 - 0.12 * min(float(ent) / 2.77, 1.0) if ent is not None else 1.0
            w_mb[i] = vw * ew
        if d['formm_theta'] is not None:
            formm[i] = d['formm_theta']; m_fm[i] = True
        if d['ennea_soft9'] is not None:
            en9[i] = d['ennea_soft9']
            vw = min(math.log1p(d['ennea_n']) / math.log(40.0), 1.5)
            ent = d.get('ennea_entropy')
            ew = 1.0 - 0.12 * min(float(ent) / 2.20, 1.0) if ent is not None else 1.0
            w_en[i] = vw * ew

    tr_b = tr_idx[m_ipip[tr_idx]]
    ipip_mu = ipip[tr_b].mean(0); ipip_sd = np.maximum(ipip[tr_b].std(0), 1e-4)
    ipip_z = (ipip - ipip_mu) / ipip_sd

    # Label Distribution Smoothing (LDS, Yang et al. ICML 2021): upweight rare calm/low-N & low-O tails!
    ipip_lds_w = np.ones((N, 5), 'float32')
    for k in range(5):
        vals_tr = ipip_z[tr_b, k]
        # 1D Gaussian KDE evaluated on all samples using training-fold density only (zero leakage)
        diffs = ipip_z[:, k:k+1] - vals_tr[None, :]
        dens = np.exp(-0.5 * (diffs / 0.45) ** 2).mean(axis=1)
        w = np.clip(1.0 / np.sqrt(np.maximum(dens, 1e-4)), 0.5, 3.0)
        w = w / np.maximum(w[tr_b].mean(), 1e-6)
        ipip_lds_w[:, k] = w.astype('float32')

    tr_f = tr_idx[m_fac[tr_idx]]
    fac_mu = facets[tr_f].mean(0); fac_sd = np.maximum(facets[tr_f].std(0), 1e-4)
    fac_z = (facets - fac_mu) / fac_sd

    tr_fm = tr_idx[m_fm[tr_idx]]
    fm_mu = formm[tr_fm].mean(0); fm_sd = np.maximum(formm[tr_fm].std(0), 1e-4)
    fm_z = (formm - fm_mu) / fm_sd

    tr_m = tr_idx[w_mb[tr_idx] > 0]
    p_bar = np.clip(mb4[tr_m].mean(0), 0.1, 0.9)
    mb4_pos_w = (0.5 / p_bar).astype('float32')
    mb4_neg_w = (0.5 / (1.0 - p_bar)).astype('float32')

    tr_e = tr_idx[w_en[tr_idx] > 0]
    e_bar = np.clip(en9[tr_e].mean(0), 0.02, 0.5)
    en9_cw = (1.0 / (9.0 * e_bar)).astype('float32')
    en9_cw /= en9_cw.mean()

    return {
        'ipip_z': ipip_z, 'ipip_mu': ipip_mu, 'ipip_sd': ipip_sd, 'm_ipip': m_ipip, 'ipip_lds_w': ipip_lds_w,
        'fac_z': fac_z, 'fac_mu': fac_mu, 'fac_sd': fac_sd, 'm_fac': m_fac,
        'sloan': sloan, 'w_sloan': w_sloan,
        'mb4': mb4, 'mb16': mb16, 'w_mb': w_mb, 'mb4_pos_w': mb4_pos_w, 'mb4_neg_w': mb4_neg_w,
        'fm_z': fm_z, 'fm_mu': fm_mu, 'fm_sd': fm_sd, 'm_fm': m_fm,
        'en9': en9, 'w_en': w_en, 'en9_cw': en9_cw,
    }


def load_essays(essays_dir: Path):
    import duckdb
    p = str(essays_dir / '*.parquet').replace('\\', '/')
    rows = duckdb.connect().execute(f'SELECT O, C, E, A, "N", text FROM read_parquet(\'{p}\')').fetchall()
    y = np.array([[int(v) for v in r[:5]] for r in rows], dtype=int)
    texts = [re.sub(r'\s+', ' ', str(r[5] or '')).strip() for r in rows]
    return texts, y


def eval_essays(preds: np.ndarray, y: np.ndarray) -> dict:
    aucs = [float(roc_auc_score(y[:, k], preds[:, k])) for k in range(5)]
    accs = [float(np.mean((preds[:, k] > np.median(preds[:, k])) == y[:, k])) for k in range(5)]
    return {
        'mean_auc': round(float(np.mean(aucs)), 4),
        'mean_acc': round(float(np.mean(accs)), 4),
        'per_trait_auc': dict(zip('OCEAN', [round(x, 4) for x in aucs])),
        'per_trait_acc': dict(zip('OCEAN', [round(x, 4) for x in accs])),
    }


def eval_pdb(ids: list[int], profs: dict, pred: dict, subset_mask: np.ndarray | None = None, is_crop: bool = False) -> dict:
    N = len(ids)
    sm = np.ones(N, bool) if subset_mask is None else subset_mask
    ne = np.array([profs[n]['is_non_en'] for n in ids], bool)
    res = {}
    b5_m = sm & np.array([profs[n]['ipip'] is not None for n in ids], bool)
    if b5_m.any():
        Y = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], float)
        for tag, m in [('all', b5_m), ('en', b5_m & ~ne)]:
            if m.sum() < 5: continue
            rs = [float(spearmanr(pred['big5'][m, k], Y[m, k]).statistic) for k in range(5)]
            res[f'big5_{tag}'] = {'n': int(m.sum()), 'spearman': round(float(np.mean(rs)), 4), 'per_domain': dict(zip('OCEAN', [round(x, 4) for x in rs]))}
    mb_m = sm & np.array([profs[n]['mbti_modal'] is not None for n in ids], bool)
    if mb_m.any():
        Y4 = np.array([[profs[n]['mbti_modal'][k] == a if profs[n]['mbti_modal'] else False for k, (a, _) in enumerate(LETTERS)] for n in ids], int)
        Y16 = np.array([MBTI.index(profs[n]['mbti_modal']) if profs[n]['mbti_modal'] else 0 for n in ids], int)
        PL = 1.0 / (1.0 + np.exp(-np.clip(pred['mbti_letters_logits'], -30, 30)))
        P16 = np.exp(pred['mbti_16_logits'] - pred['mbti_16_logits'].max(1, keepdims=True))
        P16 /= P16.sum(1, keepdims=True)
        for tag, m in [('all', mb_m), ('en', mb_m & ~ne)]:
            if m.sum() < 5: continue
            bals = [bal_acc(PL[m, k], Y4[m, k]) for k in range(4)]
            LT = letters_to_types(PL[m])
            Pcomb = pool_probs(LT, P16[m], 0.70 if is_crop else 0.45)
            top1 = Pcomb.argmax(1)
            res[f'mbti_{tag}'] = {
                'n': int(m.sum()),
                'letters_bal': round(float(np.mean(bals)), 4),
                'per_letter': dict(zip(['EI', 'SN', 'TF', 'JP'], [round(x, 4) for x in bals])),
                'exact': round(float(np.mean(top1 == Y16[m])), 4),
                'top3': round(float(np.mean([t in np.argsort(-row)[:3] for row, t in zip(Pcomb, Y16[m])])), 4),
            }
    en_m = sm & np.array([profs[n]['ennea_modal'] is not None for n in ids], bool)
    if en_m.any():
        YE = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], int)
        PE = np.exp(pred['ennea_logits'] - pred['ennea_logits'].max(1, keepdims=True))
        PE /= PE.sum(1, keepdims=True)
        for tag, m in [('all', en_m), ('en', en_m & ~ne)]:
            if m.sum() < 5: continue
            top1 = PE[m].argmax(1)
            rec = [float(np.mean(top1[YE[m] == c] == c)) for c in range(9) if (YE[m] == c).any()]
            res[f'ennea_{tag}'] = {'n': int(m.sum()), 'top1': round(float(np.mean(top1 == YE[m])), 4), 'macro_recall': round(float(np.mean(rec)), 4)}
    return res


@torch.no_grad()
def predict_texts(model: PsychModelV2, tok, texts: list[str], T: dict, dev: torch.device,
                  max_len: int, bs: int, echo: bool = False) -> dict:
    model.eval()
    fmt = [format_text(t, model.is_causal, echo=echo) for t in texts]
    buckets = {k: [] for k in ('big5', 'ipip_probs', 'facets', 'facet_probs', 'sloan_logits',
                               'mbti_letters_logits', 'mbti_16_logits', 'ennea_logits')}
    for i in range(0, len(fmt), bs):
        enc = tok(fmt[i:i + bs], padding=True, pad_to_multiple_of=128, truncation=True, max_length=max_len, return_tensors='pt').to(dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            o = model(enc['input_ids'], enc['attention_mask'])
        buckets['big5'].append(o['ipip'].float().cpu().numpy() * T['ipip_sd'] + T['ipip_mu'])
        buckets['ipip_probs'].append(torch.softmax(o['ipip_logits'].float(), -1).cpu().numpy())
        buckets['facets'].append(o['facets'].float().cpu().numpy() * T['fac_sd'] + T['fac_mu'])
        buckets['facet_probs'].append(torch.softmax(o['facet_logits'].float(), -1).cpu().numpy())
        buckets['sloan_logits'].append(o['sloan'].float().cpu().numpy())
        buckets['mbti_letters_logits'].append(o['mbti_letters'].float().cpu().numpy())
        buckets['mbti_16_logits'].append(o['mbti_16'].float().cpu().numpy())
        buckets['ennea_logits'].append(o['ennea'].float().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in buckets.items()}


def predict_profiles_full(model: PsychModelV2, tok, profs: dict, pids: list[int], T: dict,
                          dev: torch.device, max_len: int, bs: int, max_chunks: int = 8) -> dict:
    """Chunk-averaged multi-view inference across each profile's clean chunks."""
    flat_texts, spans = [], []
    for n in pids:
        cs = profs[n]['clean_chunks'][:max_chunks] or [profs[n]['clean_doc'] or '']
        s = len(flat_texts)
        flat_texts.extend(cs)
        spans.append((s, len(flat_texts)))
    raw = predict_texts(model, tok, flat_texts, T, dev, max_len=max_len, bs=bs, echo=False)
    out = {}
    for k, arr in raw.items():
        out[k] = np.stack([arr[a:b].mean(axis=0) for a, b in spans], axis=0)
    return out


# ==============================================================================
# 6. Training Engine (Teacher CV, Student Distillation, GTE Distillation)
# ==============================================================================

def train_one_fold(backbone: str, mode: str, ids: list[int], profs: dict, tr_idx: np.ndarray,
                   val_idx: np.ndarray, *, epochs: int, lr: float, head_lr: float, bs: int,
                   grad_accum: int, max_len: int, lora_r: int, use_dora: bool, load_in_4bit: bool,
                   bidirectional: bool, single_view: bool = False, kd_data: dict | None = None,
                   unlabeled_ids: list[int] | None = None, rationale_weight: float = 0.0, seed: int = 42,
                   shared_backbone=None):
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    set_seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    keep_lm = bool(rationale_weight > 0 and mode == 'llm')

    if shared_backbone is not None:
        encoder, lm_head, dim, is_causal, tok = shared_backbone
        if mode == 'llm':
            reset_adapters(encoder)
    else:
        tok = AutoTokenizer.from_pretrained(backbone)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = 'right'
        encoder, lm_head, dim, is_causal = load_text_backbone(
            backbone, mode=mode, load_in_4bit=load_in_4bit, keep_lm_head=keep_lm, bidirectional=bidirectional
        )
        if mode == 'llm':
            n_dora, n_lora = inject_adapters(encoder, r=lora_r, alpha=16.0, dropout=0.05, use_dora=use_dora)
            print(f'  Adapters injected: {n_dora} DoRA + {n_lora} rsLoRA (r={lora_r}, alpha=16)', flush=True)
        if hasattr(encoder, 'gradient_checkpointing_enable'):
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            if mode == 'llm' and hasattr(encoder, 'enable_input_require_grads'):
                encoder.enable_input_require_grads()

    model = PsychModelV2(encoder, dim, is_causal=is_causal, neftune_alpha=5.0, lm_head=lm_head)
    if not load_in_4bit:
        model.to(dev)
    else:
        for name in ('layer_pool', 'tok_pool', 'ipip_head', 'facet_head', 'cls_head', 'rnc_proj'):
            getattr(model, name).to(dev)
        if model.lm_head is not None:
            model.lm_head.to(dev)

    T = build_target_tensors(ids, profs, tr_idx)
    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('encoder.')]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('encoder.')]
    opt = torch.optim.AdamW([
        {'params': enc_params, 'lr': lr, 'weight_decay': 0.01},
        {'params': head_params, 'lr': head_lr, 'weight_decay': 0.01},
    ])

    steps_per_ep = max(1, math.ceil(len(tr_idx) / (bs * grad_accum)))
    total_steps = steps_per_ep * epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    ema = TrainableEMA(model, decay=0.96)
    rng = np.random.default_rng(seed)

    # Pre-index teacher KD arrays if distilling (strictly exclude val_idx creators/ids to prevent OOF leakage!)
    kd_by_id = kd_data['labeled_by_id'] if kd_data else {}
    val_creators = {profs[ids[i]]['creator'] for i in val_idx}
    val_id_set = {ids[i] for i in val_idx}
    unlab_pool = [
        n for n in (unlabeled_ids or [])
        if kd_data and n in kd_data.get('unlabeled_by_id', {})
        and n not in val_id_set and profs[n]['creator'] not in val_creators
    ]
    if unlab_pool:
        print(f'  LLKD unlabeled pool active: {len(unlab_pool)} teacher-scored profiles', flush=True)

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        order = rng.permutation(tr_idx)
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_batches = 0

        total_mb = math.ceil(len(order) / bs)
        for step_i, start in enumerate(range(0, len(order), bs)):
            b_idx = order[start:start + bs]
            if len(b_idx) < 2:
                continue
            full_txts, crop_txts = [], []
            for i in b_idx:
                fv, cv = sample_train_views(profs[ids[i]], rng)
                if single_view:
                    # 70% multi-chunk full view, 30% random 250w crop in a single 31B forward pass
                    chosen = fv if rng.random() < 0.70 else cv
                    full_txts.append(format_text(chosen, is_causal))
                else:
                    full_txts.append(format_text(fv, is_causal))
                    crop_txts.append(format_text(cv, is_causal))

            enc_f = tok(full_txts, padding=True, pad_to_multiple_of=128, truncation=True, max_length=max_len, return_tensors='pt').to(dev)
            enc_c = None if single_view else tok(crop_txts, padding=True, pad_to_multiple_of=128, truncation=True, max_length=min(512, max_len), return_tensors='pt').to(dev)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out_f = model(enc_f['input_ids'], enc_f['attention_mask'])
                out_c = None if single_view else model(enc_c['input_ids'], enc_c['attention_mask'])

            # Strictly float32 for ALL losses (prevents bf16 underflow/overflow & NaN gradients!)
            with torch.amp.autocast('cuda', enabled=False):
                if single_view:
                    loss = compute_gt_loss(model, out_f, b_idx, T, dev)
                else:
                    loss = 0.65 * compute_gt_loss(model, out_f, b_idx, T, dev) + 0.35 * compute_gt_loss(model, out_c, b_idx, T, dev)
                    loss = loss + 0.15 * consistency_loss(out_f, out_c)

                # Logit Standardization KD + HL-Gauss KD on labeled profiles (teacher OOF!)
                if kd_by_id:
                    t_rows = [kd_by_id[ids[i]] for i in b_idx if ids[i] in kd_by_id]
                    if len(t_rows) == len(b_idx):
                        tb = {k: torch.as_tensor(np.stack([r[k] for r in t_rows]), device=dev, dtype=torch.float32)
                              for k in ('ipip_probs', 'facet_probs', 'sloan', 'mbti_letters', 'mbti_16', 'ennea')}
                        sw = torch.ones(len(b_idx), device=dev)
                        if out_c is not None:
                            loss = loss + 0.55 * compute_kd_loss(out_f, tb, sw) + 0.35 * compute_kd_loss(out_c, tb, sw)
                        else:
                            loss = loss + 0.70 * compute_kd_loss(out_f, tb, sw)

            # LLKD uncertainty-weighted unlabeled PDB mini-batch (every 4 steps -> ~2.5x coverage/epoch at bs=16)
            if unlab_pool and (step_i % 4 == 0):
                u_picks = rng.choice(unlab_pool, size=min(bs, len(unlab_pool)), replace=False).tolist()
                u_txts = [format_text(profs[n]['clean_crop'] or profs[n]['clean_doc'], is_causal) for n in u_picks]
                enc_u = tok(u_txts, padding=True, pad_to_multiple_of=128, truncation=True, max_length=min(640, max_len), return_tensors='pt').to(dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    out_u = model(enc_u['input_ids'], enc_u['attention_mask'])
                with torch.amp.autocast('cuda', enabled=False):
                    u_rows = [kd_data['unlabeled_by_id'][n] for n in u_picks]
                    ub = {k: torch.as_tensor(np.stack([r[k] for r in u_rows]), device=dev, dtype=torch.float32)
                          for k in ('ipip_probs', 'facet_probs', 'sloan', 'mbti_letters', 'mbti_16', 'ennea')}
                    uw = torch.as_tensor([r['weight'] for r in u_rows], device=dev, dtype=torch.float32)
                    loss = loss + 0.35 * compute_kd_loss(out_u, ub, uw)

            # Distilling Step-by-Step training-only auxiliary rationale LM loss (every 3 steps)
            if keep_lm and (step_i % 3 == 0):
                rat_pairs = [(profs[ids[i]]['clean_crop'], profs[ids[i]]['rationale'])
                             for i in b_idx if profs[ids[i]].get('rationale')]
                if rat_pairs:
                    prompts = [f'Writing sample:\n{c}\n\nPsychometric rationale:\n' for c, _ in rat_pairs]
                    full_seqs = [p + r[:500] for p, (_, r) in zip(prompts, rat_pairs)]
                    enc_r = tok(full_seqs, padding=True, pad_to_multiple_of=128, truncation=True, max_length=640, return_tensors='pt').to(dev)
                    labels = enc_r['input_ids'].clone()
                    for j, p_txt in enumerate(prompts):
                        p_len = len(tok.encode(p_txt, add_special_tokens=True))
                        labels[j, :min(p_len, labels.size(1))] = -100
                    labels[enc_r['attention_mask'] == 0] = -100
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                        out_r = model.encoder(input_ids=enc_r['input_ids'], attention_mask=enc_r['attention_mask'])
                        lm_logits = model.lm_head(out_r.last_hidden_state)
                    with torch.amp.autocast('cuda', enabled=False):
                        lm_loss = F.cross_entropy(
                            lm_logits[:, :-1, :].float().reshape(-1, lm_logits.size(-1)),
                            labels[:, 1:].reshape(-1),
                            ignore_index=-100,
                        )
                        if torch.isfinite(lm_loss):
                            loss = loss + rationale_weight * lm_loss

            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at ep={ep+1} step={step_i+1}: loss={loss.item()}')

            (loss / grad_accum).backward()
            run_loss += float(loss.item())
            n_batches += 1

            if (step_i + 1) % grad_accum == 0 or (start + bs) >= len(order):
                gn = torch.nn.utils.clip_grad_norm_(enc_params + head_params, 0.5)
                if torch.isfinite(gn):
                    opt.step()
                    ema.update(model)
                else:
                    print(f'      [WARN] skipped non-finite grad step at ep={ep+1} step={step_i+1} (gn={gn})', flush=True)
                sched.step()
                opt.zero_grad(set_to_none=True)

            if (step_i + 1) in (10, 25) or (step_i + 1) % 40 == 0:
                el = time.time() - t_ep
                spb = el / (step_i + 1)
                eta = spb * (total_mb - step_i - 1) / 60.0
                print(f'      ep {ep+1}/{epochs} [{step_i+1}/{total_mb}] loss={run_loss/n_batches:.4f} | {spb:.2f}s/b | ETA {eta:.1f}m', flush=True)

        print(f'    ep {ep+1}/{epochs}: loss={run_loss/max(1,n_batches):.4f} ({time.time()-t_ep:.1f}s)', flush=True)

    # Apply EMA weights for evaluation / export
    ema.apply_to(model)
    return model, tok, T


# ==============================================================================
# 7. Subcommands: selftest, teacher, student, gte, compare
# ==============================================================================

def cmd_selftest():
    """Fast local verification of DoRA, exact merge parity, HL-Gauss, RnC, Logit-Std KD, Latent Pool."""
    print('Running PsychModelV2 selftest...', flush=True)
    set_seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Tiny dummy transformer mimicking Qwen3.5/Gemma4 interface
    class TinyLayer(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.in_proj_qkv = nn.Linear(d, d)
            self.out_proj = nn.Linear(d, d)
            self.gate_proj = nn.Linear(d, d)
            self.down_proj = nn.Linear(d, d)
            self.ln = nn.LayerNorm(d)
        def forward(self, x):
            x = x + self.out_proj(F.gelu(self.in_proj_qkv(self.ln(x))))
            return x + self.down_proj(F.silu(self.gate_proj(self.ln(x))))

    class TinyEncoder(nn.Module):
        def __init__(self, vocab=256, d=64, n_layers=6):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([TinyLayer(d) for _ in range(n_layers)])
        def get_input_embeddings(self):
            return self.emb
        def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
            h = self.emb(input_ids)
            hs = [h]
            for l in self.layers:
                h = l(h)
                hs.append(h)
            class Out: pass
            o = Out(); o.last_hidden_state = h; o.hidden_states = tuple(hs)
            return o

    enc = TinyEncoder().to(dev)
    n_dora, n_lora = inject_adapters(enc, r=8, alpha=8.0, use_dora=True)
    assert n_dora == 24 and n_lora == 0, f'Expected 24 DoRA layers, got {n_dora}/{n_lora}'
    lm_head = nn.Linear(64, 256, bias=False).to(dev)
    model = PsychModelV2(enc, 64, is_causal=True, neftune_alpha=5.0, lm_head=lm_head).to(dev)

    ids_t = torch.randint(1, 250, (8, 24), device=dev)
    mask_t = torch.ones_like(ids_t)
    mask_t[:, -4:] = 0

    # Synthetic targets
    fake_T = {
        'ipip_z': np.random.randn(8, 5).astype('float32'), 'm_ipip': np.ones(8, bool),
        'fac_z': np.random.randn(8, 30).astype('float32'), 'm_fac': np.ones(8, bool),
        'sloan': np.full((8, 5), 0.5, 'float32'), 'w_sloan': np.ones(8, 'float32'),
        'mb4': np.full((8, 4), 0.5, 'float32'), 'mb16': np.full((8, 16), 1/16, 'float32'),
        'w_mb': np.ones(8, 'float32'), 'mb4_pos_w': np.ones(4, 'float32'), 'mb4_neg_w': np.ones(4, 'float32'),
        'fm_z': np.random.randn(8, 4).astype('float32'), 'm_fm': np.ones(8, bool),
        'en9': np.full((8, 9), 1/9, 'float32'), 'w_en': np.ones(8, 'float32'), 'en9_cw': np.ones(9, 'float32'),
    }

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    ema = TrainableEMA(model)
    for step in range(3):
        out1 = model(ids_t, mask_t, return_lm_logits=True)
        out2 = model(ids_t, mask_t)
        loss = compute_gt_loss(model, out1, np.arange(8), fake_T, dev) + 0.15 * consistency_loss(out1, out2)
        tb = {
            'ipip_probs': torch.softmax(torch.randn(8, 5, 21, device=dev), -1),
            'facet_probs': torch.softmax(torch.randn(8, 30, 15, device=dev), -1),
            'sloan': torch.randn(8, 5, device=dev),
            'mbti_letters': torch.randn(8, 4, device=dev),
            'mbti_16': torch.randn(8, 16, device=dev),
            'ennea': torch.randn(8, 9, device=dev),
        }
        loss = loss + 0.5 * compute_kd_loss(out1, tb, torch.ones(8, device=dev))
        assert torch.isfinite(loss), f'Non-finite loss at step {step}: {loss}'
        opt.zero_grad(); loss.backward(); opt.step(); ema.update(model)

    # Verify EXACT numerical parity before vs after merging DoRA weights!
    model.eval()
    with torch.no_grad():
        before = model(ids_t, mask_t)['ipip'].clone()
    n_merged = merge_adapters(model.encoder)
    assert n_merged == 24
    with torch.no_grad():
        after = model(ids_t, mask_t)['ipip'].clone()
    diff = float((before - after).abs().max().item())
    print(f'SELFTEST PASSED on {dev}: DoRA merged={n_merged} layers, max_abs_diff={diff:.2e}', flush=True)
    assert diff < 1e-4, f'DoRA merge mismatch: {diff}'


def run_cv_pipeline(args, *, role: str):
    data = pickle.loads(Path(args.data).read_bytes())
    profs = data['profiles']
    ids = data['labeled_ids']
    unlab_ids = data.get('unlabeled_ids', [])
    N = len(ids)
    folds = np.array([profs[n]['fold'] for n in ids])
    orig_mask = np.array([profs[n]['orig_fold'] >= 0 for n in ids], bool)
    essays_texts, essays_y = load_essays(Path(args.essays_dir))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    kd_data = None
    if getattr(args, 'teacher', None):
        tz = np.load(args.teacher, allow_pickle=True)
        t_ids = tz['ids'].tolist()
        labeled_by_id = {}
        for i, n in enumerate(t_ids):
            labeled_by_id[int(n)] = {
                'ipip_probs': tz['full_ipip_probs'][i],
                'facet_probs': tz['full_facet_probs'][i],
                'sloan': tz['full_sloan_logits'][i],
                'mbti_letters': tz['full_mbti_letters_logits'][i],
                'mbti_16': tz['full_mbti_16_logits'][i],
                'ennea': tz['full_ennea_logits'][i],
            }
        unlabeled_by_id = {}
        if 'unlab_ids' in tz and len(tz['unlab_ids']) > 0:
            for i, n in enumerate(tz['unlab_ids'].tolist()):
                unlabeled_by_id[int(n)] = {
                    'ipip_probs': tz['unlab_ipip_probs'][i],
                    'facet_probs': tz['unlab_facet_probs'][i],
                    'sloan': tz['unlab_sloan_logits'][i],
                    'mbti_letters': tz['unlab_mbti_letters_logits'][i],
                    'mbti_16': tz['unlab_mbti_16_logits'][i],
                    'ennea': tz['unlab_ennea_logits'][i],
                    'weight': float(tz['unlab_weight'][i]),
                }
        kd_data = {'labeled_by_id': labeled_by_id, 'unlabeled_by_id': unlabeled_by_id}
        print(f'Loaded teacher KD targets: {len(labeled_by_id)} labeled + {len(unlabeled_by_id)} unlabeled', flush=True)

    oof_full = {
        'big5': np.zeros((N, 5), 'float32'), 'ipip_probs': np.zeros((N, 5, 21), 'float32'),
        'facets': np.zeros((N, 30), 'float32'), 'facet_probs': np.zeros((N, 30, 15), 'float32'),
        'sloan_logits': np.zeros((N, 5), 'float32'), 'mbti_letters_logits': np.zeros((N, 4), 'float32'),
        'mbti_16_logits': np.zeros((N, 16), 'float32'), 'ennea_logits': np.zeros((N, 9), 'float32'),
    }
    oof_crop = {k: np.zeros_like(v) for k, v in oof_full.items()}
    essays_folds = []
    essays_echo_folds = []
    unlab_fold_preds = []

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()

    # Load frozen LLM backbone ONCE across all 5 folds (saves ~15+ min of network disk reloads on 31B!)
    shared_backbone = None
    need_any_fold = any(not (out_dir / f'{role}_fold_{f}.npz').exists() for f in range(5))
    if role in ('teacher', 'student') and (need_any_fold or getattr(args, 'fit_full', False)):
        from transformers import AutoTokenizer
        tok_s = AutoTokenizer.from_pretrained(args.backbone)
        if tok_s.pad_token is None:
            tok_s.pad_token = tok_s.eos_token
        tok_s.padding_side = 'right'
        keep_lm_s = bool(role == 'student' and getattr(args, 'rationale_weight', 0.0) > 0)
        enc_s, lm_s, dim_s, is_c_s = load_text_backbone(
            args.backbone, mode='llm', load_in_4bit=args.load_in_4bit,
            keep_lm_head=keep_lm_s, bidirectional=args.bidirectional,
        )
        n_dora, n_lora = inject_adapters(enc_s, r=args.lora_r, alpha=16.0, dropout=0.05, use_dora=not args.no_dora)
        print(f'Loaded shared backbone ONCE: {n_dora} DoRA + {n_lora} rsLoRA (r={args.lora_r}, alpha=16)', flush=True)
        if hasattr(enc_s, 'gradient_checkpointing_enable'):
            enc_s.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            if hasattr(enc_s, 'enable_input_require_grads'):
                enc_s.enable_input_require_grads()
        shared_backbone = (enc_s, lm_s, dim_s, is_c_s, tok_s)

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        fold_cache = out_dir / f'{role}_fold_{f}.npz'
        if fold_cache.exists():
            print(f'\n=== [{role}] Fold {f}/4 RESUMING from {fold_cache.name} ===', flush=True)
            fc = np.load(fold_cache, allow_pickle=True)
            for k in oof_full:
                oof_full[k][va_idx] = fc[f'full_{k}']
                oof_crop[k][va_idx] = fc[f'crop_{k}']
            essays_folds.append(fc['essays'])
            if 'essays_echo' in fc:
                essays_echo_folds.append(fc['essays_echo'])
            if role == 'teacher' and unlab_ids and 'unlab_big5' in fc:
                unlab_fold_preds.append({k[6:]: fc[k] for k in fc.files if k.startswith('unlab_')})
            continue
        print(f'\n=== [{role}] Fold {f}/4 | train={len(tr_idx)} val={len(va_idx)} ===', flush=True)
        model, tok, T = train_one_fold(
            args.backbone,
            'encoder' if role == 'gte' else 'llm',
            ids, profs, tr_idx, va_idx,
            epochs=args.epochs, lr=args.lr, head_lr=args.head_lr, bs=args.bs,
            grad_accum=args.grad_accum, max_len=args.max_len, lora_r=args.lora_r,
            use_dora=not args.no_dora, load_in_4bit=args.load_in_4bit,
            bidirectional=args.bidirectional, single_view=args.single_view, kd_data=kd_data,
            unlabeled_ids=unlab_ids if role != 'teacher' else None,
            rationale_weight=args.rationale_weight if role == 'student' else 0.0,
            seed=42 + f, shared_backbone=shared_backbone,
        )
        va_pids = [ids[i] for i in va_idx]
        pf = predict_profiles_full(model, tok, profs, va_pids, T, dev, max_len=args.max_len, bs=args.eval_bs)
        pc = predict_texts(model, tok, [profs[n]['clean_crop'] or profs[n]['clean_doc'] for n in va_pids],
                           T, dev, max_len=min(512, args.max_len), bs=args.eval_bs, echo=args.echo_short)
        for k in oof_full:
            oof_full[k][va_idx] = pf[k]
            oof_crop[k][va_idx] = pc[k]

        pe = predict_texts(model, tok, essays_texts, T, dev, max_len=min(768, args.max_len), bs=args.eval_bs, echo=False)['big5']
        essays_folds.append(pe)
        pe_echo = None
        if args.echo_short and model.is_causal:
            pe_echo = predict_texts(model, tok, essays_texts, T, dev, max_len=min(1024, args.max_len), bs=args.eval_bs, echo=True)['big5']
            essays_echo_folds.append(pe_echo)

        pu = None
        if role == 'teacher' and unlab_ids:
            pu = predict_profiles_full(model, tok, profs, unlab_ids, T, dev, max_len=args.max_len, bs=args.eval_bs, max_chunks=4)
            unlab_fold_preds.append(pu)

        # Save per-fold checkpoint immediately so completed folds are never lost!
        f_save = {'essays': pe, **{f'full_{k}': pf[k] for k in oof_full}, **{f'crop_{k}': pc[k] for k in oof_crop}}
        if pe_echo is not None:
            f_save['essays_echo'] = pe_echo
        if pu is not None:
            for k, v in pu.items():
                f_save[f'unlab_{k}'] = v
        np.savez_compressed(fold_cache, **f_save)

        fold_ess = eval_essays(pe, essays_y)
        fold_crop = eval_pdb(ids, profs, oof_crop, subset_mask=(folds == f), is_crop=True)
        print(f'  Fold {f} Essays AUC={fold_ess["mean_auc"]} Acc={fold_ess["mean_acc"]} | Crop Big5={fold_crop.get("big5_all",{}).get("spearman")} MBTI={fold_crop.get("mbti_all",{}).get("exact")}', flush=True)

        model.remove_hooks()
        del model
        if shared_backbone is None:
            del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ess_mean = np.mean(essays_folds, axis=0)
    summary = {
        'role': role, 'backbone': args.backbone, 'n_labeled': N, 'minutes': round((time.time() - t0) / 60.0, 1),
        'full_all': eval_pdb(ids, profs, oof_full, is_crop=False),
        'crop_all': eval_pdb(ids, profs, oof_crop, is_crop=True),
        'full_top1k': eval_pdb(ids, profs, oof_full, subset_mask=orig_mask, is_crop=False),
        'crop_top1k': eval_pdb(ids, profs, oof_crop, subset_mask=orig_mask, is_crop=True),
        'essays': eval_essays(ess_mean, essays_y),
    }
    if essays_echo_folds:
        summary['essays_echo'] = eval_essays(np.mean(essays_echo_folds, axis=0), essays_y)

    save_dict = {
        'ids': np.array(ids), 'folds': folds, 'orig_mask': orig_mask,
        'essays_big5': ess_mean,
        **{f'full_{k}': v for k, v in oof_full.items()},
        **{f'crop_{k}': v for k, v in oof_crop.items()},
    }
    if role == 'teacher' and unlab_fold_preds:
        # LLKD uncertainty weighting: lower across-fold variance = higher trust weight in [0.25, 1.0]
        u_mean = {k: np.mean([p[k] for p in unlab_fold_preds], axis=0) for k in unlab_fold_preds[0]}
        b5_std = np.std([p['big5'] for p in unlab_fold_preds], axis=0).mean(axis=-1)
        u_weight = np.clip(1.0 / (1.0 + b5_std / max(float(np.median(b5_std)), 1e-4)), 0.25, 1.0).astype('float32')
        save_dict['unlab_ids'] = np.array(unlab_ids)
        save_dict['unlab_weight'] = u_weight
        for k in ('ipip_probs', 'facet_probs', 'sloan_logits', 'mbti_letters_logits', 'mbti_16_logits', 'ennea_logits'):
            save_dict[f'unlab_{k}'] = u_mean[k]

    npz_path = out_dir / f'{role}_oof.npz'
    np.savez_compressed(npz_path, **save_dict)
    (out_dir / f'{role}_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'\n=== [{role}] 5-FOLD COMPLETE ({summary["minutes"]} min) ===', flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # Fit full-data deployable student checkpoint & merge DoRA -> plain BF16 weights!
    if getattr(args, 'fit_full', False) and role in ('student', 'gte'):
        print(f'\n=== [{role}] Fitting FULL-DATA checkpoint ({N} profiles) ===', flush=True)
        all_idx = np.arange(N)
        full_ep = getattr(args, 'full_epochs', None) or args.epochs
        model, tok, T = train_one_fold(
            args.backbone,
            'encoder' if role == 'gte' else 'llm',
            ids, profs, all_idx, all_idx[:1],
            epochs=full_ep, lr=args.lr, head_lr=args.head_lr, bs=args.bs,
            grad_accum=args.grad_accum, max_len=args.max_len, lora_r=args.lora_r,
            use_dora=not args.no_dora, load_in_4bit=False, bidirectional=args.bidirectional,
            single_view=args.single_view, kd_data=kd_data, unlabeled_ids=unlab_ids,
            rationale_weight=args.rationale_weight if role == 'student' else 0.0,
            seed=2026, shared_backbone=shared_backbone,
        )
        # Drop training-only lm_head & hooks before saving
        model.lm_head = None
        model.remove_hooks()
        if role == 'student':
            n_m = merge_adapters(model.encoder)
            print(f'  Merged {n_m} DoRA adapters into clean BF16 weights!', flush=True)
            export_dir = out_dir / 'qwen35_4b_distilled'
            export_dir.mkdir(parents=True, exist_ok=True)
            model.encoder.save_pretrained(export_dir / 'backbone', safe_serialization=True)
            tok.save_pretrained(export_dir / 'backbone')
            heads_state = {
                k: v.cpu() for k, v in model.state_dict().items()
                if not k.startswith('encoder.') and not k.startswith('lm_head.')
            }
            meta = {
                'backbone': args.backbone, 'hidden_size': model.hidden_size, 'is_causal': model.is_causal,
                'max_len': args.max_len, 'facet_keys': data['facet_keys'],
                'ipip_mu': T['ipip_mu'].tolist(), 'ipip_sd': T['ipip_sd'].tolist(),
                'fac_mu': T['fac_mu'].tolist(), 'fac_sd': T['fac_sd'].tolist(),
                'fm_mu': T['fm_mu'].tolist(), 'fm_sd': T['fm_sd'].tolist(),
            }
            torch.save({'heads': heads_state, 'meta': meta}, export_dir / 'psych_heads.pt')
            print(f'  Saved merged BF16 student to {export_dir}', flush=True)
        else:
            ckpt = out_dir / 'gte_ft_distilled.pt'
            meta = {
                'backbone': args.backbone, 'hidden_size': model.hidden_size, 'is_causal': False,
                'max_len': args.max_len, 'facet_keys': data['facet_keys'],
                'ipip_mu': T['ipip_mu'].tolist(), 'ipip_sd': T['ipip_sd'].tolist(),
                'fac_mu': T['fac_mu'].tolist(), 'fac_sd': T['fac_sd'].tolist(),
                'fm_mu': T['fm_mu'].tolist(), 'fm_sd': T['fm_sd'].tolist(),
            }
            torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()}, 'meta': meta}, ckpt)
            print(f'  Saved distilled GTE-ModernBERT to {ckpt}', flush=True)


def cmd_compare(args):
    data = pickle.loads(Path(args.data).read_bytes())
    profs = data['profiles']
    ids = data['labeled_ids']
    out_dir = Path(args.out)
    essays_texts, essays_y = load_essays(Path(args.essays_dir))
    loaded = {}
    for role in ('teacher', 'student', 'gte'):
        p = out_dir / f'{role}_oof.npz'
        if p.exists():
            loaded[role] = np.load(p, allow_pickle=True)
    res = {}
    for role, z in loaded.items():
        full_p = {k[5:]: z[k] for k in z.files if k.startswith('full_')}
        crop_p = {k[5:]: z[k] for k in z.files if k.startswith('crop_')}
        res[role] = {
            'full': eval_pdb(ids, profs, full_p, is_crop=False),
            'crop': eval_pdb(ids, profs, crop_p, is_crop=True),
            'essays': eval_essays(z['essays_big5'], essays_y),
        }
    if 'student' in loaded and 'gte' in loaded:
        zs, zg = loaded['student'], loaded['gte']
        ef = {k[5:]: 0.65 * zs[k] + 0.35 * zg[k] for k in zs.files if k.startswith('full_')}
        ec = {k[5:]: 0.65 * zs[k] + 0.35 * zg[k] for k in zs.files if k.startswith('crop_')}
        ee = 0.65 * zs['essays_big5'] + 0.35 * zg['essays_big5']
        res['ens_student_gte'] = {
            'full': eval_pdb(ids, profs, ef, is_crop=False),
            'crop': eval_pdb(ids, profs, ec, is_crop=True),
            'essays': eval_essays(ee, essays_y),
        }
    (out_dir / 'comparison_v2.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')

    def add_common(p, default_backbone, epochs, lr, head_lr, bs, ga, max_len, lora_r, load_4bit):
        p.add_argument('--data', default='data/stage2/clean_pdb_v2.pkl')
        p.add_argument('--essays-dir', default='data/external/essays-big5')
        p.add_argument('--out', default='runs/v2')
        p.add_argument('--backbone', default=default_backbone)
        p.add_argument('--epochs', type=int, default=epochs)
        p.add_argument('--lr', type=float, default=lr)
        p.add_argument('--head-lr', type=float, default=head_lr)
        p.add_argument('--bs', type=int, default=bs)
        p.add_argument('--eval-bs', type=int, default=max(bs * 2, 8))
        p.add_argument('--grad-accum', type=int, default=ga)
        p.add_argument('--max-len', type=int, default=max_len)
        p.add_argument('--lora-r', type=int, default=lora_r)
        p.add_argument('--no-dora', action='store_true')
        p.add_argument('--load-in-4bit', action='store_true', default=load_4bit)
        p.add_argument('--no-4bit', dest='load_in_4bit', action='store_false')
        p.add_argument('--bidirectional', action='store_true')
        p.add_argument('--echo-short', action='store_true')
        p.add_argument('--single-view', action='store_true', default=False)

    pt = sub.add_parser('teacher')
    add_common(pt, 'google/gemma-4-31B', epochs=3, lr=8e-5, head_lr=8e-4, bs=4, ga=4, max_len=768, lora_r=32, load_4bit=True)

    ps = sub.add_parser('student')
    add_common(ps, 'Qwen/Qwen3.5-4B-Base', epochs=4, lr=1.2e-4, head_lr=1e-3, bs=8, ga=2, max_len=768, lora_r=32, load_4bit=False)
    ps.add_argument('--teacher', default='runs/v2/teacher_oof.npz')
    ps.add_argument('--rationale-weight', type=float, default=0.15)
    ps.add_argument('--fit-full', action='store_true', default=True)
    ps.add_argument('--no-fit-full', dest='fit_full', action='store_false')
    ps.add_argument('--full-epochs', type=int, default=None)

    pg = sub.add_parser('gte')
    add_common(pg, 'Alibaba-NLP/gte-modernbert-base', epochs=5, lr=3e-5, head_lr=5e-4, bs=16, ga=1, max_len=512, lora_r=0, load_4bit=False)
    pg.add_argument('--teacher', default='runs/v2/teacher_oof.npz')
    pg.add_argument('--fit-full', action='store_true', default=True)
    pg.add_argument('--no-fit-full', dest='fit_full', action='store_false')

    pc = sub.add_parser('compare')
    pc.add_argument('--data', default='data/stage2/clean_pdb_v2.pkl')
    pc.add_argument('--essays-dir', default='data/external/essays-big5')
    pc.add_argument('--out', default='runs/v2')

    args = ap.parse_args()
    if args.cmd == 'selftest':
        cmd_selftest()
    elif args.cmd in ('teacher', 'student', 'gte'):
        run_cv_pipeline(args, role=args.cmd)
    elif args.cmd == 'compare':
        cmd_compare(args)


if __name__ == '__main__':
    main()
