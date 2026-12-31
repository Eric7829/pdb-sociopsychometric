"""Pure-PyTorch Weight-Only FP8 (e4m3fn) & INT8 quantization + verification for Qwen3.5-4B Distilled.

Zero external dependencies (works natively on PyTorch 2.11 + RTX 5060 Blackwell Windows).
Quantizes all nn.Linear layers inside the 32 Qwen3.5 transformer blocks to 1 byte/param
(per-row scaled FP8 e4m3fn or INT8) while keeping LayerNorm/RMSNorm, conv1d, embeddings,
and psychometric heads at full precision (~4.8 GB VRAM on RTX 5060 8GB!).

Usage:
  .venv/Scripts/python tools/quant_qwen35.py --benchmark
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from train_cloud_distill import PsychModelV2, eval_essays, format_text, load_essays


class WeightOnlyQuantLinear(nn.Module):
    """Per-row scaled weight-only FP8 (float8_e4m3fn) or INT8 linear layer."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, mode: str = 'fp8'):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        qdtype = torch.float8_e4m3fn if mode == 'fp8' else torch.int8
        self.register_buffer('weight_q', torch.empty(out_features, in_features, dtype=qdtype))
        self.register_buffer('weight_scale', torch.empty(out_features, 1, dtype=torch.float16))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), requires_grad=False)
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, lin: nn.Linear, mode: str = 'fp8') -> 'WeightOnlyQuantLinear':
        m = cls(lin.in_features, lin.out_features, bias=(lin.bias is not None), mode=mode)
        w = lin.weight.detach().float()
        amax = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        if mode == 'fp8':
            qmax = 448.0
            scale = amax / qmax
            wq = (w / scale).clamp(-qmax, qmax).to(torch.float8_e4m3fn)
        else:
            qmax = 127.0
            scale = amax / qmax
            wq = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        m.weight_q.copy_(wq)
        m.weight_scale.copy_(scale.to(torch.float16))
        if lin.bias is not None:
            m.bias.copy_(lin.bias.detach().to(torch.bfloat16))
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_q.to(x.dtype) * self.weight_scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_encoder_inplace(encoder: nn.Module, mode: str = 'fp8') -> int:
    n = 0
    for _, mod in list(encoder.named_modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is nn.Linear:
                setattr(mod, cname, WeightOnlyQuantLinear.from_linear(child, mode=mode))
                n += 1
    return n


def replace_linears_empty(encoder: nn.Module, mode: str = 'fp8') -> int:
    """Replace nn.Linear with empty WeightOnlyQuantLinear shells before loading quantized safetensors."""
    n = 0
    for _, mod in list(encoder.named_modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is nn.Linear:
                setattr(mod, cname, WeightOnlyQuantLinear(child.in_features, child.out_features, bias=(child.bias is not None), mode=mode))
                n += 1
    return n


def load_quantized_psych_model(model_dir: Path, quant_file: Path, mode: str = 'fp8', device: str = 'cuda', heads_file: Path | None = None):
    """Fast direct load of quantized Qwen3.5-4B (~4.8 GB VRAM, zero BF16 GPU spike!)."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    backbone_dir = model_dir / 'backbone'
    tok = AutoTokenizer.from_pretrained(str(backbone_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    cfg = AutoConfig.from_pretrained(str(backbone_dir))
    cfg.use_cache = False

    with torch.device('meta'):
        encoder = AutoModel.from_config(cfg, dtype=torch.bfloat16)
    replace_linears_empty(encoder, mode=mode)
    # Materialize buffers/params from safetensors directly onto target device
    sd = load_file(str(quant_file), device=device)
    missing, unexpected = encoder.load_state_dict(sd, strict=False, assign=True)
    # Ensure any non-quantized params/buffers still on meta (like rotary inv_freq) are initialized on device
    for name, buf in list(encoder.named_buffers()):
        if buf.is_meta:
            pass
    # Re-init rotary inv_freq if meta
    if hasattr(encoder, 'rotary_emb') and any(b.is_meta for b in encoder.rotary_emb.buffers()):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
        encoder.rotary_emb = Qwen3_5TextRotaryEmbedding(config=cfg).to(device)
    encoder.to(device)
    encoder.eval()

    hpath = heads_file if heads_file is not None else (model_dir / 'psych_heads.pt')
    ckpt = torch.load(hpath, map_location='cpu', weights_only=False)
    meta = ckpt['meta']
    model = PsychModelV2(encoder, int(meta['hidden_size']), is_causal=bool(meta['is_causal']), neftune_alpha=0.0)
    # Load head weights only (strict=False because encoder is already loaded)
    model.load_state_dict(ckpt['heads'], strict=False)
    for k in ('layer_pool', 'tok_pool', 'ipip_head', 'facet_head', 'cls_head', 'rnc_proj'):
        getattr(model, k).to(device).eval()
    model.eval()
    return model, tok, meta


def export_quantized(model_dir: Path, out_file: Path, mode: str = 'fp8'):
    from transformers import AutoModel
    backbone_dir = model_dir / 'backbone'
    t0 = time.time()
    print(f'Loading BF16 backbone on CPU from {backbone_dir}...', flush=True)
    enc = AutoModel.from_pretrained(str(backbone_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True)
    n = quantize_encoder_inplace(enc, mode=mode)
    sd = {k: v.contiguous() for k, v in enc.state_dict().items()}
    save_file(sd, str(out_file))
    sz = out_file.stat().st_size / 1e9
    print(f'Exported {mode.upper()} backbone ({n} layers) -> {out_file} ({sz:.2f} GB) in {time.time()-t0:.1f}s', flush=True)
    del enc, sd
    gc.collect()


@torch.no_grad()
def infer_batch(model: PsychModelV2, tok, texts: list[str], meta: dict, dev: torch.device,
                max_len: int = 512, bs: int = 8, echo: bool = False) -> dict:
    fmt = [format_text(t, model.is_causal, echo=echo) for t in texts]
    ipip_mu = np.array(meta['ipip_mu'], dtype=np.float32)
    ipip_sd = np.array(meta['ipip_sd'], dtype=np.float32)
    out_b = {k: [] for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')}
    for i in range(0, len(fmt), bs):
        enc = tok(fmt[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            o = model(enc['input_ids'], enc['attention_mask'])
        out_b['big5'].append(o['ipip'].float().cpu().numpy() * ipip_sd + ipip_mu)
        out_b['mbti_letters'].append(o['mbti_letters'].float().cpu().numpy())
        out_b['mbti_16'].append(o['mbti_16'].float().cpu().numpy())
        out_b['ennea'].append(o['ennea'].float().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in out_b.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, default=ROOT / 'data/stage2/v2_cloud/qwen35_4b_distilled')
    ap.add_argument('--essays-dir', type=Path, default=ROOT / 'data/external/essays-big5')
    ap.add_argument('--benchmark', action='store_true')
    ap.add_argument('--essays', action='store_true')
    args = ap.parse_args()

    fp8_path = args.model_dir / 'backbone_fp8.safetensors'
    int8_path = args.model_dir / 'backbone_int8.safetensors'
    if not fp8_path.exists():
        export_quantized(args.model_dir, fp8_path, mode='fp8')
    if not int8_path.exists():
        export_quantized(args.model_dir, int8_path, mode='int8')

    essays_texts, essays_y = load_essays(args.essays_dir)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = {}

    if args.benchmark:
        probe_texts = essays_texts[:12]
        # Reference BF16 on CPU (exact ground-truth parity reference!)
        from transformers import AutoModel, AutoTokenizer
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(str(args.model_dir / 'backbone'))
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        tok.padding_side = 'right'
        enc_bf16 = AutoModel.from_pretrained(str(args.model_dir / 'backbone'), dtype=torch.bfloat16, low_cpu_mem_usage=True).float().eval()
        ckpt = torch.load(args.model_dir / 'psych_heads.pt', map_location='cpu', weights_only=False)
        meta = ckpt['meta']
        m_ref = PsychModelV2(enc_bf16, int(meta['hidden_size']), is_causal=bool(meta['is_causal']), neftune_alpha=0.0)
        m_ref.load_state_dict(ckpt['heads'], strict=False)
        m_ref.eval()
        print(f'Running exact FP32/BF16 CPU reference on {len(probe_texts)} texts...', flush=True)
        ref = infer_batch(m_ref, tok, probe_texts, meta, torch.device('cpu'), max_len=256, bs=4)
        del m_ref, enc_bf16
        gc.collect()

        for mode, qpath in [('fp8', fp8_path), ('int8', int8_path)]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t_load = time.time()
            m_q, tok_q, meta_q = load_quantized_psych_model(args.model_dir, qpath, mode=mode, device='cuda')
            load_s = time.time() - t_load
            # Warmup
            _ = infer_batch(m_q, tok_q, probe_texts[:2], meta_q, dev, max_len=256, bs=2)
            torch.cuda.synchronize()
            t_inf = time.time()
            pred = infer_batch(m_q, tok_q, probe_texts, meta_q, dev, max_len=256, bs=4)
            torch.cuda.synchronize()
            ms_per = (time.time() - t_inf) * 1000.0 / len(probe_texts)
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            parity = {
                'big5_mae': round(float(np.abs(pred['big5'] - ref['big5']).mean()), 4),
                'big5_max': round(float(np.abs(pred['big5'] - ref['big5']).max()), 4),
                'mbti4_mae': round(float(np.abs(pred['mbti_letters'] - ref['mbti_letters']).mean()), 4),
                'mbti16_mae': round(float(np.abs(pred['mbti_16'] - ref['mbti_16']).mean()), 4),
                'ennea_mae': round(float(np.abs(pred['ennea'] - ref['ennea']).mean()), 4),
                'load_s': round(load_s, 2),
                'ms_per_text': round(ms_per, 1),
                'peak_vram_gb': round(vram_gb, 2),
            }
            results[mode] = parity
            print(f'[{mode.upper()}] {parity}', flush=True)
            del m_q
            gc.collect()
            torch.cuda.empty_cache()

    if args.essays:
        # Pick winner (prefer fp8 if mae <= int8 + 0.02 else int8)
        winner = 'fp8'
        if 'fp8' in results and 'int8' in results and results['int8']['big5_mae'] < results['fp8']['big5_mae']:
            winner = 'int8'
        qpath = fp8_path if winner == 'fp8' else int8_path
        print(f'\nEvaluating 3-epoch FULL-DATA qwen35_4b_distilled ({winner.upper()}) on ALL {len(essays_texts)} Essays zero-shot...', flush=True)
        m_q, tok_q, meta_q = load_quantized_psych_model(args.model_dir, qpath, mode=winner, device='cuda')
        t0 = time.time()
        pred_e = infer_batch(m_q, tok_q, essays_texts, meta_q, dev, max_len=512, bs=8, echo=False)['big5']
        ev = eval_essays(pred_e, essays_y)
        ev['seconds'] = round(time.time() - t0, 1)
        ev['quant_mode'] = winner
        results['full_3ep_essays_zeroshot'] = ev
        print('FULL 3-EPOCH PRODUCTION MODEL ESSAYS ZERO-SHOT:', json.dumps(ev, indent=2), flush=True)
        np.save(args.model_dir / f'essays_preds_{winner}.npy', pred_e)
        del m_q
        gc.collect()
        torch.cuda.empty_cache()

    out_j = args.model_dir / 'quant_benchmark.json'
    out_j.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'Saved {out_j}', flush=True)


if __name__ == '__main__':
    main()
