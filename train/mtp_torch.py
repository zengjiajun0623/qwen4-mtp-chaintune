# PyTorch port of llama.cpp's qwen4exp MTP block (src/models/qwen4exp.cpp graph_mtp), for fine-tuning.
# Weights are read from a GGUF (same names/conventions llama.cpp and Strata's qwen4_mtp_rt.py use), so
# a trained model can be written back to the same GGUF layout without any HF<->GGUF convention mapping.
# Sequences must be <= 2048 tokens: then the QSA indexer (top_k 2048) selects every key and attention is dense.
import math, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/llama.cpp/gguf-py")))  # llama.cpp gguf-py
import gguf
from gguf.quants import dequantize

N_EMBD, HC, N_HEAD, N_KV, HEAD, N_ROT = 2048, 4, 16, 2, 256, 64
N_EXP, N_USED, FF = 256, 8, 512
EPS, ROPE_BASE = 1e-6, 1e7
P = "blk.40."

TRAINABLE = [  # MTP block tensors (shared token_embd / output stay frozen)
    "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.eh_proj.weight",
    "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
    "attn_q.weight", "attn_q_norm.weight", "attn_k.weight", "attn_k_norm.weight", "attn_v.weight", "attn_output.weight",
    "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
    "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight",
    "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight",
]


def load_gguf_tensors(paths, names):
    out = {}
    for p in paths:
        r = gguf.GGUFReader(p)
        for t in r.tensors:
            if t.name in names and t.name not in out:
                a = dequantize(t.data, t.tensor_type).astype(np.float32)
                # numpy shape is ggml ne reversed: a [ne1, ne0] matrix is torch [out, in]
                out[t.name] = torch.from_numpy(a.reshape([int(x) for x in reversed(t.shape)]))
    missing = [n for n in names if n not in out]
    assert not missing, missing
    return out


QAT_NAMES = {"nextn.eh_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
             "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}  # what Strata --mtp-q4 all rewrites as Q4_0


def q4_0_roundtrip(w):
    """ggml quantize_row_q4_0_ref + dequantize, blocks of 32 along the last (input) dim."""
    shp = w.shape
    x = w.float().reshape(-1, 32)
    idx = x.abs().argmax(1, keepdim=True)
    d = (x.gather(1, idx) / -8.0).half().float()
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.clamp(torch.floor(x * inv + 8.5), 0, 15)
    return ((q - 8) * d).reshape(shp).to(w.dtype)


def fake_q4_0(w):  # straight-through estimator
    return w + (q4_0_roundtrip(w.detach()) - w).detach()


def rms(x, w=None):
    x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS).to(x.dtype)
    return x if w is None else x * w


class MTP(nn.Module):
    def __init__(self, weights, dtype=torch.bfloat16):
        super().__init__()
        self.p = nn.ParameterDict({n.replace(".", "_"): nn.Parameter(weights[P + n].to(dtype)) for n in TRAINABLE})
        self.register_buffer("embd", weights["token_embd.weight"].to(dtype), persistent=False)
        self.register_buffer("out", weights["output.weight"].to(dtype), persistent=False)
        j = torch.arange(N_ROT // 2, dtype=torch.float64)
        self.register_buffer("inv_freq", (ROPE_BASE ** (-2 * j / N_ROT)).float(), persistent=False)

    qat = False

    def w(self, n):
        t = self.p[n.replace(".", "_")]
        return fake_q4_0(t) if self.qat and n in QAT_NAMES else t

    def hc_mix(self, res, pre, inject=True):  # res [T, HC, N_EMBD]
        T = res.shape[0]
        xn = rms(res, self.w(pre + "_norm.weight").view(HC, N_EMBD)).reshape(T, HC * N_EMBD)
        if inject:
            li = (xn @ self.w(pre + "_down_inject.weight").t()) / HC
            lo, inj = li[:, :-HC], li[:, -HC:]
        else:
            lo, inj = (xn @ self.w(pre + "_down.weight").t()) / HC, None
        gate = F.silu(lo) @ self.w(pre + "_up.weight").t()
        mixed = (xn * torch.sigmoid(gate)).view(T, HC, N_EMBD).mean(1)
        return mixed, inj

    @staticmethod
    def hc_combine(res, out, inj):
        return res + out[:, None, :] * (2 * torch.sigmoid(inj))[:, :, None]

    def rope(self, x, pos):  # x [T, H, HEAD], NeoX on the first N_ROT dims
        ang = pos[:, None].float() * self.inv_freq[None, :]
        c, s = ang.cos()[:, None, :].to(x.dtype), ang.sin()[:, None, :].to(x.dtype)
        x1, x2, rest = x[..., :N_ROT // 2], x[..., N_ROT // 2:N_ROT], x[..., N_ROT:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, rest], -1)

    def attn(self, x, pos, ctx=None):
        """ctx = (k1, v1, pos1) of earlier (step-1) entries: a chained-draft entry at position q attends the
        step-1 keys at positions < q plus its own key (what the MTP KV cache holds while drafting)."""
        T = x.shape[0]
        qf = (x @ self.w("attn_q.weight").t()).view(T, N_HEAD, 2 * HEAD)
        q, gate = qf[..., :HEAD], qf[..., HEAD:].reshape(T, N_HEAD * HEAD)
        q = rms(q, self.w("attn_q_norm.weight"))
        k = rms((x @ self.w("attn_k.weight").t()).view(T, N_KV, HEAD), self.w("attn_k_norm.weight"))
        v = (x @ self.w("attn_v.weight").t()).view(T, N_KV, HEAD)
        q, k = self.rope(q, pos), self.rope(k, pos)
        kv = (k, v)
        if ctx is None:
            q, k, v = q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(HEAD), enable_gqa=True)
        else:
            k1, v1, third = ctx
            if third.dim() == 1:  # (k1, v1, pos1): step-2 entry, sees step-1 keys at earlier positions
                cmask = third[None, :] < pos[:, None]
            else:                 # (k_ctx, v_ctx, mask_ctx [T, n_ctx]) built by the caller (deeper chain steps)
                cmask = third
            kk, vv = torch.cat([k1, k], 0), torch.cat([v1, v], 0)
            mask = torch.cat([cmask, torch.eye(T, dtype=torch.bool, device=x.device)], 1)
            q, kk, vv = q.transpose(0, 1)[None], kk.transpose(0, 1)[None], vv.transpose(0, 1)[None]
            o = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask[None, None], scale=1.0 / math.sqrt(HEAD), enable_gqa=True)
        o = o[0].transpose(0, 1).reshape(T, N_HEAD * HEAD) * torch.sigmoid(gate)
        return o @ self.w("attn_output.weight").t(), kv

    def moe(self, x):
        T = x.shape[0]
        logits = x.float() @ self.w("ffn_gate_inp.weight").float().t()
        probs = logits.softmax(-1)
        wts, ids = probs.topk(N_USED, -1)
        wts = (wts / wts.sum(-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(x)
        G, U, D = self.w("ffn_gate_exps.weight"), self.w("ffn_up_exps.weight"), self.w("ffn_down_exps.weight")
        if G.requires_grad:  # one unbind per call: its backward builds one full-size gradient, not one per expert slice
            G, U, D = G.unbind(0), U.unbind(0), D.unbind(0)
        flat_ids = ids.reshape(-1)
        order = flat_ids.argsort()
        tok = torch.arange(T, device=x.device).repeat_interleave(N_USED)[order]
        slot = order % N_USED
        counts = torch.bincount(flat_ids, minlength=N_EXP).tolist()
        start = 0
        for e, c in enumerate(counts):
            if c == 0: continue
            t, s = tok[start:start + c], slot[start:start + c]
            xe = x[t]
            ye = (F.silu(xe @ G[e].t()) * (xe @ U[e].t())) @ D[e].t()
            out = out.index_add(0, t, ye * wts[t, s][:, None])
            start += c
        sh = (F.silu(x @ self.w("ffn_gate_shexp.weight").t()) * (x @ self.w("ffn_up_shexp.weight").t())) @ self.w("ffn_down_shexp.weight").t()
        sg = torch.sigmoid(x @ self.w("ffn_gate_inp_shexp.weight").view(-1, 1))
        return out + sh * sg

    def forward(self, tokens, h_prev, pos, ctx=None, full=False):
        """tokens [T] (token k), h_prev [T, HC*N_EMBD] (target h_nextn at k-1), pos [T] -> final hidden [T, N_EMBD].
        full=True also returns the MTP's own h_nextn (flat residual, what a chained draft reads) and its (k, v, pos)."""
        T = tokens.shape[0]
        e = rms(self.embd[tokens], self.w("nextn.enorm.weight"))[:, None, :].expand(T, HC, N_EMBD)
        hn = rms(h_prev.view(T, HC, N_EMBD).to(e.dtype), self.w("nextn.hnorm.weight").view(HC, N_EMBD))
        res = torch.cat([e, hn], -1) @ self.w("nextn.eh_proj.weight").t()
        mixed, inj = self.hc_mix(res, "hc_attn")
        a, (k, v) = self.attn(mixed, pos, ctx)
        res = self.hc_combine(res, a, inj)
        mixed, inj = self.hc_mix(res, "hc_ffn")
        res = self.hc_combine(res, self.moe(mixed), inj)
        head, _ = self.hc_mix(res, "nextn.hc_head", inject=False)
        if full:
            return head, res.reshape(T, HC * N_EMBD), (k, v, pos)
        return head

    def logits(self, head):
        return head @ self.out.t()
