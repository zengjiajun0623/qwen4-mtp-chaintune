# Put a chain-tuned MTP head (llama.cpp GGUF from export.py) into a copy of an oMLX oQ4e checkpoint
# (mlx-community/Qwen4-35B-A3B-oQ4e-mtp layout). Needs mlx and numpy; GGUF_PY = llama.cpp/gguf-py.
# Only tensors that differ from the stock MTP GGUF are replaced; each is re-quantized with the checkpoint's own setting.
# usage: gguf_mtp_to_omlx.py stock_mtp.gguf tuned_mtp.gguf src_mlx_dir out_mlx_dir
#   stock_mtp.gguf: Unsloth's MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf; out_mlx_dir: unchanged files are symlinked, rewritten shards are new
import json, os, sys
import numpy as np
import mlx.core as mx
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/llama.cpp/gguf-py")))
import gguf
from gguf.quants import dequantize

stock_p, tuned_p, src, dst = sys.argv[1:5]
cfg = json.load(open(f"{src}/config.json")); q = cfg["quantization"]
idx = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]

def load_gguf(p):
    return {t.name: dequantize(t.data, t.tensor_type).astype(np.float32).reshape([int(x) for x in reversed(t.shape)])
            for t in gguf.GGUFReader(p).tensors if t.name.startswith("blk.40.")}
S, T = load_gguf(stock_p), load_gguf(tuned_p)
changed = {n for n in T if not np.array_equal(S[n], T[n])}
print("changed gguf tensors:", sorted(changed))

P = "blk.40."
def plan(G):   # mlx base name -> float32 array, from a GGUF dict
    L = "mtp.layers.0."
    m = {
        "mtp.fc_embedding": G[P + "nextn.eh_proj.weight"][:, :2048],
        "mtp.fc_hidden": G[P + "nextn.eh_proj.weight"][:, 2048:4096],
        "mtp.hyper_connection_mixer.hc_norm": G[P + "nextn.hc_head_norm.weight"],
        "mtp.hyper_connection_mixer.input_mix_weight_down": G[P + "nextn.hc_head_down.weight"],
        "mtp.hyper_connection_mixer.input_mix_weight_up": G[P + "nextn.hc_head_up.weight"],
        "mtp.pre_fc_norm_embedding": G[P + "nextn.enorm.weight"],
        "mtp.pre_fc_norm_hidden": G[P + "nextn.hnorm.weight"],
        L + "attn_hyper_connection.hc_norm": G[P + "hc_attn_norm.weight"],
        L + "attn_hyper_connection.input_mix_weight_up": G[P + "hc_attn_up.weight"],
        L + "attn_hyper_connection.input_mix_weight_down": G[P + "hc_attn_down_inject.weight"][:256],
        L + "attn_hyper_connection.block_inject_weight": G[P + "hc_attn_down_inject.weight"][256:],
        L + "mlp_hyper_connection.hc_norm": G[P + "hc_ffn_norm.weight"],
        L + "mlp_hyper_connection.input_mix_weight_up": G[P + "hc_ffn_up.weight"],
        L + "mlp_hyper_connection.input_mix_weight_down": G[P + "hc_ffn_down_inject.weight"][:256],
        L + "mlp_hyper_connection.block_inject_weight": G[P + "hc_ffn_down_inject.weight"][256:],
        L + "mlp.gate": G[P + "ffn_gate_inp.weight"],
        L + "mlp.shared_expert.down_proj": G[P + "ffn_down_shexp.weight"],
        L + "mlp.shared_expert.gate_proj": G[P + "ffn_gate_shexp.weight"],
        L + "mlp.shared_expert.up_proj": G[P + "ffn_up_shexp.weight"],
        L + "mlp.shared_expert_gate": G[P + "ffn_gate_inp_shexp.weight"],
        L + "self_attn.indexer.k_layernorm": G[P + "indexer.k_norm.weight"],
        L + "self_attn.indexer.q_layernorm": G[P + "indexer.q_norm.weight"],
        L + "self_attn.indexer.index_qk_proj": np.concatenate([G[P + "indexer.q_proj.weight"], G[P + "indexer.k_proj.weight"]]),
        L + "self_attn.k_norm": G[P + "attn_k_norm.weight"],
        L + "self_attn.q_norm": G[P + "attn_q_norm.weight"],
        L + "self_attn.k_proj": G[P + "attn_k.weight"],
        L + "self_attn.q_proj": G[P + "attn_q.weight"],
        L + "self_attn.v_proj": G[P + "attn_v.weight"],
        L + "self_attn.o_proj": G[P + "attn_output.weight"],
    }
    # oMLX stores every RMSNorm weight as (w - 1) and applies (1 + w); llama.cpp stores w
    for k in m:
        if "norm" in k.split(".")[-1]:
            m[k] = m[k] - 1.0
    return m
ms, mt = plan(S), plan(T)
repl = {b: mt[b] for b in mt if not np.array_equal(ms[b], mt[b])}
print(f"mlx tensors to replace: {len(repl)} of {len(mt)} (experts kept)")

os.makedirs(dst, exist_ok=True)
shards_to_write = sorted({idx[b + ".weight"] for b in repl})
for f in os.listdir(src):
    if f not in shards_to_write and not os.path.exists(f"{dst}/{f}"):
        os.symlink(os.path.realpath(f"{src}/{f}"), f"{dst}/{f}")
for f in shards_to_write:
    d, meta = mx.load(f"{src}/{f}", return_metadata=True)
    d = dict(d)
    for b, w in repl.items():
        if idx[b + ".weight"] != f: continue
        old = d[b + ".weight"]
        if b + ".scales" in d:
            qp = q.get(b, {"bits": q["bits"], "group_size": q["group_size"]})
            w2 = w.reshape(old.shape[0], -1)   # e.g. a [n] GGUF vector stored as a [1, n] MLX matrix
            wq, sc, bi = mx.quantize(mx.array(w2).astype(mx.bfloat16), group_size=qp["group_size"], bits=qp["bits"])
            assert wq.shape == old.shape, (b, wq.shape, old.shape)
            d[b + ".weight"], d[b + ".scales"], d[b + ".biases"] = wq, sc.astype(d[b + ".scales"].dtype), bi.astype(d[b + ".biases"].dtype)
        else:
            assert tuple(w.shape) == tuple(old.shape), (b, w.shape, old.shape)
            d[b + ".weight"] = mx.array(w).astype(old.dtype)
    mx.save_safetensors(f"{dst}/{f}", d, metadata=meta)
    print("wrote", f)
print("done:", dst)
