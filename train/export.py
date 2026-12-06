# Write trained MTP weights into a copy of the MTP GGUF, in place (same tensor types and sizes, same layout).
# usage: export.py base.gguf trained.pt out.gguf
import os, shutil, sys
import numpy as np, torch
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/llama.cpp/gguf-py")))  # llama.cpp gguf-py
import gguf
from gguf.quants import quantize, dequantize
from mtp_torch import P

base, ckpt, out = sys.argv[1:4]
sd = torch.load(ckpt)
shutil.copyfile(base, out)
r = gguf.GGUFReader(out, "r+")
changed = 0
for t in r.tensors:
    if not t.name.startswith(P): continue
    key = t.name[len(P):].replace(".", "_")
    if key not in sd: continue
    new = sd[key].numpy().astype(np.float32)
    shape = [int(x) for x in reversed(t.shape)]
    old = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(shape)
    assert new.shape == old.shape, (t.name, new.shape, old.shape)
    ob = old.view(np.uint32); oldb = (((ob + 0x7FFF + ((ob >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)
    if np.array_equal(new, old) or np.array_equal(new, oldb): continue  # untouched (frozen) tensor: keep original bytes
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        enc = new.astype(np.float32)
    elif t.tensor_type == gguf.GGMLQuantizationType.BF16:
        u = new.view(np.uint32); enc = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    else:
        enc = quantize(new.reshape(-1, shape[-1]), t.tensor_type)
    enc = np.ascontiguousarray(enc).view(np.uint8).reshape(-1)
    dst = t.data.view(np.uint8).reshape(-1)
    assert enc.size == dst.size, (t.name, enc.size, dst.size)
    dst[:] = enc
    rel = np.abs(new - old).mean() / (np.abs(old).mean() + 1e-12)
    print(f"{t.name} {t.tensor_type.name} rel change {rel:.2e}")
    changed += 1
r.data.flush()
print("tensors rewritten:", changed)
