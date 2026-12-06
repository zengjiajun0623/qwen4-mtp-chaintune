# Parity: PyTorch MTP vs llama.cpp MTP on dumped records (same weights as the dump: UD-Q4_K_XL's blk.40).
import sys, time, torch
import numpy as np
from mtp_torch import MTP, load_gguf_tensors, TRAINABLE, P
from readdump import records

gg = sys.argv[1].split(",")
dump = sys.argv[2]
t0 = time.time()
W = load_gguf_tensors(gg, [P + n for n in TRAINABLE] + ["token_embd.weight", "output.weight"])
print(f"loaded {len(W)} tensors in {time.time()-t0:.0f}s", flush=True)
dt = torch.float32 if "--fp32" in sys.argv else torch.bfloat16
m = MTP(W, dt).cuda().eval()
del W
n1 = n_all = 0; dp = []
with torch.no_grad():
    for r in records(dump):
        n = r["n"]
        tok = torch.from_numpy(r["toks"][1:].astype(np.int64)).cuda()
        hb = torch.from_numpy((r["h"][:-1].astype(np.uint32) << 16).view(np.float32)).cuda()
        pos = torch.arange(1, n, device="cuda")
        lg = m.logits(m(tok, hb, pos)).float()
        p = lg.softmax(-1)
        top1 = lg.argmax(-1).cpu().numpy()
        ref = r["mid"][1:, 0]
        n1 += int((top1 == ref).sum()); n_all += len(ref)
        dp.append((p.max(-1).values.cpu().numpy() - r["mp"][1:, 0].astype(np.float32)))
dp = np.concatenate(dp)
print(f"top1 match {n1}/{n_all} = {n1/n_all:.4f}   p1 diff mean {np.abs(dp).mean():.4f} max {np.abs(dp).max():.4f}")
