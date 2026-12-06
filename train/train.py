# Fine-tune the Qwen4 MTP block on self-distilled dumps (llama-mtp-dump records).
# Loss: soft cross-entropy against the target's next-token top-K distribution at the same position.
# Metric: expected acceptance = p_target(argmax of MTP), by language, on held-out sequences.
# usage: train.py init.gguf dump.bin meta.jsonl outdir [--epochs E] [--lr LR] [--experts] [--eval-only] [--max-steps N]
import argparse, json, math, os, random, time
import numpy as np, torch
import torch.utils.checkpoint
DEV = os.environ.get("MTPFT_DEV", "cuda")
from mtp_torch import MTP, load_gguf_tensors, TRAINABLE, P

D, K = 8192, 20
ap = argparse.ArgumentParser()
ap.add_argument("init"); ap.add_argument("dump"); ap.add_argument("meta"); ap.add_argument("outdir")
ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--experts", action="store_true"); ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--accum", type=int, default=4); ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--chain", action="store_true")
ap.add_argument("--steps", type=int, default=0, help="chained draft steps trained (default 2 with --chain, else 1)")
ap.add_argument("--beta", type=float, default=0.6, help="loss weight decay per chained step (FastMTP)")
ap.add_argument("--eval-steps", type=int, default=4)
ap.add_argument("--holdout", type=float, default=0.06); ap.add_argument("--gen-weight", type=float, default=1.0)
ap.add_argument("--qat", action="store_true", help="train as Strata runs it: --mtp-q4 all projections fake-quantized to Q4_0, experts Q4_0")
ap.add_argument("--runtime-gguf", default="", help="main model GGUF whose token_embd / output.weight the engine actually uses")
ap.add_argument("--draft-vocab", default="", help="Strata draft_vocab.bin: softmax over these rows only, as the engine does")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
log = open(os.path.join(a.outdir, "train.log"), "a")
def say(*x):
    s = " ".join(map(str, x)); print(s, flush=True); log.write(s + "\n"); log.flush()

# index the dump (records are variable length)
mm = np.memmap(a.dump, dtype=np.uint8, mode="r")
offs, off = [], 0
while off < len(mm):
    n = int(np.frombuffer(mm[off:off + 4], np.int32)[0]); offs.append((off, n))
    off += 4 + 4 * n + 2 * n * D + (4 * n * K + 2 * n * K) * 2
meta = [json.loads(l) for l in open(a.meta)]
assert len(meta) >= len(offs), (len(meta), len(offs))
recs = list(zip(offs, meta[:len(offs)]))
random.seed(0); idx = list(range(len(recs))); random.shuffle(idx)
n_hold = max(4, int(len(idx) * a.holdout))
hold, train = idx[:n_hold], idx[n_hold:]
say(f"records {len(recs)} train {len(train)} holdout {len(hold)}")

def get(i):
    (o, n), m = recs[i]
    p = o + 4
    toks = np.frombuffer(mm[p:p + 4 * n], np.int32); p += 4 * n
    h = np.frombuffer(mm[p:p + 2 * n * D], np.uint16).reshape(n, D); p += 2 * n * D
    tid = np.frombuffer(mm[p:p + 4 * n * K], np.int32).reshape(n, K); p += 4 * n * K
    tp = np.frombuffer(mm[p:p + 2 * n * K], np.float16).reshape(n, K)
    return n, toks, h, tid, tp, m

def batch(i):
    n, toks, h, tid, tp, m = get(i)
    tok = torch.from_numpy(toks[1:].astype(np.int64)).to(DEV)
    hb = torch.from_numpy((h[:-1].astype(np.uint32) << 16).view(np.float32)).to(DEV)
    pos = torch.arange(1, n, device=DEV)
    ti = torch.from_numpy(tid[1:].astype(np.int64)).to(DEV)
    if VMAP is not None:   # full-vocab ids -> draft-vocab rows; ids outside the draft vocab get no target mass
        ti = VMAP[ti]
    tpp = torch.from_numpy(tp[1:].astype(np.float32)).to(DEV)
    w = torch.ones(n - 1, device=DEV)
    w[: max(0, m["n_prompt"] - 1)] = 1.0 / a.gen_weight  # positions >= n_prompt-1 predict generated tokens
    if VMAP is not None:
        tpp = torch.where(ti >= 0, tpp, torch.zeros_like(tpp)); ti = ti.clamp(min=0)
    return tok, hb, pos, ti, tpp, w, m

W = load_gguf_tensors([a.init], [P + n for n in TRAINABLE] + ["token_embd.weight", "output.weight"])
if a.runtime_gguf:
    R = load_gguf_tensors([a.runtime_gguf], ["token_embd.weight", "output.weight"])
    W["token_embd.weight"], W["output.weight"] = R["token_embd.weight"], R["output.weight"]; del R
VMAP = None
if a.draft_vocab:
    v = torch.from_numpy(np.fromfile(a.draft_vocab, dtype=np.int32).astype(np.int64))
    W["output.weight"] = W["output.weight"][v]
    VMAP = torch.full((248320,), -1, dtype=torch.long); VMAP[v] = torch.arange(len(v)); VMAP = VMAP.to(DEV)
model = MTP(W, torch.bfloat16).to(DEV); del W
if a.qat:
    from mtp_torch import q4_0_roundtrip
    model.qat = True
    with torch.no_grad():
        for n in ("ffn_gate_exps_weight", "ffn_up_exps_weight", "ffn_down_exps_weight"):
            model.p[n].copy_(q4_0_roundtrip(model.p[n]))
        if a.draft_vocab: model.out.copy_(q4_0_roundtrip(model.out))
say(f"qat={a.qat} runtime_gguf={bool(a.runtime_gguf)} draft_vocab={len(VMAP) if VMAP is not None else 0} head rows={model.out.shape[0]}")
params = []
for name, prm in model.p.items():
    train_it = a.experts or "_exps_" not in name
    prm.requires_grad_(train_it and not a.eval_only)
    if prm.requires_grad: params.append(prm)
say(f"trainable params {sum(p.numel() for p in params)/1e6:.1f}M")
# fp32 master copies for the trainable bf16 params
master = [p.detach().float().clone().requires_grad_(False) for p in params]
opt = torch.optim.AdamW(master, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, foreach=False) if params else None

def chain_heads(tok, hb, pos, K):
    """Run K chained draft steps. Step j entry at position q reads token q and the step-(j-1) residual at q-1 and
    attends: step-1 keys at positions <= q-j+1 (the accepted context), step-i keys (1<i<j) at position q-j+i (its own
    chain), and itself. Returns [(head_j, offset)], offset = rows dropped from the front (j-1)."""
    head, res, (k1, v1, p1) = model(tok, hb, pos, full=True)
    out = [(head, 0)]
    keys = [(k1, v1, p1)]
    for j in range(2, K + 1):
        T = tok.shape[0] - (j - 1)
        if T <= 0: break
        q = pos[j - 1:]
        masks = [keys[0][2][None, :] <= (q - j + 1)[:, None]]
        for i in range(2, j):
            masks.append(keys[i - 1][2][None, :] == (q - j + i)[:, None])
        kc = torch.cat([kk for kk, _, _ in keys], 0); vc = torch.cat([vv for _, vv, _ in keys], 0)
        head, res, (kj, vj, pj) = model(tok[j - 1:], res[:-1], q, ctx=(kc, vc, torch.cat(masks, 1)), full=True)
        out.append((head, j - 1)); keys.append((kj, vj, pj))
    return out

def _chunk_ce(h, ti_c, tpp_c, w_c):
    lg = model.logits(h).float()
    lq = lg.gather(1, ti_c) - torch.logsumexp(lg, -1)[:, None]
    tt = tpp_c / tpp_c.sum(-1, keepdim=True).clamp_min(1e-6)
    return (-(tt * lq).sum(-1) * w_c).sum()

def chunked_loss(head, ti, tpp, w, chunk=512):
    tot, acc_e, n = 0.0, 0.0, 0
    for s in range(0, head.shape[0], chunk):
        h, ti_c, tpp_c, w_c = head[s:s + chunk], ti[s:s + chunk], tpp[s:s + chunk], w[s:s + chunk]
        if torch.is_grad_enabled():
            # training: recompute the vocab logits in backward instead of keeping [chunk, vocab] fp32 per chunk and step
            tot = tot + torch.utils.checkpoint.checkpoint(_chunk_ce, h, ti_c, tpp_c, w_c, use_reentrant=False)
        else:
            lg = model.logits(h).float()
            tot = tot + _chunk_ce(h, ti_c, tpp_c, w_c)
            am = lg.argmax(-1, keepdim=True)
            acc_e += ((ti_c == am).float() * tpp_c).sum().item()
        n += h.shape[0]
    return tot, acc_e, n

@torch.no_grad()
def evaluate(tag):
    model.eval()
    by = {}
    for i in hold:
        tok, hb, pos, ti, tpp, w, m = batch(i)
        g0 = max(0, m["n_prompt"] - 1)
        for j, (head, off) in enumerate(chain_heads(tok, hb, pos, a.eval_steps), 1):
            g = max(0, g0 - off)
            _, acc_e, n = chunked_loss(head[g:], ti[off:][g:], tpp[off:][g:], w[off:][g:])
            k = m["lang"] + ("" if j == 1 else f"_step{j}")
            by.setdefault(k, [0.0, 0]); by[k][0] += acc_e; by[k][1] += n
    s1 = {k: v for k, v in by.items() if "_step" not in k}
    tot = sum(v[0] for v in s1.values()) / max(1, sum(v[1] for v in s1.values()))
    say(f"[eval {tag}] expected accept (generated tokens): all {tot:.4f} " + " ".join(f"{k} {v[0]/v[1]:.4f} (n={v[1]})" for k, v in sorted(by.items())))
    model.train()
    return tot

evaluate("init")
if a.eval_only: raise SystemExit
steps_total = int(len(train) * a.epochs / a.accum)
if a.max_steps: steps_total = min(steps_total, a.max_steps)
say(f"optimizer steps {steps_total}")
step, t0, run_loss, run_n = 0, time.time(), 0.0, 0
order = []
while len(order) < steps_total * a.accum:
    o = train[:]; random.shuffle(o); order += o
order = order[: steps_total * a.accum]
model.train()
for it, i in enumerate(order):
    tok, hb, pos, ti, tpp, w, m = batch(i)
    with torch.autocast(DEV, dtype=torch.bfloat16):
        KS = a.steps or (2 if a.chain else 1)
        loss, wsum = 0.0, 0.0
        for j, (head, off) in enumerate(chain_heads(tok, hb, pos, KS), 1):
            bw = (a.beta ** (j - 1)) if KS > 2 else 1.0   # v2 (K=2) used equal weights
            lj, _, _ = chunked_loss(head, ti[off:], tpp[off:], w[off:])
            loss = loss + bw * lj; wsum = wsum + bw * w[off:].sum()
    (loss / (wsum * a.accum)).backward()
    run_loss += loss.item() / wsum.item(); run_n += 1
    if (it + 1) % a.accum == 0:
        lr = a.lr * min(1.0, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / max(1, steps_total)))
        for g in opt.param_groups: g["lr"] = lr
        for p, mp in zip(params, master):
            mp.grad = p.grad.float() if p.grad is not None else torch.zeros_like(mp)
            p.grad = None
        torch.nn.utils.clip_grad_norm_(master, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, mp in zip(params, master): p.copy_(mp.to(p.dtype))
        step += 1
        if step % 25 == 0:
            say(f"step {step}/{steps_total} loss {run_loss/run_n:.4f} lr {lr:.2e} {time.time()-t0:.0f}s"); run_loss = run_n = 0
        if step % 500 == 0 or step == steps_total:
            evaluate(f"step {step}")
torch.save({n: p.detach().float().cpu() for n, p in model.p.items() if p.requires_grad}, os.path.join(a.outdir, "mtp_trained.pt"))
say("saved", os.path.join(a.outdir, "mtp_trained.pt"))
