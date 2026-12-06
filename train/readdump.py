import numpy as np, sys

def records(path, d=8192, K=20):
    with open(path, "rb") as f:
        while True:
            b = f.read(4)
            if len(b) < 4: return
            n = int(np.frombuffer(b, np.int32)[0])
            toks = np.frombuffer(f.read(4 * n), np.int32)
            h = np.frombuffer(f.read(2 * n * d), np.uint16).reshape(n, d)
            tid = np.frombuffer(f.read(4 * n * K), np.int32).reshape(n, K)
            tp = np.frombuffer(f.read(2 * n * K), np.float16).reshape(n, K)
            mid = np.frombuffer(f.read(4 * n * K), np.int32).reshape(n, K)
            mp = np.frombuffer(f.read(2 * n * K), np.float16).reshape(n, K)
            yield dict(n=n, toks=toks, h=h, tid=tid, tp=tp, mid=mid, mp=mp)

if __name__ == "__main__":
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for r in records(sys.argv[1]):
        t = r["toks"]; n = r["n"]
        ks = range(max(start, 1), n - 1)
        tgt = np.mean([r["tid"][k, 0] == t[k + 1] for k in ks])
        mtp = np.mean([r["mid"][k, 0] == t[k + 1] for k in ks])
        agree = np.mean([r["mid"][k, 0] == r["tid"][k, 0] for k in ks])
        hb = (r["h"].astype(np.uint32) << 16).view(np.float32)
        print(f"n={n} tgt_top1==next {tgt:.2f}  mtp_top1==next {mtp:.2f}  mtp_top1==tgt_top1 {agree:.2f}  "
              f"tgt_p1 {r['tp'][list(ks), 0].astype(float).mean():.2f}  mtp_p1 {r['mp'][list(ks), 0].astype(float).mean():.2f}  "
              f"|h| {np.abs(hb).mean():.3f} nan {np.isnan(hb).sum()}")
