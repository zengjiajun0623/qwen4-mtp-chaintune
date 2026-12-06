# Augment a Strata draft vocab with tokens Qwen4 itself generates (count >= MIN in the self-distilled corpus).
# Strata format: int32 ids; base ids keep their order, added ids follow in id order.
# usage: mkvocab.py base.bin seqs.txt meta.jsonl out.bin [min_count]
import json, sys, collections, numpy as np
base, seqs, meta, out = sys.argv[1:5]
mn = int(sys.argv[5]) if len(sys.argv) > 5 else 2
b = np.fromfile(base, dtype=np.int32); bs = set(b.tolist())
cnt = collections.Counter(); tot = 0
for line, m in zip(open(seqs), (json.loads(l) for l in open(meta))):
    g = list(map(int, line.split()))[m["n_prompt"]:]
    tot += len(g); cnt.update(g)
add = sorted(t for t, c in cnt.items() if c >= mn and t not in bs)
v = np.concatenate([b, np.array(add, dtype=np.int32)])
v.tofile(out)
miss_before = sum(c for t, c in cnt.items() if t not in bs) / tot
miss_after = sum(c for t, c in cnt.items() if t not in bs and t not in set(add)) / tot
print(f"base {len(b)} + {len(add)} = {len(v)}; generated-token miss {miss_before:.4f} -> {miss_after:.4f}")
