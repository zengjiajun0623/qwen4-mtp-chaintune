# Copy the dump records (and meta/seqs lines) whose meta src is not in EXCLUDE into a new dump. Same order.
# usage: filt.py in.bin in_meta.jsonl in_seqs.txt out.bin out_meta.jsonl out_seqs.txt EXCLUDE[,..]
import json, sys, numpy as np
src, meta, seqs, out, out_meta, out_seqs, excl = sys.argv[1:8]
excl = set(excl.split(","))
D, K = 8192, 20
mm = np.memmap(src, dtype=np.uint8, mode="r")
M = open(meta).readlines(); S = open(seqs).readlines()
off, i, kept = 0, 0, 0
with open(out, "wb") as fo, open(out_meta, "w") as fm, open(out_seqs, "w") as fs:
    while off < len(mm):
        n = int(np.frombuffer(mm[off:off + 4], np.int32)[0])
        size = 4 + 4 * n + 2 * n * D + (4 * n * K + 2 * n * K) * 2
        if json.loads(M[i])["src"] not in excl:
            fo.write(mm[off:off + size].tobytes()); fm.write(M[i]); fs.write(S[i]); kept += 1
        off += size; i += 1
assert i == len(M), (i, len(M))
print(f"records {i}, kept {kept}")
