# Sample public prompts via the HF datasets-server rows API. Output jsonl {"src","lang","prompt"}.
import json, random, sys, urllib.request, urllib.parse
random.seed(1)

def rows(ds, config, split, n, total):
    out = []
    offs = sorted(random.sample(range(0, max(total - 100, 1)), max(1, n // 100)))
    for off in offs:
        q = urllib.parse.urlencode({"dataset": ds, "config": config, "split": split, "offset": off, "length": 100})
        try:
            d = json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60))
            out += [r["row"] for r in d["rows"]]
        except Exception as e:
            print("skip", ds, off, e, file=sys.stderr)
    return out[:n]

res = []
for r in rows("shibing624/alpaca-zh", "default", "train", 600, 48000):
    p = (r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else "")).strip()
    if p: res.append({"src": "alpaca-zh", "lang": "zh", "prompt": p})
for cfg in ["zhihu", "segmentfault", "wikihow", "ruozhiba"]:
    for r in rows("m-a-p/COIG-CQIA", cfg, "train", 200, 2000):
        p = (r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else "")).strip()
        if p: res.append({"src": "coig-" + cfg, "lang": "zh", "prompt": p})
for r in rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", 600, 200000):
    if r.get("prompt"): res.append({"src": "ultrachat", "lang": "en", "prompt": r["prompt"]})
for r in rows("iamtarun/python_code_instructions_18k_alpaca", "default", "train", 400, 18000):
    p = (r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else "")).strip()
    if p: res.append({"src": "pycode", "lang": "en", "prompt": p})
random.shuffle(res)
with open(sys.argv[1], "w") as f:
    for o in res: f.write(json.dumps(o, ensure_ascii=False) + "\n")
import collections
print(len(res), collections.Counter(o["src"] for o in res))
