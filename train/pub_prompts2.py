# Second batch of public prompts (a second public batch). Dedupes against used prompts.
# usage: pub_prompts2.py used.jsonl out.jsonl
import json, random, sys, urllib.request, urllib.parse
random.seed(11)
used = {json.loads(l)["prompt"][:200] for l in open(sys.argv[1])}

def total(ds, config, split):
    q = urllib.parse.urlencode({"dataset": ds, "config": config, "split": split, "offset": 0, "length": 1})
    try: return json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60))["num_rows_total"]
    except Exception as e: print("total fail", ds, config, e, file=sys.stderr); return 0

def rows(ds, config, split, n):
    T = total(ds, config, split)
    if T == 0: return []
    out = []
    offs = sorted(random.sample(range(0, max(T - 100, 1)), min(max(1, n // 50), max(1, T // 100))))
    for off in offs:
        q = urllib.parse.urlencode({"dataset": ds, "config": config, "split": split, "offset": off, "length": 100})
        try: out += [r["row"] for r in json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60))["rows"]]
        except Exception as e: print("skip", ds, off, e, file=sys.stderr)
    random.shuffle(out)
    return out

res = []
def add(src, lang, p, cap):
    p = (p or "").strip()
    if p and p[:200] not in used and len(p) < 3000 and sum(1 for r in res if r["src"] == src) < cap:
        used.add(p[:200]); res.append({"src": src, "lang": lang, "prompt": p})

for r in rows("shibing624/alpaca-zh", "default", "train", 600):
    add("alpaca-zh", "zh", r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else ""), 350)
for cfg, cap in [("segmentfault", 250), ("zhihu", 150), ("xhs", 100), ("finance", 50), ("coig_pc", 100), ("exam", 50)]:
    for r in rows("m-a-p/COIG-CQIA", cfg, "train", cap * 2):
        add("coig-" + cfg, "zh", r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else ""), cap)
for r in rows("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", 500):
    add("magicoder", "en", r.get("problem"), 250)
for r in rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", 300):
    add("ultrachat", "en", r.get("prompt"), 150)
random.shuffle(res)
with open(sys.argv[2], "w") as f:
    for o in res: f.write(json.dumps(o, ensure_ascii=False) + "\n")
import collections
print(len(res), collections.Counter(o["src"] for o in res))
