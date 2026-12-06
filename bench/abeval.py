# A/B decode eval on held-out prompts against a Strata server (stream, chunk count / wall time after first token).
# usage: abeval.py URL KEY prompts.jsonl TAG N
import json, sys, time, math, random, urllib.request
url, key, src, tag, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
items = [json.loads(l) for l in open(src)][:N]
random.seed(7)
by = {}
for it in items:
    think = random.random() < 0.5
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": it["prompt"]}], "max_tokens": 800,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "stream": True, "reasoning_effort": "high" if think else "off"}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    first = None; n = 0
    try:
        for line in urllib.request.urlopen(req, timeout=900):
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d = json.loads(line[5:]); ch = d.get("choices") or [{}]
            dl = ch[0].get("delta", {})
            if dl.get("content") or dl.get("reasoning_content"):
                n += 1
                if first is None: first = time.time()
    except Exception as e:
        print("err", e, flush=True); continue
    if first is None or n < 20: continue
    dt = time.time() - first
    k = it["lang"]; by.setdefault(k, [0, 0.0]); by[k][0] += n - 1; by[k][1] += dt
for k, (n, dt) in sorted(by.items()):
    print(f"{tag} {k}: {n/dt:.1f} tok/s over {n} tokens", flush=True)
tn = sum(v[0] for v in by.values()); tt = sum(v[1] for v in by.values())
print(f"{tag} all: {tn/tt:.1f} tok/s over {tn} tokens", flush=True)
