# Copy-heavy decode bench (what pi does when it rewrites a file): the answer mostly repeats the prompt.
# usage: editbench.py URL KEY TAG   (files next to this script: src_code.py, src_zh.txt, src_cfg.json)
import json, sys, time, math, os, urllib.request
url, key, tag = sys.argv[1], sys.argv[2], sys.argv[3]
D = os.path.dirname(os.path.abspath(__file__))
code = open(f"{D}/src_code.py").read()
zh = open(f"{D}/src_zh.txt").read()
cfg = open(f"{D}/src_cfg.json").read()
tasks = {
    "code_edit": "Rename every occurrence of the word `connection` to `link` (keep the case style of each occurrence) in the file below. "
                 "Reply with the complete updated file in one ```python block and nothing else.\n\n```python\n" + code + "```",
    "zh_edit": "把下面这篇文章里的“列车”全部改成“车辆”，其余一字不改。只输出修改后的完整全文，不要任何说明。\n\n" + zh,
    "json_edit": "In the JSON below, set every integer value to twice its value and change nothing else. "
                 "Reply with the complete JSON in one ```json block and nothing else.\n\n```json\n" + cfg + "```",
}
res = []
for name, p in tasks.items():
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": p}], "max_tokens": 6000,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "reasoning_effort": "off", "stream": True}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t0 = time.time(); first = None; n = 0
    for line in urllib.request.urlopen(req, timeout=900):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        d = json.loads(line[5:]); ch = d.get("choices") or [{}]
        delta = ch[0].get("delta", {})
        if delta.get("content") or delta.get("reasoning_content"):
            n += 1
            if first is None: first = time.time()
    tps = (n - 1) / (time.time() - first); res.append(tps)
    print(f"{tag} {name}: {tps:.1f} tok/s (chunks={n}, ttft={first - t0:.2f}s)", flush=True)
print(f"{tag} edit gmean", round(math.exp(sum(map(math.log, res)) / len(res)), 1), flush=True)
