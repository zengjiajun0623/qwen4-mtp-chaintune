import json, sys, urllib.request, time, math
url, key, model = sys.argv[1], sys.argv[2], sys.argv[3]
prompts = {
 "code": "Write a Python function that parses an ISO 8601 duration string like P3DT4H5M into seconds, with tests.",
 "zh": "用中文解释一下为什么混合专家模型（MoE）在单卡上推理时，激活参数比总参数更决定速度。写三段。",
 "think": "A train leaves at 9:40 and travels 237 km at 82 km/h, then waits 13 minutes, then 61 km at 110 km/h. When does it arrive? Show reasoning.",
}
res=[]
for name, p in prompts.items():
    body = {"model":model,"messages":[{"role":"user","content":p}], "max_tokens":1024, "temperature":1.0, "top_p":0.95, "top_k":20, "stream":True}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type":"application/json","Authorization":"Bearer "+key})
    t0=time.time(); first=None; n=0
    for line in urllib.request.urlopen(req, timeout=900):
        line=line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        d=json.loads(line[5:]); ch=d.get("choices") or [{}]
        delta=ch[0].get("delta",{})
        if delta.get("content") or delta.get("reasoning_content"):
            n+=1
            if first is None: first=time.time()
    dt=time.time()-first
    tps=(n-1)/dt; res.append(tps)
    print(f"{name}: {tps:.1f} tok/s (chunks={n}, ttft={first-t0:.2f}s)", flush=True)
print("gmean", round(math.exp(sum(map(math.log,res))/len(res)),1))
