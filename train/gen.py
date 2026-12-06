# Self-distillation data: Qwen4 answers prompts via llama-server /completion; writes exact token ids (prompt + generated).
# usage: gen.py URL prompts.jsonl out_seqs.txt out_meta.jsonl N [threads]
import json, sys, random, threading, urllib.request, queue
url, src, out_seq, out_meta, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4
MAX_SEQ, MAX_PROMPT, MAX_GEN = 2048, 1100, 1500

def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))

items = [json.loads(l) for l in open(src)][:N]
random.seed(2)
q = queue.Queue()
for i, it in enumerate(items): q.put((i, it))
lock = threading.Lock()
fs, fm = open(out_seq, "a"), open(out_meta, "a")
stats = {"done": 0, "tok": 0}

def work():
    while True:
        try: i, it = q.get_nowait()
        except queue.Empty: return
        think = random.random() < 0.5
        try:
            tmpl = post("/apply-template", {"messages": [{"role": "user", "content": it["prompt"]}],
                                            "chat_template_kwargs": {"enable_thinking": think}})["prompt"]
            ptoks = post("/tokenize", {"content": tmpl, "add_special": False, "parse_special": True})["tokens"]
            if len(ptoks) > MAX_PROMPT: continue
            n_gen = min(MAX_GEN, MAX_SEQ - len(ptoks))
            r = post("/completion", {"prompt": ptoks, "n_predict": n_gen, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                                     "return_tokens": True, "cache_prompt": False})
            gtoks = r.get("tokens") or []
            if len(gtoks) < 16: continue
            seq = ptoks + gtoks
            with lock:
                fs.write(" ".join(map(str, seq)) + "\n"); fs.flush()
                fm.write(json.dumps({"i": i, "src": it["src"], "lang": it["lang"], "think": think, "n_prompt": len(ptoks),
                                     "n_gen": len(gtoks)}, ensure_ascii=False) + "\n"); fm.flush()
                stats["done"] += 1; stats["tok"] += len(gtoks)
                if stats["done"] % 20 == 0: print(f"done {stats['done']} gen_tokens {stats['tok']}", flush=True)
        except Exception as e:
            print("err", i, e, flush=True)

ts = [threading.Thread(target=work) for _ in range(threads)]
[t.start() for t in ts]; [t.join() for t in ts]
print(f"finished {stats['done']} seqs, {stats['tok']} generated tokens", flush=True)
