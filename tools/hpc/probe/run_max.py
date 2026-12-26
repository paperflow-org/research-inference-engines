import base64, io, json, subprocess, time, urllib.request, common as c
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:8000"

def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]}")

def serve(workload, attempt, p):
    extra = [[], ["--max-length", "4096"], ["--max-length", "4096", "--device-memory-utilization", "0.8"]][attempt]
    if c.MAX_LEN and workload in ("text", "vlm"): extra = ["--max-length", str(c.MAX_LEN)]
    with p.phase("load"):
        srv = subprocess.Popen(["max", "serve", "--model", c.model(workload), *extra])
        while True:
            if srv.poll() is not None: raise RuntimeError(f"max serve exited with {srv.returncode}")
            try:
                urllib.request.urlopen(BASE + "/health", timeout=2); break
            except Exception: time.sleep(5)
    return srv, {"server_flags": extra}

def chat(workload, content, n):
    return post("/v1/chat/completions", {"model": c.model(workload), "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": n,
                                         "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]["message"]["content"]

def text(a):
    p = c.Probe(); srv, kw = serve("text", a, p)
    try:
        def one(r):
            return post("/v1/completions", {"model": c.model("text"), "prompt": r["prompt"], "temperature": 0, "max_tokens": 32})["choices"][0]["text"]
        with p.phase("run"), ThreadPoolExecutor(32) as ex: out = list(ex.map(one, c.inputs("text")))
        p.done("text", out, kw)
    finally: srv.terminate()

def vlm(a):
    p = c.Probe(); srv, kw = serve("vlm", a, p)
    try:
        def one(r):
            return chat("vlm", [{"type": "image_url", "image_url": {"url": c.data_url(r["image"])}}, {"type": "text", "text": r["question"]}], 16)
        with p.phase("run"), ThreadPoolExecutor(8) as ex: out = list(ex.map(one, c.inputs("vlm")))
        p.done("vlm", out, kw)
    finally: srv.terminate()

def find_images(node, found):
    from PIL import Image
    if isinstance(node, dict):
        for v in node.values(): find_images(v, found)
    elif isinstance(node, list):
        for v in node: find_images(v, found)
    elif isinstance(node, str) and len(node) > 10000:
        found.append(Image.open(io.BytesIO(base64.b64decode(node.split(",")[-1]))))

def image(a):
    p = c.Probe(); srv, kw = serve("image", a, p)
    try:
        out = []
        with p.phase("run"):
            for i, prompt in enumerate(c.inputs("image")):
                find_images(post("/v1/responses", {"model": c.model("image"), "input": prompt, "seed": i,
                                                   "provider_options": {"image": {"width": 1024, "height": 1024, "steps": 4}}}), out)
        p.done("image", out, kw)
    finally: srv.terminate()

if __name__ == "__main__":
    c.main({"text": text, "vlm": vlm, "image": image})
