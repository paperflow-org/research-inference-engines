import glob, os, subprocess, time, common as c

def engine(workload, attempt):
    import sglang as sgl
    kw = [{}, {"context_length": 4096}, {"context_length": 4096, "mem_fraction_static": 0.7}][attempt]
    if c.MAX_LEN and workload in ("text", "vlm"): kw = {**kw, "context_length": c.MAX_LEN}
    return sgl.Engine(model_path=c.model(workload), **kw), kw

def text(a):
    p = c.Probe()
    with p.phase("load"): m, kw = engine("text", a)
    with p.phase("run"): out = m.generate(prompt=[r["prompt"] for r in c.inputs("text")], sampling_params={"temperature": 0, "max_new_tokens": 32})
    p.done("text", [o["text"] for o in out], kw)

def vlm(a):
    from transformers import AutoProcessor
    p = c.Probe()
    with p.phase("load"): m, kw = engine("vlm", a)
    proc = AutoProcessor.from_pretrained(c.model("vlm"))
    rows = c.inputs("vlm")
    prompts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"]}]}], tokenize=False, add_generation_prompt=True) for r in rows]
    with p.phase("run"): out = m.generate(prompt=prompts, image_data=[r["image"] for r in rows], sampling_params={"temperature": 0, "max_new_tokens": 16})
    p.done("vlm", [o["text"] for o in out], kw)

def asr(a):
    # transcription is only exposed through the server
    import requests
    from concurrent.futures import ThreadPoolExecutor
    p = c.Probe(); extra, workers = [
        ([], 32), (["--disable-radix-cache"], 32), (["--disable-radix-cache"], 1),
        # the default chunk of 4096 tokens cuts a 1500-token Whisper encoder input in two, which crashes the scheduler
        (["--chunked-prefill-size", "-1"], 32), (["--chunked-prefill-size", "65536"], 32)][a]
    base = "http://127.0.0.1:30017"
    with p.phase("load"):
        srv = subprocess.Popen(["python3", "-m", "sglang.launch_server", "--model-path", c.model("asr"), "--host", "127.0.0.1", "--port", "30017", *extra])
        while True:
            if srv.poll() is not None: raise RuntimeError(f"server exited with {srv.returncode}")
            try:
                if requests.get(base + "/health", timeout=2).ok: break
            except requests.RequestException: pass
            time.sleep(3)
    def one(r):
        with open(r["wav"], "rb") as f:
            res = requests.post(base + "/v1/audio/transcriptions", files={"file": f}, data={"model": c.model("asr"), "language": "en", "temperature": 0}, timeout=300)
        res.raise_for_status(); return res.json()["text"]
    try:
        with p.phase("run"), ThreadPoolExecutor(workers) as ex: out = list(ex.map(one, c.inputs("asr")))
        p.done("asr", out, {"server_flags": extra, "client_requests_in_flight": workers})
    finally:
        srv.terminate()

def image(a):
    from sglang.multimodal_gen import DiffGenerator
    p = c.Probe()
    kw = [{}, {"dit_cpu_offload": False, "text_encoder_cpu_offload": True}, {"text_encoder_cpu_offload": True, "dit_cpu_offload": True}][a]
    with p.phase("load"): g = DiffGenerator.from_pretrained(model_path=c.model("image"), num_gpus=1, **kw)
    d = c.OUT / f"sglang-images-{a}"; d.mkdir(exist_ok=True)
    with p.phase("run"):
        for i, prompt in enumerate(c.inputs("image")):
            g.generate(sampling_params_kwargs={"prompt": prompt, "seed": i, "width": 1024, "height": 1024, "num_inference_steps": 4, "save_output": True, "output_path": str(d)})
    p.done("image", sorted(f for f in glob.glob(str(d / "**/*"), recursive=True) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))), kw)

if __name__ == "__main__":
    c.main({"text": text, "vlm": vlm, "asr": asr, "image": image})
