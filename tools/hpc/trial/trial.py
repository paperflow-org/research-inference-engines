"""One trial: one program, one workload, one configuration, one process.

Usage: python3 trial.py WORKLOAD. From the environment: ENGINE, RESULT, OUT, WORK, INPUTS (the folder
of one input set), WARMUP (items run first, untimed) and SETTINGS (a JSON object of
rules/tuning-space.yaml settings; missing or "default" means unset).

Each program gives three steps: prepare (what a client does before handing inputs over, not timed),
run (timed, from the first input handed in to the last output returned) and, where outputs need
decoding, post (not timed). score.py turns the result into throughput and quality.
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "probe"))
import common as c

S = {k: v for k, v in json.loads(os.environ.get("SETTINGS") or "{}").items() if v != "default"}
WARMUP = int(os.environ.get("WARMUP") or 0)
MAX_LEN = 4096          # batch-settings max_request_tokens
NEW_TOKENS = {"text": 1024, "vlm": 1024, "asr": 200}
REQUEST_TIMEOUT = 1800  # a queued request may wait for the whole run
SERVERS = []


def pick(*names):
    return {n: S[n] for n in names if n in S}


def same(rows):
    return rows


def waves(rows):
    import numpy as np
    data = np.load(c.IN / "asr.npz")
    return [data[r["key"]] for r in rows]


def every(fn, rows, workers=None):
    """All rows at once, one thread each, results in order."""
    with ThreadPoolExecutor(workers or len(rows)) as ex:
        return list(ex.map(fn, rows))


def free_port():
    """Another job on the same node shares the network, so a fixed port could reach its server."""
    import socket
    with socket.socket() as s:
        s.bind(("0.0.0.0", 0))
        return str(s.getsockname()[1])


def serve(cmd, health):
    import urllib.request
    srv = subprocess.Popen(cmd)
    SERVERS.append(srv)
    while True:
        if srv.poll() is not None:
            raise RuntimeError(f"server exited with {srv.returncode}")
        try:
            urllib.request.urlopen(health, timeout=2)
            return srv
        except Exception:
            time.sleep(3)


def flags(settings):
    return [x for k, v in settings.items() for x in ("--" + k.replace("_", "-"), str(v))]


def from_b64(texts):
    import base64, io
    from PIL import Image
    return [Image.open(io.BytesIO(base64.b64decode(t.split(",")[-1]))) for t in texts]


def stop_servers():
    for srv in SERVERS:
        srv.terminate()
    for srv in SERVERS:
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()


def vllm(workload, p):
    from vllm import LLM, SamplingParams
    kw = pick("max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "attention_backend")
    if workload != "asr":
        kw["max_model_len"] = MAX_LEN
    with p.phase("load"):
        m = LLM(model=c.model(workload), **kw)
    sp = SamplingParams(temperature=0, max_tokens=NEW_TOKENS[workload])

    def prepare(rows):
        if workload == "text":
            return [r["prompt"] for r in rows]
        if workload == "asr":
            return [{"prompt": c.WHISPER_PROMPT, "multi_modal_data": {"audio": (w, 16000)}} for w in waves(rows)]
        return [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": c.data_url(r["image"])}},
                                              {"type": "text", "text": r["question"]}]}] for r in rows]
    call = m.chat if workload == "vlm" else m.generate
    return prepare, lambda req: [o.outputs[0].text for o in call(req, sp)], kw


def sglang(workload, p):
    if workload == "image":
        return sglang_image(p)
    if workload == "asr":
        # transcription is only exposed through the server; chunked prefill off is required (batch-settings)
        kw = {"chunked_prefill_size": -1, **pick("max_running_requests", "mem_fraction_static")}
        port = free_port()
        base = "http://127.0.0.1:" + port
        with p.phase("load"):
            serve(["python3", "-m", "sglang.launch_server", "--model-path", c.model("asr"), "--host", "127.0.0.1",
                   "--port", port, *flags(kw)], base + "/health")

        def one(r):
            import requests
            with open(r["wav"], "rb") as f:
                res = requests.post(base + "/v1/audio/transcriptions", files={"file": f}, timeout=REQUEST_TIMEOUT,
                                    data={"model": c.model("asr"), "language": "en", "temperature": 0})
            res.raise_for_status()
            return res.json()["text"]
        return same, lambda rows: every(one, rows), kw
    import sglang as sgl
    kw = {"context_length": MAX_LEN, **pick("max_running_requests", "chunked_prefill_size", "mem_fraction_static", "attention_backend")}
    with p.phase("load"):
        m = sgl.Engine(model_path=c.model(workload), **kw)
    sp = {"temperature": 0, "max_new_tokens": NEW_TOKENS[workload]}
    if workload == "text":
        return (lambda rows: [r["prompt"] for r in rows],
                lambda req: [o["text"] for o in m.generate(prompt=req, sampling_params=sp)], kw)
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(c.model("vlm"))

    def run(rows):
        prompts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"]}]}],
                                            tokenize=False, add_generation_prompt=True) for r in rows]
        return [o["text"] for o in m.generate(prompt=prompts, image_data=[r["image"] for r in rows], sampling_params=sp)]
    return same, run, kw


def sglang_image(p):
    batch = S.get("batching_max_size", 1)
    compile_ = S.get("enable_torch_compile", False)
    gen = {"width": 1024, "height": 1024, "num_inference_steps": 4}
    if batch == 1:
        from sglang.multimodal_gen import DiffGenerator
        kw = pick("enable_torch_compile")
        with p.phase("load"):
            g = DiffGenerator.from_pretrained(model_path=c.model("image"), num_gpus=1, **kw)

        def run(prompts):
            return [g.generate(sampling_params_kwargs={"prompt": prompt, "seed": i, **gen, "save_output": False}).frames[0]
                    for i, prompt in enumerate(prompts)]

        def post(frames):
            from PIL import Image
            return [Image.fromarray(f) for f in frames]
        return same, run, kw, post
    kw = {"batching_max_size": batch}
    port = free_port()
    base = "http://127.0.0.1:" + port
    with p.phase("load"):
        serve(["sglang", "serve", "--model-path", c.model("image"), "--host", "127.0.0.1", "--port", port,
               *flags(kw), *(["--enable-torch-compile"] if compile_ else [])], base + "/health")

    def one(item):
        import requests
        i, prompt = item
        res = requests.post(base + "/v1/images/generations", timeout=REQUEST_TIMEOUT, json={
            "model": c.model("image"), "prompt": prompt, "size": "1024x1024", "seed": i, "num_inference_steps": 4,
            "response_format": "b64_json"})
        if not res.ok:
            raise RuntimeError(f"HTTP {res.status_code}: {res.text[:300]}")
        return res.json()["data"][0]["b64_json"]
    return same, lambda prompts: every(one, list(enumerate(prompts))), {**kw, "enable_torch_compile": compile_}, from_b64


def trtllm(workload, p):
    if workload == "image":
        return trtllm_image(p)
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig, SchedulerConfig
    kw = pick("max_batch_size", "max_num_tokens", "enable_chunked_prefill", "attn_backend", "disable_overlap_scheduler", "max_input_len")
    kv = pick("free_gpu_memory_fraction", "cross_kv_cache_fraction", "enable_block_reuse")
    if S.get("use_python_scheduler"):
        kw["scheduler_config"] = SchedulerConfig(use_python_scheduler=True)
    if workload == "asr":
        # required: without any one of these three, speech does not run (batch-settings)
        kv.setdefault("cross_kv_cache_fraction", 0.5)
        kv.setdefault("enable_block_reuse", False)
        kw.setdefault("max_input_len", 1500)
    else:
        kw["max_seq_len"] = MAX_LEN
    if kv:
        kw["kv_cache_config"] = KvCacheConfig(**kv)
    with p.phase("load"):
        m = LLM(model=c.model(workload), **kw)
    sp = SamplingParams(max_tokens=NEW_TOKENS[workload], top_k=1)

    def texts(req):
        return [o.outputs[0].text for o in m.generate(req, sp)]
    if workload == "text":
        return lambda rows: [r["prompt"] for r in rows], texts, kw
    if workload == "asr":
        return (lambda rows: [{"prompt": c.WHISPER_PROMPT, "multi_modal_data": {"audio": [(w, 16000)]}} for w in waves(rows)]), texts, kw
    from tensorrt_llm.inputs import default_multimodal_input_loader
    mtype = json.load(open(c.model("vlm") + "/config.json"))["model_type"]

    def run(rows):
        return texts(default_multimodal_input_loader(
            tokenizer=m.tokenizer, model_dir=str(m._hf_model_dir), model_type=mtype, modality="image",
            prompts=[r["question"] for r in rows], media=[r["image"] for r in rows], image_data_format="pt",
            num_frames=8, device="cpu"))
    return same, run, kw


def trtllm_image(p):
    from tensorrt_llm import VisualGen
    from tensorrt_llm.visual_gen.args import AttentionConfig, CudaGraphConfig, TorchCompileConfig, VisualGenArgs
    kw = {}
    if "torch_compile" in S:
        kw["torch_compile_config"] = TorchCompileConfig(enable=S["torch_compile"])
    if "cuda_graph" in S:
        kw["cuda_graph_config"] = CudaGraphConfig(enable=S["cuda_graph"])
    if "attention_backend" in S:
        kw["attention_config"] = AttentionConfig(backend=S["attention_backend"])
    n = S.get("batch_size", 1)
    with p.phase("load"):
        g = VisualGen(model=c.model("image"), args=VisualGenArgs(model=c.model("image"), **kw))
    q = g.default_params
    q.height, q.width, q.num_inference_steps = 1024, 1024, 4

    def run(prompts):
        out = []
        for start in range(0, len(prompts), n):
            q.seed = start
            res = g.generate(inputs=prompts[start] if n == 1 else prompts[start:start + n], params=q)
            out.extend([res] if n == 1 else res)
        return out

    def post(results):
        from PIL import Image
        images = []
        for r in results:
            if r.image is None:
                raise RuntimeError(f"no image: {r.error}")
            t = r.image[0] if r.image.ndim == 4 else r.image
            images.append(Image.fromarray(t.cpu().numpy()))
        return images
    return same, run, {**kw, "batch_size": n}, post


def lmdeploy(workload, p):
    from lmdeploy import pipeline, PytorchEngineConfig, TurbomindEngineConfig, GenerationConfig
    config = TurbomindEngineConfig if workload == "text" else PytorchEngineConfig
    kw = {"session_len": MAX_LEN, **pick("max_batch_size", "cache_max_entry_count", "max_prefill_token_num")}
    with p.phase("load"):
        m = pipeline(c.model(workload), backend_config=config(**kw))
    gen = GenerationConfig(max_new_tokens=NEW_TOKENS[workload], do_sample=False)
    applied = {"backend": config.__name__, **kw}
    if workload == "text":
        return (lambda rows: [r["prompt"] for r in rows],
                lambda req: [o.text for o in m(req, gen_config=gen, do_preprocess=False)], applied)
    from PIL import Image
    # LMDeploy keeps the order of the pair, and every other program gets the image before the question
    return (lambda rows: [(Image.open(r["image"]).convert("RGB"), r["question"]) for r in rows],
            lambda req: [o.text for o in m(req, gen_config=gen)], applied)


def max_(workload, p):
    import run_max as mx
    kw = pick("max_batch_size", "max_batch_input_tokens", "device_memory_utilization")
    if workload == "vlm":
        # required: the vision encoder runs out of memory without either one (batch-settings)
        kw.setdefault("max_batch_size", 32)
        kw.setdefault("device_memory_utilization", 0.7)
    extra = flags(kw) + (["--max-length", str(MAX_LEN)] if workload != "image" else [])
    with p.phase("load"):
        port = free_port()
        mx.BASE = "http://127.0.0.1:" + port
        serve(["max", "serve", "--model", c.model(workload), "--port", port, *extra], mx.BASE + "/health")
    applied = {"server_flags": extra}
    if workload == "image":
        def one(item):
            i, prompt = item
            found = []
            mx.find_images(mx.post("/v1/responses", {"model": c.model("image"), "input": prompt, "seed": i,
                                                     "provider_options": {"image": {"width": 1024, "height": 1024, "steps": 4}}},
                                   REQUEST_TIMEOUT), found)
            return found[0]
        return same, lambda prompts: every(one, list(enumerate(prompts))), applied
    if workload == "text":
        def one(body):
            return mx.post("/v1/completions", body, REQUEST_TIMEOUT)["choices"][0]["text"]
        return (lambda rows: [{"model": c.model("text"), "prompt": r["prompt"], "temperature": 0, "max_tokens": NEW_TOKENS["text"]}
                              for r in rows]), lambda req: every(one, req), applied

    def one(body):
        return mx.post("/v1/chat/completions", body, REQUEST_TIMEOUT)["choices"][0]["message"]["content"]

    def prepare(rows):
        return [{"model": c.model("vlm"), "temperature": 0, "max_tokens": NEW_TOKENS["vlm"],
                 "chat_template_kwargs": {"enable_thinking": False},
                 "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": c.data_url(r["image"])}},
                                                           {"type": "text", "text": r["question"]}]}]} for r in rows]
    return prepare, lambda req: every(one, req), applied


def vllm_omni(workload, p):
    if "attention_backend" in S:
        os.environ["DIFFUSION_ATTENTION_BACKEND"] = S["attention_backend"]
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    kw = pick("enforce_eager")
    with p.phase("load"):
        m = Omni(model=c.model("image"), **kw)

    def run(prompts):
        out = []
        for i, prompt in enumerate(prompts):
            r = m.generate({"prompt": prompt, "modalities": ["image"]},
                           OmniDiffusionSamplingParams(height=1024, width=1024, num_inference_steps=4, seed=i))[0]
            out.extend(getattr(r, "images", None) or getattr(r.request_output, "images", None) or r.request_output[0].images)
        return out

    def post(out):
        if out and not hasattr(out[0], "convert"):
            from diffusers.utils import numpy_to_pil
            out = [im for x in out for im in numpy_to_pil(x)]
        return out
    return same, run, {**kw, "attention_backend": os.environ.get("DIFFUSION_ATTENTION_BACKEND", "unset")}, post


def diffusers(workload, p):
    import torch
    from diffusers import Flux2KleinPipeline
    n = S.get("batch_size", 1)
    with p.phase("load"):
        pipe = Flux2KleinPipeline.from_pretrained(c.model("image"), torch_dtype=torch.bfloat16).to("cuda")
        if S.get("compile_transformer"):
            pipe.transformer.compile_repeated_blocks(fullgraph=True)

    def run(prompts):
        out = []
        for start in range(0, len(prompts), n):
            chunk = prompts[start:start + n]
            gens = [torch.Generator("cuda").manual_seed(start + i) for i in range(len(chunk))]
            out.extend(pipe(prompt=chunk, height=1024, width=1024, num_inference_steps=4, guidance_scale=1.0, generator=gens).images)
        return out
    return same, run, {"batch_size": n, "compile_transformer": bool(S.get("compile_transformer"))}


def faster_whisper(workload, p):
    from faster_whisper import WhisperModel, BatchedInferencePipeline
    workers, batched = S.get("num_workers", 1), S.get("mode") == "batched"
    with p.phase("load"):
        m = WhisperModel(str(c.WORK / "models/whisper-large-v3-turbo-ct2"), device="cuda", compute_type="float16", num_workers=workers)
    # greedy, one beam, no temperature fallback and no timestamps, like the Whisper prompt of the other programs
    kw = dict(language="en", beam_size=1, temperature=0, without_timestamps=True)
    if batched:
        kw["batch_size"] = S.get("batch_size", 8)
        m = BatchedInferencePipeline(model=m)

    def one(w):
        return "".join(s.text for s in m.transcribe(w, **kw)[0])
    return waves, lambda req: every(one, req, workers), {**kw, "num_workers": workers, "mode": "batched" if batched else "sequential"}


RUN = {"vllm": vllm, "sglang": sglang, "trtllm": trtllm, "lmdeploy": lmdeploy, "max": max_,
       "vllm-omni": vllm_omni, "diffusers": diffusers, "faster-whisper": faster_whisper}


def main(workload):
    p = c.Probe()
    prepare, run, applied, *post = RUN[os.environ["ENGINE"]](workload, p)
    rows = c.inputs(workload)
    if WARMUP:
        with p.phase("warmup"):
            run(prepare(c.inputs(workload + "-warmup")[:WARMUP]))
    req = prepare(rows)
    start = time.perf_counter()
    out = run(req)
    run_s = time.perf_counter() - start
    if post:
        out = post[0](out)
    if len(out) != len(rows):
        raise RuntimeError(f"{len(out)} outputs for {len(rows)} inputs")
    result = {"ok": True, "trial": S, "applied": {k: str(v)[:120] for k, v in applied.items()},
              "run_s": round(run_s, 3), **p.times, "warmup_items": WARMUP, "n": len(rows)}
    res = Path(os.environ["RESULT"])
    if workload == "image":
        folder = res.with_suffix("")
        folder.mkdir(exist_ok=True)
        for i, im in enumerate(out):
            im.save(folder / f"{i}.png")
        result["images"] = str(folder)
    else:
        result["outputs"] = out
    res.write_text(json.dumps(result))
    print("RESULT", workload, len(out), "outputs in", result["run_s"], "s", flush=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except BaseException as e:
        import traceback
        traceback.print_exc()
        Path(os.environ["RESULT"]).write_text(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}))
        stop_servers()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    stop_servers()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # some engines leave threads, servers or worker processes that block a normal exit
