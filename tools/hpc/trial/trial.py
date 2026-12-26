"""One trial: one program, one workload, one configuration, one process.

Usage: python3 trial.py WORKLOAD. ENGINE, RESULT, OUT, WORK and SETTINGS (a JSON object of
rules/tuning-space.yaml settings; missing or "default" means unset) come from the environment.
Inputs are the probe's small sets; the study swaps them for its own.
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "probe"))
import common as c

S = {k: v for k, v in json.loads(os.environ.get("SETTINGS") or "{}").items() if v != "default"}
MAX_LEN = 4096          # batch-settings max_request_tokens
NEW_TOKENS = {"text": 1024, "vlm": 1024, "asr": 200}


def pick(*names):
    return {n: S[n] for n in names if n in S}


def finish(p, workload, outputs, applied):
    p.done(workload, outputs, {"trial": S, "applied": {k: str(v)[:120] for k, v in applied.items()}})


def transcribe_all(base):
    import requests

    def one(r):
        with open(r["wav"], "rb") as f:
            res = requests.post(base + "/v1/audio/transcriptions", files={"file": f},
                                data={"model": c.model("asr"), "language": "en", "temperature": 0}, timeout=300)
        res.raise_for_status()
        return res.json()["text"]
    rows = c.inputs("asr")
    with ThreadPoolExecutor(len(rows)) as ex:
        return list(ex.map(one, rows))


def serve(cmd, health):
    import urllib.request
    srv = subprocess.Popen(cmd)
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


def vllm(workload, p):
    from vllm import LLM, SamplingParams
    kw = pick("max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "attention_backend")
    if workload != "asr":
        kw["max_model_len"] = MAX_LEN
    with p.phase("load"):
        m = LLM(model=c.model(workload), **kw)
    sp = SamplingParams(temperature=0, max_tokens=NEW_TOKENS[workload])
    with p.phase("run"):
        if workload == "text":
            out = m.generate([r["prompt"] for r in c.inputs("text")], sp)
        elif workload == "asr":
            out = m.generate([{"prompt": c.WHISPER_PROMPT, "multi_modal_data": {"audio": (w, 16000)}} for w in c.audio()], sp)
        else:
            out = m.chat([[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": c.data_url(r["image"])}},
                                                        {"type": "text", "text": r["question"]}]}] for r in c.inputs("vlm")], sp)
    finish(p, workload, [o.outputs[0].text for o in out], kw)


def sglang(workload, p):
    if workload == "image":
        return sglang_image(p)
    if workload == "asr":
        # transcription is only exposed through the server; chunked prefill off is required (batch-settings)
        kw = {"chunked_prefill_size": -1, **pick("max_running_requests", "mem_fraction_static")}
        with p.phase("load"):
            srv = serve(["python3", "-m", "sglang.launch_server", "--model-path", c.model("asr"), "--host", "127.0.0.1",
                         "--port", "30017", *flags(kw)], "http://127.0.0.1:30017/health")
        try:
            with p.phase("run"):
                out = transcribe_all("http://127.0.0.1:30017")
            finish(p, "asr", out, kw)
        finally:
            srv.terminate()
        return
    import sglang as sgl
    kw = {"context_length": MAX_LEN, **pick("max_running_requests", "chunked_prefill_size", "mem_fraction_static", "attention_backend")}
    with p.phase("load"):
        m = sgl.Engine(model_path=c.model(workload), **kw)
    sp = {"temperature": 0, "max_new_tokens": NEW_TOKENS[workload]}
    if workload == "text":
        with p.phase("run"):
            out = m.generate(prompt=[r["prompt"] for r in c.inputs("text")], sampling_params=sp)
    else:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(c.model("vlm"))
        rows = c.inputs("vlm")
        with p.phase("run"):
            prompts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"]}]}],
                                                tokenize=False, add_generation_prompt=True) for r in rows]
            out = m.generate(prompt=prompts, image_data=[r["image"] for r in rows], sampling_params=sp)
    finish(p, workload, [o["text"] for o in out], kw)


def sglang_image(p):
    prompts = c.inputs("image")
    batch = S.get("batching_max_size", 1)
    compile_ = S.get("enable_torch_compile", False)
    d = c.OUT / f"images-{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    gen = {"width": 1024, "height": 1024, "num_inference_steps": 4}
    if batch == 1:
        from sglang.multimodal_gen import DiffGenerator
        kw = pick("enable_torch_compile")
        with p.phase("load"):
            g = DiffGenerator.from_pretrained(model_path=c.model("image"), num_gpus=1, **kw)
        with p.phase("run"):
            for i, prompt in enumerate(prompts):
                g.generate(sampling_params_kwargs={"prompt": prompt, "seed": i, **gen, "save_output": True, "output_path": str(d)})
        out = sorted(str(f) for f in d.rglob("*") if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        return finish(p, "image", out, kw)
    import base64, io, requests
    from PIL import Image
    kw = {"batching_max_size": batch}
    base = "http://127.0.0.1:30018"
    with p.phase("load"):
        srv = serve(["sglang", "serve", "--model-path", c.model("image"), "--host", "127.0.0.1", "--port", "30018",
                     *flags(kw), *(["--enable-torch-compile"] if compile_ else [])], base + "/health")

    def one(item):
        i, prompt = item
        res = requests.post(base + "/v1/images/generations", timeout=600, json={
            "model": c.model("image"), "prompt": prompt, "size": "1024x1024", "seed": i, "num_inference_steps": 4,
            "response_format": "b64_json"})
        if not res.ok:
            raise RuntimeError(f"HTTP {res.status_code}: {res.text[:300]}")
        return Image.open(io.BytesIO(base64.b64decode(res.json()["data"][0]["b64_json"])))
    try:
        with p.phase("run"), ThreadPoolExecutor(len(prompts)) as ex:
            out = list(ex.map(one, enumerate(prompts)))
        finish(p, "image", out, {**kw, "enable_torch_compile": compile_})
    finally:
        srv.terminate()


def trtllm(workload, p):
    if workload == "image":
        return trtllm_image(p)
    import tensorrt_llm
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
    if workload == "text":
        with p.phase("run"):
            out = m.generate([r["prompt"] for r in c.inputs("text")], sp)
    elif workload == "asr":
        reqs = [{"prompt": c.WHISPER_PROMPT, "multi_modal_data": {"audio": [(w, 16000)]}} for w in c.audio()]
        with p.phase("run"):
            out = m.generate(reqs, sp)
    else:
        from tensorrt_llm.inputs import default_multimodal_input_loader
        rows = c.inputs("vlm")
        mtype = json.load(open(c.model("vlm") + "/config.json"))["model_type"]
        with p.phase("run"):
            reqs = default_multimodal_input_loader(tokenizer=m.tokenizer, model_dir=str(m._hf_model_dir), model_type=mtype,
                                                   modality="image", prompts=[r["question"] for r in rows],
                                                   media=[r["image"] for r in rows], image_data_format="pt", num_frames=8, device="cpu")
            out = m.generate(reqs, sp)
    finish(p, workload, [o.outputs[0].text for o in out], kw)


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
    prompts = c.inputs("image")
    d = c.OUT / f"images-{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    files = []
    with p.phase("run"):
        for start in range(0, len(prompts), n):
            q.seed = start
            res = g.generate(inputs=prompts[start] if n == 1 else prompts[start:start + n], params=q)
            for r in [res] if n == 1 else res:
                files.append(str(d / f"{len(files)}.png"))
                r.save(files[-1])
    finish(p, "image", files, {**kw, "batch_size": n})


def lmdeploy(workload, p):
    from lmdeploy import pipeline, PytorchEngineConfig, TurbomindEngineConfig, GenerationConfig
    config = TurbomindEngineConfig if workload == "text" else PytorchEngineConfig
    kw = {"session_len": MAX_LEN, **pick("max_batch_size", "cache_max_entry_count", "max_prefill_token_num")}
    with p.phase("load"):
        m = pipeline(c.model(workload), backend_config=config(**kw))
    gen = GenerationConfig(max_new_tokens=NEW_TOKENS[workload], do_sample=False)
    if workload == "text":
        with p.phase("run"):
            out = m([r["prompt"] for r in c.inputs("text")], gen_config=gen, do_preprocess=False)
    else:
        from PIL import Image
        with p.phase("run"):
            out = m([(r["question"], Image.open(r["image"]).convert("RGB")) for r in c.inputs("vlm")], gen_config=gen)
    finish(p, workload, [o.text for o in out], {"backend": config.__name__, **kw})


def max_(workload, p):
    import run_max as mx
    kw = pick("max_batch_size", "max_batch_input_tokens", "device_memory_utilization")
    extra = flags(kw) + (["--max-length", str(MAX_LEN)] if workload != "image" else [])
    with p.phase("load"):
        srv = serve(["max", "serve", "--model", c.model(workload), *extra], mx.BASE + "/health")
    try:
        if workload == "image":
            out = []

            def one(item):
                i, prompt = item
                return mx.post("/v1/responses", {"model": c.model("image"), "input": prompt, "seed": i,
                                                 "provider_options": {"image": {"width": 1024, "height": 1024, "steps": 4}}})
            rows = list(enumerate(c.inputs("image")))
        elif workload == "text":
            def one(r):
                return mx.post("/v1/completions", {"model": c.model("text"), "prompt": r["prompt"], "temperature": 0,
                                                   "max_tokens": NEW_TOKENS["text"]})["choices"][0]["text"]
            rows = c.inputs("text")
        else:
            def one(r):
                return mx.chat("vlm", [{"type": "image_url", "image_url": {"url": c.data_url(r["image"])}},
                                       {"type": "text", "text": r["question"]}], NEW_TOKENS["vlm"])
            rows = c.inputs("vlm")
        with p.phase("run"), ThreadPoolExecutor(len(rows)) as ex:
            results = list(ex.map(one, rows))
        if workload == "image":
            mx.find_images(results, out)
        else:
            out = results
        finish(p, workload, out, {"server_flags": extra})
    finally:
        srv.terminate()


def vllm_omni(workload, p):
    if "attention_backend" in S:
        os.environ["DIFFUSION_ATTENTION_BACKEND"] = S["attention_backend"]
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    kw = pick("enforce_eager")
    with p.phase("load"):
        m = Omni(model=c.model("image"), **kw)
    out = []
    with p.phase("run"):
        for i, prompt in enumerate(c.inputs("image")):
            res = m.generate({"prompt": prompt, "modalities": ["image"]},
                             OmniDiffusionSamplingParams(height=1024, width=1024, num_inference_steps=4, seed=i))
            r = res[0]
            out.extend(getattr(r, "images", None) or getattr(r.request_output, "images", None) or r.request_output[0].images)
    if out and not hasattr(out[0], "convert"):
        from diffusers.utils import numpy_to_pil
        out = [im for x in out for im in numpy_to_pil(x)]
    finish(p, "image", out, {**kw, "attention_backend": os.environ.get("DIFFUSION_ATTENTION_BACKEND", "unset")})


def diffusers(workload, p):
    import torch
    from diffusers import Flux2KleinPipeline
    n = S.get("batch_size", 1)
    with p.phase("load"):
        pipe = Flux2KleinPipeline.from_pretrained(c.model("image"), torch_dtype=torch.bfloat16).to("cuda")
        if S.get("compile_transformer"):
            pipe.transformer.compile_repeated_blocks(fullgraph=True)
    prompts, out = c.inputs("image"), []
    with p.phase("run"):
        for start in range(0, len(prompts), n):
            chunk = prompts[start:start + n]
            gens = [torch.Generator("cuda").manual_seed(start + i) for i in range(len(chunk))]
            out.extend(pipe(prompt=chunk, height=1024, width=1024, num_inference_steps=4, guidance_scale=1.0, generator=gens).images)
    finish(p, "image", out, {"batch_size": n, "compile_transformer": bool(S.get("compile_transformer"))})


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
    clips = c.audio()
    with p.phase("run"), ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, clips))
    finish(p, "asr", out, {**kw, "num_workers": workers, "mode": "batched" if batched else "sequential"})


RUN = {"vllm": vllm, "sglang": sglang, "trtllm": trtllm, "lmdeploy": lmdeploy, "max": max_,
       "vllm-omni": vllm_omni, "diffusers": diffusers, "faster-whisper": faster_whisper}

if __name__ == "__main__":
    workload = sys.argv[1]
    try:
        p = c.Probe()
        RUN[os.environ["ENGINE"]](workload, p)
    except BaseException as e:
        import traceback
        traceback.print_exc()
        Path(os.environ["RESULT"]).write_text(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}))
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
