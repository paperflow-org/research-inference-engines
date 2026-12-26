import json, common as c

def llm(workload, attempt, extra=()):
    from tensorrt_llm import LLM
    kw = [{}, {"max_seq_len": 4096}, {"max_seq_len": 4096, "max_batch_size": 64}][attempt]
    if c.MAX_LEN: kw = {**kw, "max_seq_len": c.MAX_LEN}
    return LLM(model=c.model(workload), **kw), kw

def params(n):
    from tensorrt_llm import SamplingParams
    return SamplingParams(max_tokens=n, top_k=1)

def text(a):
    p = c.Probe()
    with p.phase("load"): m, kw = llm("text", a)
    with p.phase("run"): out = m.generate([r["prompt"] for r in c.inputs("text")], params(32))
    p.done("text", [o.outputs[0].text for o in out], kw)

def vlm(a):
    from tensorrt_llm.inputs import default_multimodal_input_loader
    p = c.Probe()
    with p.phase("load"): m, kw = llm("vlm", a)
    rows = c.inputs("vlm")
    mtype = json.load(open(c.model("vlm") + "/config.json"))["model_type"]
    reqs = default_multimodal_input_loader(tokenizer=m.tokenizer, model_dir=str(m._hf_model_dir), model_type=mtype, modality="image",
                                           prompts=[r["question"] for r in rows], media=[r["image"] for r in rows], image_data_format="pt", num_frames=8, device="cpu")
    with p.phase("run"): out = m.generate(reqs, params(16))
    p.done("vlm", [o.outputs[0].text for o in out], kw)

def asr(a):
    # attempt 1 is the configuration of TensorRT-LLM's own Whisper test, with a larger batch and KV share
    from tensorrt_llm import LLM
    from tensorrt_llm.llmapi import KvCacheConfig, SchedulerConfig
    p = c.Probe()
    kw = {} if a == 0 else dict(attn_backend="TRTLLM", disable_overlap_scheduler=True, enable_chunked_prefill=False,
                                kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.8, cross_kv_cache_fraction=0.5),
                                max_batch_size=32, max_beam_width=1, max_input_len=1500, max_num_tokens=2 * 1500 * 16,
                                scheduler_config=SchedulerConfig(use_python_scheduler=True))
    with p.phase("load"): m = LLM(c.model("asr"), **kw)
    reqs = [{"prompt": c.WHISPER_PROMPT, "multi_modal_data": {"audio": [(w, 16000)]}} for w in c.audio()]
    with p.phase("run"): out = m.generate(reqs, params(200))
    p.done("asr", [o.outputs[0].text for o in out], {k: str(v)[:80] for k, v in kw.items()})

def image(a):
    from tensorrt_llm import VisualGen
    p = c.Probe()
    with p.phase("load"): g = VisualGen(model=c.model("image"))
    q = g.default_params
    q.height, q.width, q.num_inference_steps, q.seed = 1024, 1024, 4, 0
    d = c.OUT / "trtllm-images"; d.mkdir(exist_ok=True)
    files = []
    with p.phase("run"):
        for i, prompt in enumerate(c.inputs("image")):
            g.generate(inputs=prompt, params=q).save(str(d / f"{i}.png")); files.append(str(d / f"{i}.png"))
    p.done("image", files, {})

if __name__ == "__main__":
    c.main({"text": text, "vlm": vlm, "asr": asr, "image": image})
